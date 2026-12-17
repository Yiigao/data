from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from ctypes import c_long
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import cv2
import psutil
import static_cap as model
from camera_contol import get_camera_info as info
from device_driver.HCNetSDK import LPNET_DVR_JPEGPARA, NET_DVR_JPEGPARA
from device_driver.new_device_instance import get_device
from utils import oth
from utils.spherical_count_geodesic_new import (
    dedup_spherical_mutual_best_by_image,
    solve_pt_for_image_new,
)
from web_console.app import Params, clean
from web_console.planner import request_planner
from web_console.route import capture_path_from_cycle

if TYPE_CHECKING:
    from device_driver.device_init import Device
    from ultralytics import YOLO

logger = logging.getLogger(__name__)
YOLO_MODEL: YOLO | None = None


class Meter:
    def __init__(self, writer: csv.DictWriter[str], stream: TextIO) -> None:
        self.psutil, self.process = psutil, psutil.Process()
        self.cores = psutil.cpu_count() or 1
        self.writer, self.stream, self.round = writer, stream, 0

    def snapshot(self) -> tuple[float, float, float, float]:
        c = self.psutil.cpu_times()._asdict()
        total = sum(v for k, v in c.items() if k not in ("guest", "guest_nice"))
        p = self.process.cpu_times()
        return (
            time.perf_counter(),
            p.user + p.system,
            total,
            c.get("idle", 0) + c.get("iowait", 0),
        )

    @staticmethod
    def synchronize() -> None:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()

    @contextmanager
    def stage(self, name: str, level: str = "stage") -> Iterator[None]:
        self.synchronize()
        stamp = datetime.now(timezone.utc).isoformat()  # noqa: UP017
        a = self.snapshot()
        status = "ok"
        try:
            yield
        except BaseException:
            status = "failed"
            raise
        finally:
            try:
                self.synchronize()
            finally:
                b = self.snapshot()
                dt, cpu, total, idle = [y - x for x, y in zip(a, b)]
                percent = 100 * cpu / dt if dt > 0 else None
                self.writer.writerow(
                    {
                        "round": self.round,
                        "level": level,
                        "stage": name,
                        "status": status,
                        "start_utc": stamp,
                        "duration_s": dt,
                        "process_cpu_s": cpu,
                        "process_cpu_percent": percent,
                        "process_machine_percent": percent / self.cores
                        if percent is not None
                        else None,
                        "system_cpu_percent": max(
                            0, min(100, 100 * (total - idle) / total)
                        )
                        if total > 0 and idle >= 0
                        else None,
                        "logical_cpus": self.cores,
                    }
                )
                self.stream.flush()


def detect(path: Path, p: Params, meter: Meter) -> list[dict[str, Any]]:
    detector = YOLO_MODEL
    if detector is None:
        raise RuntimeError("请先初始化全局YOLO模型，再执行检测")
    with meter.stage("图片读取与检查", "detail"):
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1440, 2560):
            raise RuntimeError("广角图必须是可解码的2560x1440图片")
    with meter.stage("YOLO预测（含预处理及后处理）", "detail"):
        results = detector.predict(
            source=str(path),
            imgsz=p.imgsz,
            conf=p.confidence,
            iou=p.iou,
            classes=p.classes,
            verbose=False,
        )
    with meter.stage("检测框整理", "detail"):
        dets = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for box, conf, cls in zip(
                boxes.xyxy.cpu().tolist(),
                boxes.conf.cpu().tolist(),
                boxes.cls.cpu().tolist(),
            ):
                x1, y1, x2, y2 = box
                dets.append(
                    {
                        "xyxy": box,
                        "conf": float(conf),
                        "cls": int(cls),
                        "name": detector.names[int(cls)],
                        "box_center": [(x1 + x2) / 2, (y1 + y2) / 2],
                    }
                )
    return dets


def screenshot(device: Device, path: Path) -> None:
    """直接调用SDK保存JPEG；不重试，不额外解码校验。"""
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xFF
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    ok = device.Objdll.NET_DVR_CaptureJPEGPicture(
        c_long(device.lUserID), c_long(1), image_data_pointer, os.fsencode(path)
    )
    if not ok:
        error = device.Objdll.NET_DVR_GetLastError()
        raise RuntimeError(f"截图失败，SDK错误码 {error}，目标文件：{path}")


def run(p: Params, folder: Path, meter: Meter) -> dict[str, Any]:
    """执行一轮；异常也尝试回位。返回状态，避免相机未回位仍继续下一轮。"""
    device = initial = None
    result: dict[str, Any] = {
        "status": "running",
        "restored": False,
        "captures": 0,
        "detections": 0,
    }
    try:
        with meter.stage("初始化"):
            device = get_device()
            if device.lUserID < 0:
                raise RuntimeError("相机登录失败")
            initial = list(info.pos_sdk(device))
            view = info.getGisInfo(device)
        wide = folder / "wide.jpg"
        with meter.stage("广角截图"):
            screenshot(device, wide)
        with meter.stage("检测"):
            dets = detect(wide, p, meter)
        result["detections"] = len(dets)
        path = []
        if dets:
            with meter.stage("建模"):
                _, planner, _ = model.build_planner_json_only(
                    dets=dets,
                    view_dict=view,
                    now_ptz=initial,
                    snapshot_zoom=float(initial[2]),
                    write_file=False,
                )
            with meter.stage("路径规划"):
                raw, _ = request_planner(planner["targets"], initial)
                coords = raw["coords"]
                for c in coords:
                    if len(c) != 3 or not all(math.isfinite(float(v)) for v in c):
                        raise RuntimeError("规划器返回非法PTZ")
                    if not 1 <= float(c[2]) <= model.CAMERA_Z_MAX:
                        raise RuntimeError("规划变焦超出范围")
                path = oth.format_coordinates(capture_path_from_cycle(coords, initial))
        captures = []
        with meter.stage("细节抓拍"):
            for index, target in enumerate(path):
                with meter.stage("云台移动", "detail"):
                    if not info.gotopos_sdk_sync_e(device, list(target)):
                        raise RuntimeError("PTZ未到位")
                with meter.stage("对焦与稳定等待", "detail"):
                    info.focus_sdk(device, 8, 5, 2.5)
                    time.sleep(0.5)
                with meter.stage("细节图元数据及截图", "detail"):
                    ptz, angles = list(info.pos_sdk(device)), info.getGisInfo(device)
                    image = folder / f"detail_{index:03d}.jpg"
                    screenshot(device, image)
                    captures.append((ptz, angles, image))
                    result["captures"] = len(captures)
        with meter.stage("返回起点"):
            result["restored"] = bool(info.gotopos_sdk_sync_e(device, list(initial)))
            if not result["restored"]:
                raise RuntimeError("返回起点失败")
        if p.count_enabled:
            with meter.stage("球面去重计数"):
                targets = []
                for ptz, angles, image in captures:
                    targets.extend(
                        solve_pt_for_image_new(
                            ptz, angles, str(image), p.classes, p.count_confidence
                        )
                    )
                if targets:
                    _, _, stats = dedup_spherical_mutual_best_by_image(
                        targets, tau=p.overlap_threshold, metric="max", verbose=False
                    )
                    result["count"] = stats
                else:
                    result["count"] = {"N": 0, "C": 0, "per_class_count": {}}
        result["status"] = "completed"
    except KeyboardInterrupt:
        result.update(status="interrupted", error="用户中断")
    except Exception as exc:
        logger.exception("抓拍失败，将尝试回位")
        result.update(status="failed", error=str(exc))
    finally:
        if device is not None and initial is not None and not result["restored"]:
            try:
                with meter.stage("异常回位"):
                    result["restored"] = bool(
                        info.gotopos_sdk_sync_e(device, list(initial))
                    )
            except Exception as exc:
                logger.exception("异常回位失败")
                result["restore_error"] = str(exc)
    return result


def main() -> int:
    global YOLO_MODEL

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--params", type=Path)
    parser.add_argument("--no-count", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds必须为正数")
    config = json.loads(args.params.read_text(encoding="utf-8")) if args.params else {}
    config.setdefault("count_enabled", True)
    if args.no_count:
        config["count_enabled"] = False
    root = Path(__file__).resolve().parent
    out = (
        args.output
        or root / "simple_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ).resolve()
    os.chdir(root)
    os.environ.setdefault("MPLBACKEND", "Agg")
    out.mkdir(parents=True, exist_ok=False)
    fields = [
        "round",
        "level",
        "stage",
        "status",
        "start_utc",
        "duration_s",
        "process_cpu_s",
        "process_cpu_percent",
        "process_machine_percent",
        "system_cpu_percent",
        "logical_cpus",
    ]
    failed = False
    # ExitStack兼容旧版Python，避免括号式多上下文with语法。
    with ExitStack() as stack:
        f = stack.enter_context(
            (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig")
        )
        rf = stack.enter_context((out / "rounds.jsonl").open("w", encoding="utf-8"))
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        meter = Meter(writer, f)
        with meter.stage("参数校验", "setup"):
            p = Params(**config)
            if p.classes is not None and (
                not p.classes or any(v < 0 for v in p.classes)
            ):
                raise ValueError("classes必须为非空非负整数列表，或null")
        with meter.stage("模型加载与预热", "setup"):
            model.YOLO_CLASSES, model.YOLO_CONF = p.classes, p.confidence
            model.YOLO_IOU, model.YOLO_IMGSZ = p.iou, p.imgsz
            model.MIN_IMAGING_RATIO = p.min_imaging_ratio
            model.VISUALIZE_ENABLED = False
            model.SAVE_YOLO_ANNOTATED = False
            YOLO_MODEL = model.get_model()
        for number in range(1, args.rounds + 1):
            meter.round = number
            folder = out / f"round_{number:03d}"
            folder.mkdir()
            with meter.stage("整轮", "round"):
                result = run(p, folder, meter)
            finished_utc = datetime.now(timezone.utc).isoformat()  # noqa: UP017
            result.update(
                round=number, params=p.model_dump(), finished_utc=finished_utc
            )
            rf.write(json.dumps(clean(result), ensure_ascii=False) + "\n")
            rf.flush()
            print(
                f"[{number}/{args.rounds}] {result['status']}，截图{result['captures']}张，{result.get('error', '')}",
                flush=True,
            )
            failed |= result["status"] != "completed"
            if result["status"] == "interrupted" or not result["restored"]:
                break
    print(f"结果：{out}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
