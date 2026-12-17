"""沿用v2流程，从真实摄像头采集广角图并完成实测抓拍统计。

示例：python simple_capture_v3.py --rounds 60
先做一次公共检测；每轮固定先 ptz-nova，再 ogsoa-gro。
运行前将相机置于所需广角视角；与v1/v2一样，从当前位姿开始并在每轮后回位。
每个方法仍实际截图和检测，保存结果后改用公共检测框建模；细节图仍真实重检测。
公共检测不纳入方法计时/能耗区间；广角检测结果保存仍排除，并记录真实起止区间。
metrics.csv 的绝对起止时间用于外部功率曲线对齐，不以扣除后的耗时推算终点。
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from ctypes import c_long
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import cv2
import psutil
import numpy as np
import static_cap as model
from camera_contol import get_camera_info as info
from device_driver.HCNetSDK import LPNET_DVR_JPEGPARA, NET_DVR_JPEGPARA
from device_driver.new_device_instance import get_device
from utils import oth
from utils.spherical_count_geodesic_new import (
    dedup_spherical_mutual_best_by_image,
    solve_pt_for_all_boxes_new,
)
from web_console.app import Params, clean
from web_console.planner import request_planner
from web_console.route import capture_path_from_cycle

if TYPE_CHECKING:
    from device_driver.device_init import Device
    from ultralytics import YOLO

logger = logging.getLogger(__name__)
YOLO_MODEL: YOLO | None = None
DETECTOR_SEED = 0


class Meter:
    def __init__(
        self, writer: csv.DictWriter[str], stream: TextIO, method: str = "ptz-nova"
    ) -> None:
        self.psutil, self.process = psutil, psutil.Process()
        self.cores = psutil.cpu_count() or 1
        self.writer, self.stream, self.round = writer, stream, 0
        self.excluded = [0.0] * 4
        self.scene = ""
        self.method = method
        self.detections = None
        self.planned_viewpoints = None
        self.stage_id = 0
        self.active_stages: list[int] = []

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
    def exclude(self) -> Iterator[None]:
        """保留结果保存的真实区间，从外层统计中排除；不可嵌套。"""
        with self.stage("广角检测结果保存", "excluded"):
            yield

    @contextmanager
    def stage(
        self, name: str, level: str = "stage", capture_index: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        self.synchronize()
        start_unix_ns = time.time_ns()
        a = self.snapshot()
        excluded_start = tuple(self.excluded)
        self.stage_id += 1
        stage_id = self.stage_id
        parent_stage_id = self.active_stages[-1] if self.active_stages else None
        self.active_stages.append(stage_id)
        row: dict[str, Any] = {"status": "ok"}
        try:
            yield row
        except BaseException:
            row["status"] = "failed"
            raise
        finally:
            try:
                self.synchronize()
            finally:
                b = self.snapshot()
                end_unix_ns = time.time_ns()
                self.active_stages.pop()
                if level == "excluded":
                    self.excluded = [v + y - x for v, x, y in zip(self.excluded, a, b)]
                dt, cpu, total, idle = [
                    y - x - (end - start)
                    for x, y, start, end in zip(a, b, excluded_start, self.excluded)
                ]
                percent = 100 * cpu / dt if dt > 0 else None
                row.update(
                    {
                        "method": self.method,
                        "scene": self.scene,
                        "round": self.round,
                        "detections": self.detections,
                        "planned_viewpoints": self.planned_viewpoints,
                        "level": level,
                        "stage": name,
                        "stage_id": stage_id,
                        "parent_stage_id": parent_stage_id,
                        "capture_index": capture_index,
                        "included_in_method": level not in ("setup", "excluded"),
                        "start_utc": datetime.fromtimestamp(
                            start_unix_ns / 1e9, timezone.utc
                        ).isoformat(),
                        "end_utc": datetime.fromtimestamp(
                            end_unix_ns / 1e9, timezone.utc
                        ).isoformat(),
                        "start_unix_ns": start_unix_ns,
                        "end_unix_ns": end_unix_ns,
                        "start_monotonic_s": a[0],
                        "end_monotonic_s": b[0],
                        "wall_duration_s": b[0] - a[0],
                        "excluded_duration_s": self.excluded[0] - excluded_start[0],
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
                self.writer.writerow(row)
                self.stream.flush()


def seed_detector(seed: int) -> None:
    """在模型加载和每次预测前固定随机状态；同软硬件环境使用确定性算子。"""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def detect(path: Path, p: Params, meter: Meter | None = None) -> list[dict[str, Any]]:
    detector = YOLO_MODEL
    if detector is None:
        raise RuntimeError("请先初始化全局YOLO模型，再执行检测")
    with meter.stage("图片读取与检查", "detail") if meter else nullcontext():
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (1440, 2560):
            raise RuntimeError("广角图必须是可解码的2560x1440图片")
    with meter.stage("YOLO预测（含预处理及后处理）", "detail") if meter else nullcontext():
        seed_detector(DETECTOR_SEED)
        results = detector.predict(
            source=str(path),
            imgsz=p.imgsz,
            conf=p.confidence,
            iou=p.iou,
            classes=p.classes,
            verbose=False,
            seed=DETECTOR_SEED,
            deterministic=True,
        )
    with meter.stage("检测框整理", "detail") if meter else nullcontext():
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


def save_wide_boxes(path: Path, dets: list[dict[str, Any]]) -> Path:
    """用已有检测结果绘制框图，保留原始广角图，无目标时也保存图片。"""
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"无法读取广角图：{path}")
    for index, det in enumerate(dets):
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            image, f"T{index} {det['name']} {det['conf']:.2f}",
            (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 0), 2, cv2.LINE_AA,
        )
    output = path.with_name("wide-box.jpg")
    if not cv2.imwrite(str(output), image):
        raise RuntimeError(f"保存广角检测框图失败：{output}")
    return output


def redetect_capture(path: Path, p: Params) -> list[list[Any]]:
    """沿用v2的真实推理，返回实际检测框供球面映射和计数。"""
    if YOLO_MODEL is None:
        raise RuntimeError("请先初始化全局YOLO模型，再执行重检测")
    seed_detector(DETECTOR_SEED)
    results = YOLO_MODEL.predict(
        source=str(path), imgsz=p.imgsz, conf=p.count_confidence,
        iou=p.iou, classes=p.classes, verbose=False, save=False,
        seed=DETECTOR_SEED, deterministic=True,
    )
    if not results or results[0].boxes is None:
        return []
    return [
        [float(x1), float(y1), float(x2), float(y2), int(cls), float(conf), str(path)]
        for x1, y1, x2, y2, conf, cls in results[0].boxes.data.cpu().tolist()
    ]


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


def prepare_common_detection(p: Params, folder: Path) -> dict[str, Any]:
    """任务开始前检测一次，不进入Meter；保留公共输入及其采集元数据。"""
    device = get_device()
    if device.lUserID < 0:
        raise RuntimeError("相机登录失败")
    initial = list(info.pos_sdk(device))
    view = info.getGisInfo(device)
    wide = folder / "wide.jpg"
    screenshot(device, wide)
    dets = detect(wide, p)
    common = {
        "dets": dets,
        "initial_ptz": initial,
        "view": view,
        "wide_image": str(wide),
        "wide_box_image": str(save_wide_boxes(wide, dets)),
        "detections_file": str(folder / "detections.json"),
        "detector_seed": DETECTOR_SEED,
        "params": p.model_dump(),
    }
    (folder / "detections.json").write_text(
        json.dumps(clean(common), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return common


def run(
    p: Params, folder: Path, meter: Meter,
    common: dict[str, Any],
    method: str = "ptz-nova",
) -> dict[str, Any]:
    """执行一轮；异常也尝试回位。返回状态，避免相机未回位仍继续下一轮。"""
    if method == "ptz-nova":
        build = model.build_planner_json_only
        plan = request_planner
        cut_cycle = capture_path_from_cycle
        model_options = {}
    elif method == "ogsoa-gro":
        from base_service import ptz_capture

        build = ptz_capture.build_planner_json_only
        plan = ptz_capture.request_planner
        cut_cycle = ptz_capture.capture_path_from_cycle
        model_options = {"min_imaging_ratio": p.min_imaging_ratio}
    else:
        raise ValueError(f"不支持的抓拍方法：{method}")
    device = initial = None
    wide = folder / "wide.jpg"
    result: dict[str, Any] = {
        "method": method,
        "status": "running",
        "restored": False,
        "captures": 0,
        "detections": 0,
        "actual_wide_detections": 0,
        "wide_detection_source": "common_real_yolo",
        "common_detection_file": common["detections_file"],
        "planned_viewpoints": 0,
        "wide_image": str(wide),
        "detector_seed": DETECTOR_SEED,
        "redetection_mode": "real_yolo",
        "actual_redetections": 0,
        "redetections": 0,
    }
    meter.detections = meter.planned_viewpoints = None
    try:
        with meter.stage("初始化"):
            device = get_device()
            if device.lUserID < 0:
                raise RuntimeError("相机登录失败")
            initial = list(info.pos_sdk(device))
            view = info.getGisInfo(device)
        with meter.stage("广角截图"):
            screenshot(device, wide)
        with meter.stage("检测"):
            dets = detect(wide, p, meter)
            result["actual_wide_detections"] = len(dets)
        # 检测结束后立即绘制；图片读取、绘制和保存均不进入整轮统计。
        with meter.exclude():
            result["wide_box_image"] = str(save_wide_boxes(wide, dets))
            actual_file = folder / "wide_detections.json"
            actual_file.write_text(
                json.dumps(clean({"dets": dets, "initial_ptz": initial, "view": view}),
                           ensure_ascii=False, indent=2), encoding="utf-8"
            )
            result["actual_wide_detection_file"] = str(actual_file)
        # 仅替换建模输入；本次真实截图、检测的耗时仍完整计入。
        with meter.stage("读取公共检测结果"):
            del dets
            dets = deepcopy(common["dets"])
            result["detections"] = meter.detections = len(dets)
            if not dets:
                meter.planned_viewpoints = 0
        path = []
        if dets:
            with meter.stage("建模"):
                _, planner, _ = build(
                    dets=dets,
                    view_dict=view,
                    now_ptz=initial,
                    snapshot_zoom=float(initial[2]),
                    write_file=False,
                    **model_options,
                )
            with meter.stage("路径规划"):
                raw, _ = plan(planner["targets"], initial)
                coords = raw["coords"]
                for c in coords:
                    if len(c) != 3 or not all(math.isfinite(float(v)) for v in c):
                        raise RuntimeError("规划器返回非法PTZ")
                path = oth.format_coordinates(cut_cycle(coords, initial))
                # 使用实际抓拍路径计数，不包含规划闭环中的起点/回位节点。
                result["planned_viewpoints"] = meter.planned_viewpoints = len(path)
        captures = []
        with meter.stage("细节抓拍"):
            for index, target in enumerate(path):
                with meter.stage("云台移动", "detail", capture_index=index):
                    if not info.gotopos_sdk_sync_e(device, list(target)):
                        raise RuntimeError("PTZ未到位")
                with meter.stage("对焦与稳定等待", "detail", capture_index=index):
                    info.focus_sdk(device, 8, 5, 2.5)
                    time.sleep(0.5)
                with meter.stage("细节图元数据及截图", "detail", capture_index=index):
                    ptz, angles = list(info.pos_sdk(device)), info.getGisInfo(device)
                    image = folder / f"detail_{index:03d}.jpg"
                    screenshot(device, image)
                    result["captures"] += 1
                    captures.append((ptz, angles, image))
        with meter.stage("返回起点"):
            result["restored"] = bool(info.gotopos_sdk_sync_e(device, list(initial)))
            if not result["restored"]:
                raise RuntimeError("返回起点失败")
        if p.count_enabled:
            redetected = []
            with meter.stage("球面去重计数"):
                targets = []
                for index, (ptz, angles, image) in enumerate(captures):
                    with meter.stage("重检测（真实YOLO）", "detail", capture_index=index):
                        boxes = redetect_capture(image, p)
                    result["actual_redetections"] += len(boxes)
                    result["redetections"] += len(boxes)
                    redetected.append({"image": str(image), "ptz": ptz, "view": angles,
                                       "boxes": boxes, "actual_detections": len(boxes)})
                    with meter.stage("重检测框球面映射", "detail", capture_index=index):
                        targets.extend(solve_pt_for_all_boxes_new(
                            ptz, [b.copy() for b in boxes], angles
                        ))
                with meter.stage("跨图球面去重", "detail"):
                    _, _, result["count"] = dedup_spherical_mutual_best_by_image(
                        targets, tau=p.overlap_threshold, metric="max", verbose=False
                    )
            # 沿用v2的结果存档位置；保存实际检测框，不计入计数算法阶段。
            (folder / "real_redetections.json").write_text(
                json.dumps(clean(redetected), ensure_ascii=False, indent=2), encoding="utf-8"
            )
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
    global YOLO_MODEL, DETECTOR_SEED

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rounds", type=int, default=2, help="配对轮数；每轮先ptz-nova再ogsoa-gro")
    parser.add_argument("--seed", type=int, default=0, help="检测器固定随机种子（默认0）")
    parser.add_argument("--no-count", action="store_true", help="禁用细节重检测与球面计数")
    parser.add_argument("--params", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.params.read_text(encoding="utf-8")) if args.params else {}
    if not 0 <= args.seed < 2**32:
        parser.error("seed必须在0到2**32-1之间")
    DETECTOR_SEED = args.seed
    config.setdefault("count_enabled", True)
    if args.no_count:
        config["count_enabled"] = False
    root = Path(__file__).resolve().parent
    out = (
        args.output
        or root / "simple_results_v3" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ).resolve()
    os.chdir(root)
    os.environ.setdefault("MPLBACKEND", "Agg")
    out.mkdir(parents=True, exist_ok=False)
    fields = [
        "method",
        "scene",
        "round",
        "detections",
        "planned_viewpoints",
        "level",
        "stage",
        "status",
        "stage_id",
        "parent_stage_id",
        "capture_index",
        "included_in_method",
        "start_utc",
        "end_utc",
        "start_unix_ns",
        "end_unix_ns",
        "start_monotonic_s",
        "end_monotonic_s",
        "wall_duration_s",
        "excluded_duration_s",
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
        meter = Meter(writer, f, method="setup")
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
            seed_detector(DETECTOR_SEED)
            YOLO_MODEL = model.get_model()
        meter.scene = "camera"
        common_folder = out / "common_detection"
        common_folder.mkdir()
        print("公共检测开始（不纳入方法计时/能耗区间）", flush=True)
        common = prepare_common_detection(p, common_folder)
        print(f"公共检测完成，目标{len(common['dets'])}个", flush=True)
        stop = False
        for number in range(1, args.rounds + 1):
            meter.round = number
            for method in ("ptz-nova", "ogsoa-gro"):
                meter.method = method
                folder = out / f"round_{number:03d}" / method
                folder.mkdir(parents=True)
                with meter.stage("整轮", "round") as round_stage:
                    result = run(p, folder, meter, common, method=method)
                    round_stage["status"] = result["status"]
                finished_utc = datetime.now(timezone.utc).isoformat()  # noqa: UP017
                result.update(
                    scene=meter.scene, round=number, params=p.model_dump(), finished_utc=finished_utc,
                )
                rf.write(json.dumps(clean(result), ensure_ascii=False) + "\n")
                rf.flush()
                print(
                    f"[{method}] [{number}/{args.rounds}] {result['status']}，公共目标{result['detections']}个，本次实测目标{result['actual_wide_detections']}个，规划视点{result['planned_viewpoints']}个，截图{result['captures']}张，{result.get('error', '')}",
                    flush=True,
                )
                failed |= result["status"] != "completed"
                if result["status"] == "interrupted" or not result["restored"]:
                    stop = True
                    break
            if stop:
                break
    print(f"结果：{out}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
