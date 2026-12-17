"""放在原项目根目录，用连接相机的 Python 环境运行。"""

from ctypes import c_long
from datetime import datetime
import json
from pathlib import Path
import time
import traceback


PROJECT_ROOT = Path(__file__).resolve().parent
REPLAY_RUN_DIR = (
    PROJECT_ROOT / "ptz_review_experiments" / "review_v1" / "formal"
    / "N10-100_S5_R5_20261105_160309"
)
SHORT_ROOT = Path("D:/ptz_probe")
PROBE_MODE = "route"  # route 回放原路线，static 测试同一视点的短路径和长路径
SCENE_ID = "N010_high_001"
METHOD = "OGSOA-GRO"
PLANNER_REPEAT = 0
DELAY_TEST_STEP = 1  # 从 0 计数，1 表示第 2 个抓拍视点
ROUTE_CAPTURE_DELAYS_S = (0.0, 0.5, 0.5, 0.0)
# 仅 static 模式使用。None 使用相机当前位置。
TEST_PTZ = None
FOCUS_ARGS = (8, 5, 2.5)


def capture(device, jpeg_pointer, output_path):
    if output_path.exists():
        raise FileExistsError(f"诊断图片已存在：{output_path}")
    sdk_path = str(output_path).encode("utf-8")
    dll = device.Objdll
    started = time.perf_counter()
    returned = dll.NET_DVR_CaptureJPEGPicture(
        c_long(device.lUserID), c_long(1), jpeg_pointer, sdk_path
    )
    # 失败后立即读 SDK 错误码，避免后续设备调用覆盖它。
    error_code = None if returned else dll.NET_DVR_GetLastError()
    elapsed = time.perf_counter() - started
    size = output_path.stat().st_size if output_path.is_file() else 0
    return {
        "ok": bool(returned) and size > 0,
        "sdk_returned_success": bool(returned),
        "sdk_error_code": error_code,
        "sdk_elapsed_s": round(elapsed, 6),
        "path_utf8_bytes": len(sdk_path),
        "file_bytes": size,
        "output_path": str(output_path),
    }


def probe_static(device, info, jpeg_pointer, run_dir, session, short_dir, report):
    long_dir = (
        run_dir / "screenshot_probe" / session / "N010_high_001" / "OGSOA-GRO" / "exec_00"
    )
    long_dir.mkdir(parents=True, exist_ok=False)
    if TEST_PTZ is not None:
        info.gotopos_sdk_sync_e(device, list(TEST_PTZ))
        info.focus_sdk(device, *FOCUS_ARGS)
    report["requested_ptz"] = TEST_PTZ

    # 调换两组的抓拍先后顺序。四次调用共用一个设备连接和相同的 JPEG 参数。
    for index, variant in enumerate(("short", "long", "long", "short"), start=1):
        position = info.pos_sdk(device)
        if position is None or len(position) < 3:
            raise RuntimeError("读取当前 PTZ 失败")
        if variant == "short":
            path = short_dir / f"shot_{index}.jpg"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = long_dir / f"{session}_OGSOA-GRO-{timestamp}-{index}.jpg"
        result = capture(device, jpeg_pointer, path)
        result.update(shot=index, variant=variant, ptz=[float(v) for v in position[:3]])
        report["captures"].append(result)


def probe_route(device, info, jpeg_pointer, run_dir, session, route, trial, delay_s, report):
    from ptz_review_experiments_formal import reset_camera, verify_camera_at_start

    # probes 与 camera 等长，沿用原回放的目录层级和文件命名。
    output_dir = run_dir / "probes" / session / SCENE_ID / METHOD / f"exec_{trial:02d}"
    output_dir.mkdir(parents=True, exist_ok=False)
    start_ptz = route["start_ptz"]
    trial_report = {"trial": trial, "configured_delay_s": delay_s, "stage": "camera_reset"}
    report["trials"].append(trial_report)
    trial_report["actual_start_ptz"] = reset_camera(device, info, start_ptz)

    for step, point in enumerate(route["execution_path"]):
        trial_report.update(stage="camera_positioning", current_step=step, current_ptz=point)
        started = time.perf_counter()
        info.gotopos_sdk_sync_e(device, point)
        positioned = time.perf_counter()
        trial_report["stage"] = "camera_focus"
        info.focus_sdk(device, *FOCUS_ARGS)
        focused = time.perf_counter()
        added_delay = delay_s if step == DELAY_TEST_STEP else 0.0
        if added_delay:
            time.sleep(added_delay)
        trial_report["stage"] = "camera_acquisition"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = output_dir / f"{session}_{METHOD}-{timestamp}-{step}.jpg"
        result = capture(device, jpeg_pointer, path)
        result.update(trial=trial, step=step, target_ptz=point, added_delay_s=added_delay,
                      positioning_s=round(positioned - started, 6),
                      focus_s=round(focused - positioned, 6))
        report["captures"].append(result)

    trial_report["stage"] = "camera_return"
    info.gotopos_sdk_sync_e(device, start_ptz)
    info.focus_sdk(device, *FOCUS_ARGS)
    trial_report["actual_final_ptz"] = verify_camera_at_start(info, device, start_ptz)
    trial_report["stage"] = "finished"


def main():
    run_dir = REPLAY_RUN_DIR.resolve()
    if not (run_dir / "config.json").is_file():
        raise FileNotFoundError(f"请将 REPLAY_RUN_DIR 设为已有的正式结果目录：{run_dir}")
    if PROBE_MODE not in {"static", "route"}:
        raise ValueError("PROBE_MODE 应为 static 或 route")
    if PROBE_MODE == "route":
        source = run_dir / "scenes" / SCENE_ID / "methods" / f"{METHOD}_r{PLANNER_REPEAT:02d}.json"
        route = json.loads(source.read_text(encoding="utf-8-sig"))
        if route.get("status") != "ok" or not route.get("execution_path"):
            raise ValueError(f"未找到可回放的有效路线：{source}")
        if not 0 <= DELAY_TEST_STEP < len(route["execution_path"]):
            raise ValueError("DELAY_TEST_STEP 超出路线的抓拍视点范围")

    from camera_contol import get_camera_info
    from device_driver.HCNetSDK import LPNET_DVR_JPEGPARA, NET_DVR_JPEGPARA
    from device_driver.new_device_instance import get_device

    session = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    short_dir = SHORT_ROOT.resolve() / session
    short_dir.mkdir(parents=True, exist_ok=False)
    report_path = short_dir / "screenshot_probe.json"
    report = {"mode": PROBE_MODE, "stage": "connect_camera", "captures": []}

    try:
        device = get_device()
        jpeg = NET_DVR_JPEGPARA()
        jpeg.wPicSize = 0xFF
        jpeg.wPicQuality = 0
        jpeg_pointer = LPNET_DVR_JPEGPARA(jpeg)
        if PROBE_MODE == "route":
            report.update(stage="route_capture", source_result=str(source),
                          planned_steps=len(route["execution_path"]), start_ptz=route["start_ptz"],
                          delay_test_step=DELAY_TEST_STEP, trials=[])
            for trial, delay_s in enumerate(ROUTE_CAPTURE_DELAYS_S):
                probe_route(device, get_camera_info, jpeg_pointer, run_dir, session,
                            route, trial, delay_s, report)
        else:
            report["stage"] = "static_capture"
            probe_static(device, get_camera_info, jpeg_pointer, run_dir, session, short_dir, report)
        report["stage"] = "finished"
    except Exception:
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        for result in report["captures"]:
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if PROBE_MODE == "route":
            for result in report["captures"]:
                if result["step"] == DELAY_TEST_STEP:
                    print(f"第 {result['trial'] + 1} 轮，第 {DELAY_TEST_STEP + 1} 个视点，"
                          f"等待 {result['added_delay_s']} s，成功={result['ok']}，"
                          f"SDK 错误码={result['sdk_error_code']}，"
                          f"抓拍耗时={result['sdk_elapsed_s']} s", flush=True)
        print(f"截图诊断记录：{report_path}", flush=True)


if __name__ == "__main__":
    main()
