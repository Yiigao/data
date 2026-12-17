# -*- coding: utf-8 -*-
"""复用上一批49次有效配对测试，并自动补测至累计100次有效测试；失败尝试保留记录。"""
from pathlib import Path
from collections import Counter
import json
import os
import time
import math
import csv
import random
import importlib
from dataclasses import dataclass
from typing import Optional, Dict

import cv2
import numpy as np

import utils.absoute_sdk_utils_gsoa
import utils.ptz_move_cost


# ==========================================================
# A) 像素 -> PT（对齐中心）
# ==========================================================
def re_absoute_coordinate_test_invert(
    pos_now, c_x, c_y, viewing_angle_dict,
    pan_offset_value=0, tilt_offset_value=0,
    fov_w=2560, fov_h=1440, X=5.13, Y=2.89,
    reverse_pan=True,
    reverse_tilt=True
):
    f = (X / 2) / (math.tan(np.deg2rad(viewing_angle_dict['x'] / 2)))
    center_psycial = [X / 2, Y / 2]
    object_psycial = [(c_x * X) / fov_w, (c_y * Y) / fov_h]

    a1 = math.asin(
        (math.sqrt(((object_psycial[1] - center_psycial[1]) ** 2) + (f ** 2))) /
        (math.sqrt((object_psycial[0] - center_psycial[0]) ** 2 +
                   (object_psycial[1] - center_psycial[1]) ** 2 + f ** 2)) *
        math.sin(math.atan((object_psycial[1] - center_psycial[1]) / f) + np.deg2rad(pos_now[1]))
    )
    ac = a1 - np.deg2rad(pos_now[1])
    ac_now = np.rad2deg(ac)

    if object_psycial[0] - center_psycial[0] >= 0:
        bc = math.asin(
            math.sin(math.atan((object_psycial[0] - center_psycial[0]) /
                               math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1)
        )
    else:
        bc = math.asin(
            math.sin(math.atan((center_psycial[0] - object_psycial[0]) /
                               math.sqrt((object_psycial[1] - center_psycial[1]) ** 2 + f ** 2))) / math.cos(a1)
        )
    bc_now = np.rad2deg(bc)

    if object_psycial[0] - center_psycial[0] >= 0:
        pan = pos_now[0] + bc_now if reverse_pan else pos_now[0] - bc_now
    else:
        pan = pos_now[0] - bc_now if reverse_pan else pos_now[0] + bc_now

    tilt = (pos_now[1] + ac_now) if reverse_tilt else (pos_now[1] - ac_now)

    pan += pan_offset_value
    tilt += tilt_offset_value
    if tilt < -5:
        tilt = -5

    pan = float(np.round(pan, 1))
    tilt = float(np.round(tilt, 1))
    return [pan, tilt]


# ==========================================================
# B) zoom 估计（三策略共用底层双轴估计）
# ==========================================================
def onviftosdk_z(x):
    return (22 * x + 1)


def load_camera_config():
    """
    从项目中的 camera_config/camera_config.py 重新加载微调后的参数。
    返回纯字典，同时将参数写入本次实验的 config.json，便于复现。
    """
    try:
        module = importlib.import_module("camera_config.camera_config")
        module = importlib.reload(module)
        raw = module.CAMERA_CONFIG
    except Exception as exc:
        raise RuntimeError(
            "无法加载 camera_config.camera_config.CAMERA_CONFIG，"
            "请确认项目中的 camera_config/camera_config.py 已更新。"
        ) from exc

    required = ("k1", "k2", "k3")
    result = {}
    for axis in ("horizontal", "vertical"):
        if axis not in raw:
            raise ValueError(f"CAMERA_CONFIG 缺少 {axis} 参数")
        result[axis] = {}
        for key in required:
            if key not in raw[axis]:
                raise ValueError(f"CAMERA_CONFIG[{axis!r}] 缺少 {key}")
            result[axis][key] = float(raw[axis][key])
    return result


def zoom_axis_estimates(
    length, height, viewing_angle_dict,
    canvas_w=2560, canvas_h=1440, camera_config=None
):
    if camera_config is None:
        camera_config = load_camera_config()

    kH1 = camera_config['horizontal']['k1']
    kH2 = camera_config['horizontal']['k2']
    kH3 = camera_config['horizontal']['k3']
    kV1 = camera_config['vertical']['k1']
    kV2 = camera_config['vertical']['k2']
    kV3 = camera_config['vertical']['k3']

    # length/height 分别对应 ROI 的水平、垂直目标尺寸。
    # 本脚本的 p_star 仍定义为矩形 ROI 的面积占比；
    # ROI 长宽比会改变 p_pre/p_high 和可采样的目标占比范围，
    # 而 ZH/ZV 的差异仍由两个方向各自的 FOV 标定曲线决定。
    length = max(float(length), 1.0)
    height = max(float(height), 1.0)

    FOVH_need = np.rad2deg(
        2 * np.arctan((length / float(canvas_w)) * np.tan(np.deg2rad((viewing_angle_dict['x']) / 2.0)))
    )
    FOVV_need = np.rad2deg(
        2 * np.arctan((height / float(canvas_h)) * np.tan(np.deg2rad((viewing_angle_dict['y']) / 2.0)))
    )

    eps = 1e-6
    FOVH_need = max(FOVH_need, kH1 + eps)
    FOVV_need = max(FOVV_need, kV1 + eps)

    z1 = (kH2 / (np.log(FOVH_need / kH1))) - kH3
    z2 = (kV2 / (np.log(FOVV_need / kV1))) - kV3
    return float(onviftosdk_z(z1)), float(onviftosdk_z(z2))


def combine_zoom(z_h: float, z_v: float, mode: str) -> float:
    """三策略合成：max / min / mean。"""
    if mode == "max":
        return max(z_h, z_v)
    if mode == "min":
        return min(z_h, z_v)
    if mode == "mean":
        return (z_h + z_v) / 2.0
    raise ValueError(f"unknown combine mode: {mode}")


def snap_zoom(z_raw: float, cfg) -> float:
    """边界夹取 + 按 zoom_step 向下网格化。"""
    z_bounded = min(cfg.z_max, max(cfg.z_min, z_raw))
    return round(cfg.z_min + math.floor((z_bounded - cfg.z_min) / cfg.zoom_step + 1e-8) * cfg.zoom_step, 10)


# ==========================================================
# 1) ArUco 检测
# ==========================================================
def get_aruco_dict(name: str):
    m = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
        "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
        "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
        "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    }
    if name not in m:
        raise ValueError(f"Unsupported aruco dict: {name}, choose from {list(m.keys())}")
    return cv2.aruco.getPredefinedDictionary(m[name])


def make_aruco_params():
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 10
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 4.0
    params.polygonalApproxAccuracyRate = 0.03
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 30
    params.cornerRefinementMinAccuracy = 0.1
    return params


def detect_aruco_pair_roi(
    img_bgr,
    aruco_dict,
    params,
    aruco_ids=(0, 1),
    max_y_offset_ratio=0.35,
    min_vertical_overlap_ratio=0.65,
    max_marker_height_ratio=1.50,
):
    """
    检测两个指定 ArUco，并以二者外接边界构造水平矩形 ROI。

    aruco_ids:
        两个需要检测的 ID。默认 (0, 1)，不要求 ID 顺序与左右顺序一致。
    max_y_offset_ratio:
        两个标志中心的垂直偏差 / 平均标志高度的最大允许值。
    min_vertical_overlap_ratio:
        两个标志垂直区间交叠长度 / 较小标志高度的最小值。
    max_marker_height_ratio:
        两个标志外接框高度的最大比例，避免尺寸差异过大。

    返回:
        ROI 的 cx/cy/bw/bh，以及两个标志和 ROI 的几何诊断信息。
        若未同时检测到两个 ID，返回 None。
        若检测到但排列不符合水平 ROI 要求，抛出 ValueError。
    """
    aruco_ids = tuple(int(x) for x in aruco_ids)
    if len(aruco_ids) != 2 or aruco_ids[0] == aruco_ids[1]:
        raise ValueError("aruco_ids 必须包含两个不同的 ArUco ID")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)

    detected_ids = None if ids is None else ids.flatten().tolist()
    print("检出的 ArUco ID:", detected_ids, flush=True)

    if ids is None or len(ids) == 0:
        return None

    # 每个目标 ID 只保留面积最大的检测结果，避免重复检测干扰。
    selected = {}
    ids_flat = ids.flatten()

    for i, marker_id in enumerate(ids_flat):
        marker_id = int(marker_id)
        if marker_id not in aruco_ids:
            continue

        pts = corners[i].reshape(-1, 2).astype(float)
        x_min, y_min = np.min(pts, axis=0)
        x_max, y_max = np.max(pts, axis=0)

        bw = float(x_max - x_min)
        bh = float(y_max - y_min)
        if bw <= 0 or bh <= 0:
            continue

        item = {
            "id": marker_id,
            "pts": pts,
            "x1": float(x_min),
            "y1": float(y_min),
            "x2": float(x_max),
            "y2": float(y_max),
            "cx": float((x_min + x_max) / 2.0),
            "cy": float((y_min + y_max) / 2.0),
            "bw": bw,
            "bh": bh,
            "area": bw * bh,
        }

        if marker_id not in selected or item["area"] > selected[marker_id]["area"]:
            selected[marker_id] = item

    if any(marker_id not in selected for marker_id in aruco_ids):
        missing = [marker_id for marker_id in aruco_ids if marker_id not in selected]
        print(f"未同时检测到两个标志，缺少 ID={missing}", flush=True)
        return None

    markers = sorted((selected[aruco_ids[0]], selected[aruco_ids[1]]),
                     key=lambda item: item["cx"])
    left_marker, right_marker = markers

    # 检查两个标志是否确实左右排列。
    if right_marker["cx"] <= left_marker["cx"]:
        raise ValueError("两个 ArUco 的左右位置关系异常")

    h_min = min(left_marker["bh"], right_marker["bh"])
    h_max = max(left_marker["bh"], right_marker["bh"])
    height_ratio = h_max / max(h_min, 1e-8)

    if height_ratio > max_marker_height_ratio:
        raise ValueError(
            f"两个 ArUco 尺寸差异过大：高度比例={height_ratio:.3f}"
        )

    # 检查两个标志的垂直对齐程度。
    y_offset = abs(left_marker["cy"] - right_marker["cy"])
    mean_height = (left_marker["bh"] + right_marker["bh"]) / 2.0
    y_offset_ratio = y_offset / max(mean_height, 1e-8)

    if y_offset_ratio > max_y_offset_ratio:
        raise ValueError(
            "两个 ArUco 未水平对齐："
            f"中心垂直偏差={y_offset:.2f}px，"
            f"相对偏差={y_offset_ratio:.3f}"
        )

    overlap = max(
        0.0,
        min(left_marker["y2"], right_marker["y2"])
        - max(left_marker["y1"], right_marker["y1"])
    )
    vertical_overlap_ratio = overlap / max(h_min, 1e-8)

    if vertical_overlap_ratio < min_vertical_overlap_ratio:
        raise ValueError(
            "两个 ArUco 的垂直重叠不足："
            f"overlap_ratio={vertical_overlap_ratio:.3f}"
        )

    # ROI 使用两个标志最外侧边界构成的轴对齐矩形。
    roi_x1 = min(left_marker["x1"], right_marker["x1"])
    roi_y1 = min(left_marker["y1"], right_marker["y1"])
    roi_x2 = max(left_marker["x2"], right_marker["x2"])
    roi_y2 = max(left_marker["y2"], right_marker["y2"])

    roi_w = float(roi_x2 - roi_x1)
    roi_h = float(roi_y2 - roi_y1)
    roi_cx = float((roi_x1 + roi_x2) / 2.0)
    roi_cy = float((roi_y1 + roi_y2) / 2.0)

    return {
        "cx": roi_cx,
        "cy": roi_cy,
        "bw": roi_w,
        "bh": roi_h,
        "roi_x1": roi_x1,
        "roi_y1": roi_y1,
        "roi_x2": roi_x2,
        "roi_y2": roi_y2,
        "roi_aspect_ratio": roi_w / max(roi_h, 1e-8),
        "marker_left_id": left_marker["id"],
        "marker_right_id": right_marker["id"],
        "marker_left_cx": left_marker["cx"],
        "marker_left_cy": left_marker["cy"],
        "marker_right_cx": right_marker["cx"],
        "marker_right_cy": right_marker["cy"],
        "marker_y_offset_px": y_offset,
        "marker_y_offset_ratio": y_offset_ratio,
        "marker_vertical_overlap_ratio": vertical_overlap_ratio,
        "marker_height_ratio": height_ratio,
        "marker_boxes": [
            (left_marker["x1"], left_marker["y1"],
             left_marker["x2"], left_marker["y2"]),
            (right_marker["x1"], right_marker["y1"],
             right_marker["x2"], right_marker["y2"]),
        ],
    }


def draw_debug(img, frame, title: str):
    """绘制两个 ArUco 标志及其共同定义的矩形 ROI。"""
    vis = img.copy()
    x1, y1 = int(round(frame["roi_x1"])), int(round(frame["roi_y1"]))
    x2, y2 = int(round(frame["roi_x2"])), int(round(frame["roi_y2"]))

    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.drawMarker(
        vis, (int(round(frame["cx"])), int(round(frame["cy"]))),
        (0, 0, 255), cv2.MARKER_CROSS, 25, 2
    )

    for marker_box in frame.get("marker_boxes", []):
        mx1, my1, mx2, my2 = [int(round(v)) for v in marker_box]
        cv2.rectangle(vis, (mx1, my1), (mx2, my2), (255, 0, 255), 2)

    cv2.drawMarker(
        vis, (vis.shape[1] // 2, vis.shape[0] // 2),
        (0, 255, 0), cv2.MARKER_CROSS, 25, 2
    )
    cv2.putText(
        vis, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 0), 2
    )
    return vis


# ==========================================================
# 2) SDK 截图：目录差分定位新文件
# ==========================================================
def _list_images(dir_path: str) -> Dict[str, float]:
    out = {}
    if not os.path.isdir(dir_path):
        return out
    for fn in os.listdir(dir_path):
        low = fn.lower()
        if not (low.endswith(".png") or low.endswith(".jpg") or low.endswith(".jpeg")):
            continue
        fp = os.path.join(dir_path, fn)
        try:
            out[fp] = os.path.getmtime(fp)
        except Exception:
            pass
    return out


def sdk_capture_to_file(tag: str, out_dir: str, max_wait_s: float = 4.0, poll_s: float = 0.05) -> str:
    before = _list_images(out_dir)
    utils.absoute_sdk_utils_gsoa.screenshot_save_api_test2(tag)

    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        after = _list_images(out_dir)

        new_files = [fp for fp in after.keys() if fp not in before]
        if new_files:
            new_files.sort(key=lambda x: after.get(x, 0.0), reverse=True)
            return new_files[0]

        changed = [fp for fp, mt in after.items() if fp in before and mt > before[fp] + 1e-6]
        if changed:
            changed.sort(key=lambda x: after.get(x, 0.0), reverse=True)
            return changed[0]

        time.sleep(poll_s)

    raise RuntimeError(f"SDK capture finished but cannot find new/updated image in {out_dir} (tag={tag}).")


# ==========================================================
# 3) PTZ 控制
# ==========================================================
def send_ptz_once(pan: float, tilt: float, zoom: float) -> bool:
    try:
        p = float(pan); t = float(tilt); z = float(zoom)
        if t < 0: t += 360.0
        if p < 0: p += 360.0
        ret = utils.absoute_sdk_utils_gsoa.send_ptz_once([p, t, z])
        return bool(ret)
    except Exception as e:
        print("[send_ptz_once] EXCEPTION:", repr(e))
        return False


def wait_ptz_arrived(target, timeout_s: float, err_p=1.0, err_t=1.0, err_z=0.3):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        pos = utils.absoute_sdk_utils_gsoa.pos_sdk()
        if pos is None:
            time.sleep(0.05)
            continue
        tp, tt, tz = float(target[0]), float(target[1]), float(target[2])
        np_, nt, nz = float(pos[0]), float(pos[1]), float(pos[2])

        dp = utils.ptz_move_cost.ang_diff_deg(tp, np_)
        dt = utils.ptz_move_cost.ang_diff_deg(tt, nt)
        dz = abs(tz - nz)

        if dp <= err_p + 1e-8 and dt <= err_t + 1e-8 and dz <= err_z + 1e-8:
            return (np_, nt, nz)
        time.sleep(0.05)
    return None


@dataclass
class ZoomTestCfg:
    sdk_img_dir: str = r"D:/pyprogramfile/yolov8_bytetrack/zoom_test_multi_strategy/test_img_zoom"
    out_root: str = "zoom_test_multi_strategy"
    aruco_dict: str = "DICT_4X4_50"
    # 两个水平放置的标志 ID；默认左、右标志分别为 0、1。
    aruco_ids: tuple = (0, 1)
    marker_pair_y_tolerance_ratio: float = 0.35
    marker_pair_min_vertical_overlap: float = 0.65
    marker_pair_max_height_ratio: float = 1.50
    # 累计有效配对测试目标：复用前一批49组，再补足至100组。
    target_valid_trials: int = 100
    previous_csv_path: str = r"zoom_test_multi_strategy/20261203_133810/zoom_results.csv"
    expected_previous_valid: int = 49
    # 额外补测的最大尝试次数；遮挡较多时可适当调大。
    max_additional_attempts: int = 250
    seed: int = 20261114
    z_min: float = 1.0
    z_max: float = 23.0
    zoom_step: float = 0.1
    ptz_timeout_s: float = 10.0
    zoom_err: float = 0.1
    angle_err_deg: float = 0.2
    settle_extra_s: float = 5.0
    detect_retry: int = 5
    detect_retry_sleep: float = 0.12
    align_max_iters: int = 6
    align_thr_px: float = 5.0
    principal_x: Optional[float] = None
    principal_y: Optional[float] = None
    reverse_pan: bool = True
    reverse_tilt: bool = True
    pan_offset: float = 0.0
    tilt_offset: float = 0.0
    border_margin_px: float = 2.0
    restore_pose: bool = True
    # 三种策略，按顺序执行
    strategies: tuple = ("max", "min", "mean")


class TrialError(RuntimeError):
    pass


def principal(frame, cfg):
    x = frame["W"] / 2 if cfg.principal_x is None else cfg.principal_x
    y = frame["H"] / 2 if cfg.principal_y is None else cfg.principal_y
    if not (0 <= x < frame["W"] and 0 <= y < frame["H"]):
        raise ValueError("主点坐标超出画面")
    return x, y


def center_error(frame, cfg):
    x, y = principal(frame, cfg)
    return math.hypot(frame["cx"] - x, frame["cy"] - y)


def area_ratio(frame):
    return frame["bw"] * frame["bh"] / (frame["W"] * frame["H"])


def complete_marker(frame, cfg):
    x, y, w, h = (frame[k] for k in ("cx", "cy", "bw", "bh"))
    b = cfg.border_margin_px
    return (w > 0 and h > 0 and x - w / 2 >= b and y - h / 2 >= b
            and x + w / 2 <= frame["W"] - b and y + h / 2 <= frame["H"] - b)


def measure(cfg, tag, dictionary, params, require_complete=True):
    last_geometry_error = None

    for attempt in range(cfg.detect_retry):
        path = sdk_capture_to_file(
            f"{tag}_{attempt + 1:02d}", cfg.sdk_img_dir
        )
        raw = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None

        if img is not None:
            try:
                det = detect_aruco_pair_roi(
                    img,
                    dictionary,
                    params,
                    aruco_ids=cfg.aruco_ids,
                    max_y_offset_ratio=cfg.marker_pair_y_tolerance_ratio,
                    min_vertical_overlap_ratio=cfg.marker_pair_min_vertical_overlap,
                    max_marker_height_ratio=cfg.marker_pair_max_height_ratio,
                )
            except ValueError as exc:
                last_geometry_error = str(exc)
                raise TrialError(f"invalid_aruco_pair_geometry:{last_geometry_error}") from exc

            if det is not None:
                h, w = img.shape[:2]
                frame = dict(path=path, W=w, H=h, **det)

                if require_complete and not complete_marker(frame, cfg):
                    raise TrialError("roi_near_image_boundary")

                # 将 ROI 及两个标志的检测结果保存为调试图，便于检查实际 ROI 是否正确。
                debug = draw_debug(img, frame, f"{tag} ROI={frame['bw']:.1f}x{frame['bh']:.1f}")
                debug_path = str(Path(path).with_name(Path(path).stem + "_roi.jpg"))
                ok, encoded = cv2.imencode(".jpg", debug)
                if ok:
                    encoded.tofile(debug_path)
                    frame["debug_path"] = debug_path

                return frame

        time.sleep(cfg.detect_retry_sleep)

    if last_geometry_error:
        raise TrialError(f"invalid_aruco_pair_geometry:{last_geometry_error}")
    raise TrialError(
        f"aruco_pair_not_detected:required_ids={tuple(cfg.aruco_ids)}"
    )


def get_position():
    ptz = utils.absoute_sdk_utils_gsoa.pos_sdk()
    if ptz is None:
        raise TrialError("ptz_read_failed")
    return tuple(float(v) for v in ptz)


def move_and_settle(pose, cfg):
    p, t, z = pose
    if not send_ptz_once(p, t, z):
        raise TrialError(f"ptz_command_failed:{pose}")
    got = wait_ptz_arrived(pose, cfg.ptz_timeout_s, cfg.angle_err_deg,
                           cfg.angle_err_deg, cfg.zoom_err)
    if got is None:
        raise TrialError(f"ptz_arrival_timeout:{pose}")
    time.sleep(cfg.settle_extra_s)
    actual = get_position()
    angle_diff = lambda a, b: abs((a - b + 180) % 360 - 180)
    if (angle_diff(actual[0], p) > cfg.angle_err_deg + 1e-8
            or angle_diff(actual[1], t) > cfg.angle_err_deg + 1e-8
            or abs(actual[2] - z) > cfg.zoom_err + 1e-8):
        raise TrialError(f"ptz_out_of_tolerance_after_settle:{pose}:{actual}")
    return actual


def read_fov():
    fov = utils.absoute_sdk_utils_gsoa.getGisInfo()
    if fov is None or "x" not in fov or "y" not in fov:
        raise TrialError("fov_read_failed")
    fov = {k: float(fov[k]) for k in ("x", "y")}
    if not all(0 < x < 180 for x in fov.values()):
        raise TrialError("invalid_fov")
    return fov


def align_marker(cfg, tag, dictionary, params):
    for i in range(cfg.align_max_iters + 1):
        frame = measure(cfg, f"{tag}_align{i}", dictionary, params)
        pos = get_position()
        if abs(pos[2] - cfg.z_min) > cfg.zoom_err + 1e-8:
            raise TrialError("alignment_not_at_initial_zoom")
        if center_error(frame, cfg) <= cfg.align_thr_px:
            return frame, pos
        if i == cfg.align_max_iters:
            break
        x, y = principal(frame, cfg)
        p, t = re_absoute_coordinate_test_invert(
            pos[:2], frame["cx"] - x + frame["W"] / 2, frame["cy"] - y + frame["H"] / 2,
            read_fov(), cfg.pan_offset, cfg.tilt_offset, frame["W"], frame["H"],
            reverse_pan=cfg.reverse_pan, reverse_tilt=cfg.reverse_tilt)
        print(
            f"[对中] {tag} 迭代={i} 水平偏差={frame['cx'] - x:+.1f}px "
            f"Pan={pos[0]:.1f} -> {p:.1f}",
            flush=True,
        )
        move_and_settle((p, t, cfg.z_min), cfg)
    raise TrialError(f"alignment_failed:{center_error(frame, cfg):.2f}px")


# 三类策略的字段前缀
STRATEGIES = ("max", "min", "mean")

BASE_FIELDS = (
    "batch valid_index i status stage error p_low p_high p_pre p_star "
    "align_err_px align_recheck_px max_center_err_px "
    "pan_now tilt_now z0 z_max_actual z_pre_actual fov_x fov_y "
    "p_roi w_roi h_roi z_h z_v z_axis_gap "
    "roi_width_px roi_height_px roi_aspect_ratio "
    "marker_left_id marker_right_id marker_y_offset_px "
    "marker_y_offset_ratio marker_vertical_overlap_ratio "
    "roi_debug_path "
    "unique_zoom_count zoom_spread zoom_pattern strategy_capture_count skip_reason "
    "low_path max_path pre_path"
).split()

STRATEGY_FIELDS = []
for s in STRATEGIES:
    STRATEGY_FIELDS += [
        f"{s}_z_raw", f"{s}_z_pred", f"{s}_z_act", f"{s}_z_clipped",
        f"{s}_p_post", f"{s}_err_signed", f"{s}_err_abs", f"{s}_err_rel",
        f"{s}_met_target", f"{s}_complete_target",
        f"{s}_post_center_err_px", f"{s}_post_path",
    ]

FIELDS = BASE_FIELDS + STRATEGY_FIELDS


def same_frame_size(reference, other):
    if (reference["W"], reference["H"]) != (other["W"], other["H"]):
        raise TrialError("frame_size_changed")


def run_trial(cfg, row, tag, pose, dictionary, params, rng, camera_config):
    # ---------- 对中 ----------
    row["stage"] = "align_at_initial_zoom"
    move_and_settle((pose[0], pose[1], cfg.z_min), cfg)
    low, reference = align_marker(cfg, tag, dictionary, params)
    pan, tilt, z0 = reference
    p_low = area_ratio(low)
    row.update(p_low=p_low, low_path=low["path"], pan_now=pan,
               tilt_now=tilt, z0=z0, align_err_px=center_error(low, cfg))

    # ---------- 测 max 边界 ----------
    row["stage"] = "measure_at_max_zoom"
    actual = move_and_settle((pan, tilt, cfg.z_max), cfg)
    row["z_max_actual"] = actual[2]
    high = measure(cfg, f"{tag}_max", dictionary, params, require_complete=False)
    same_frame_size(low, high)
    row.update(max_path=high["path"], max_center_err_px=center_error(high, cfg))
    if not complete_marker(high, cfg):
        raise TrialError("marker_near_image_boundary")
    p_high = area_ratio(high)
    row["p_high"] = p_high
    if not 0 < p_low < p_high <= 1:
        raise TrialError("invalid_measured_occupancy_bounds")

    # ---------- 复位复测 ----------
    row["stage"] = "verify_alignment_after_reset"
    actual = move_and_settle((pan, tilt, cfg.z_min), cfg)
    pre = measure(cfg, f"{tag}_pre", dictionary, params)
    same_frame_size(low, pre)
    p_pre = area_ratio(pre)
    err = center_error(pre, cfg)
    row.update(
        p_pre=p_pre,
        pre_path=pre["path"],
        align_recheck_px=err,
        z_pre_actual=actual[2],
        roi_width_px=pre["bw"],
        roi_height_px=pre["bh"],
        roi_aspect_ratio=pre["roi_aspect_ratio"],
        marker_left_id=pre["marker_left_id"],
        marker_right_id=pre["marker_right_id"],
        marker_y_offset_px=pre["marker_y_offset_px"],
        marker_y_offset_ratio=pre["marker_y_offset_ratio"],
        marker_vertical_overlap_ratio=pre["marker_vertical_overlap_ratio"],
        roi_debug_path=pre.get("debug_path"),
    )
    if err > cfg.align_thr_px:
        raise TrialError(f"alignment_lost_after_reset:{err:.2f}px")
    lower = max(p_low, p_pre)
    if not 0 < lower < p_high:
        raise TrialError("invalid_bounds_after_reset")

    # ---------- 规划：同一 p_star，三种 z 候选 ----------
    row["stage"] = "plan_zoom"
    p_star = rng.uniform(lower, p_high)
    row["p_star"] = p_star
    fov = read_fov()
    w, h = pre["W"], pre["H"]
    p_roi = p_pre / p_star
    w_roi, h_roi = math.sqrt(p_roi) * w, math.sqrt(p_roi) * h
    z_h, z_v = zoom_axis_estimates(
        w_roi, h_roi, fov, canvas_w=w, canvas_h=h,
        camera_config=camera_config
    )
    row.update(fov_x=fov["x"], fov_y=fov["y"], p_roi=p_roi,
               w_roi=w_roi, h_roi=h_roi, z_h=z_h, z_v=z_v,
               z_axis_gap=abs(z_h - z_v))

    plans = {}
    for s in STRATEGIES:
        z_raw = combine_zoom(z_h, z_v, s)
        z_pred = snap_zoom(z_raw, cfg)
        plans[s] = dict(z_raw=z_raw, z_pred=z_pred,
                        z_clipped=(z_raw < cfg.z_min or z_raw > cfg.z_max))
        row[f"{s}_z_raw"] = z_raw
        row[f"{s}_z_pred"] = z_pred
        row[f"{s}_z_clipped"] = plans[s]["z_clipped"]

    # ---------- 仅当本次 trial 的 max/min/mean 三个倍率全部相同时才共用一次实拍 ----------
    # 重要：不建立跨 trial 的倍率缓存；每次 trial 都必须重新实拍。
    # 只有三个策略量化后的倍率完全一致，才执行一次抓拍并将结果赋给三种策略。
    # 只要三者不完全一致，就分别执行 max、min、mean 三次抓拍，
    # 即使其中两个策略的倍率相同，也不复用它们的实拍结果。
    predicted_zooms = {s: plans[s]["z_pred"] for s in STRATEGIES}
    unique_zooms = sorted(set(predicted_zooms.values()))
    all_three_equal = (
        len(STRATEGIES) == 3
        and len(unique_zooms) == 1
        and set(STRATEGIES) == {"max", "min", "mean"}
    )
    row["unique_zoom_count"] = len(unique_zooms)
    row["zoom_spread"] = max(unique_zooms) - min(unique_zooms)
    row["zoom_pattern"] = ";".join(
        f"{s}={predicted_zooms[s]:.1f}" for s in STRATEGIES
    )
    row["strategy_capture_count"] = 0

    def capture_strategy_result(strategy_name, z_pred, capture_label):
        """在当前 trial 内执行一次指定倍率的实拍并计算占比误差。"""
        row["stage"] = f"execute_{capture_label}"
        actual = move_and_settle((pan, tilt, z_pred), cfg)

        row["stage"] = f"measure_{capture_label}"
        post = measure(
            cfg, f"{tag}_{capture_label}_post", dictionary, params,
            require_complete=False
        )
        same_frame_size(pre, post)

        complete = complete_marker(post, cfg)
        result = {
            "z_act": actual[2],
            "p_post": None,
            "err_signed": None,
            "err_abs": None,
            "err_rel": None,
            "met_target": False,
            "complete_target": complete,
            "post_center_err_px": center_error(post, cfg),
            "post_path": post["path"],
        }
        if complete:
            p_post = area_ratio(post)
            residual = p_post - p_star
            result.update({
                "p_post": p_post,
                "err_signed": residual,
                "err_abs": abs(residual),
                "err_rel": abs(residual) / p_star,
                "met_target": p_post >= p_star,
            })
        row["strategy_capture_count"] += 1
        return result

    if all_three_equal:
        # 本次 max/min/mean 完全相同：只抓拍一次，三种策略共享同一张图。
        shared_zoom = predicted_zooms["max"]
        print(
            f"[本次测试倍率完全一致] max=mean=min={shared_zoom:.1f}，"
            "本次仅抓拍一次，测量结果同时用于 max、mean、min",
            flush=True,
        )
        shared_result = capture_strategy_result(
            "shared", shared_zoom, "shared_max_mean_min"
        )
        for strategy_name in STRATEGIES:
            for field, value in shared_result.items():
                row[f"{strategy_name}_{field}"] = value
    else:
        # 三个倍率并非全部相同：每个策略都独立实拍，不进行任何倍率复用。
        print(
            "[本次测试倍率不完全一致] "
            + ", ".join(
                f"{name}={predicted_zooms[name]:.1f}" for name in STRATEGIES
            )
            + "；max、mean、min 分别抓拍，不复用任何策略的实拍结果",
            flush=True,
        )
        for strategy_name in STRATEGIES:
            z_pred = predicted_zooms[strategy_name]
            result = capture_strategy_result(
                strategy_name, z_pred, strategy_name
            )
            for field, value in result.items():
                row[f"{strategy_name}_{field}"] = value

    # 三种策略均已获得本次 trial 的实测结果后，才标记为 measured。
    row["status"] = "measured"
    row["stage"] = "finished"


def _summary_for_strategy(rows, s):
    """按策略聚合统计；兼容当前运行的数值和历史 CSV 读入的字符串。"""
    valid = [
        r for r in rows
        if _as_float_or_none(r.get(f"{s}_p_post")) is not None
        and _as_float_or_none(r.get(f"{s}_err_signed")) is not None
    ]
    if not valid:
        return dict(valid=0)
    n = len(valid)
    errs = [_as_float_or_none(r[f"{s}_err_signed"]) for r in valid]
    rels = [_as_float_or_none(r[f"{s}_err_rel"]) for r in valid]
    met = [_as_bool(r.get(f"{s}_met_target")) for r in valid]
    clipped = [_as_bool(r.get(f"{s}_z_clipped")) for r in rows]
    return dict(
        valid=n,
        met_target_count=sum(met),
        met_fraction_valid=sum(met) / n,
        bias=sum(errs) / n,
        mae=sum(abs(e) for e in errs) / n,
        rmse=math.sqrt(sum(e * e for e in errs) / n),
        mape=100 * sum(x for x in rels if x is not None) / n,
        zoom_clipped_count=sum(clipped),
    )



def _as_bool(value):
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def _as_float_or_none(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _is_valid_paired_trial(row, strategies):
    """
    有效配对测试的定义：
    1) 完成整个 trial；
    2) 所有策略均有完整 ROI 的实测占比；
    3) 不要求 met_target=True，避免按结果好坏筛选样本。
    """
    if row.get("status") != "measured" or row.get("stage") != "finished":
        return False
    if _as_float_or_none(row.get("p_star")) is None:
        return False
    return all(
        _as_float_or_none(row.get(f"{s}_p_post")) is not None
        for s in strategies
    )


def _load_previous_batch(cfg, camera_config_used):
    previous_csv = Path(cfg.previous_csv_path).expanduser()
    if not previous_csv.is_file():
        raise FileNotFoundError(
            "找不到上一批实验 CSV："
            f"{previous_csv.resolve()}\n"
            "请将 ZoomTestCfg.previous_csv_path 修改为上一批 "
            "zoom_results.csv 的实际路径。"
        )

    previous_config_path = previous_csv.parent / "config.json"
    if not previous_config_path.is_file():
        raise FileNotFoundError(
            f"上一批实验缺少配置快照：{previous_config_path}\n"
            "为保证两批实验可比，请勿在无法核对配置时直接合并。"
        )

    previous_config = json.loads(previous_config_path.read_text(encoding="utf-8"))
    previous_camera_config = previous_config.get("camera_config_used")
    if previous_camera_config is None:
        raise RuntimeError(
            "上一批 config.json 未记录 camera_config_used，无法确认拟合参数一致。"
        )
    if previous_camera_config != camera_config_used:
        raise RuntimeError(
            "当前 camera_config 与上一批实验不一致。"
            "为避免合并不同相机模型的数据，已停止。"
        )

    # 影响几何测量、Zoom 估计和实际执行的关键设置必须保持一致。
    match_keys = (
        "aruco_dict", "aruco_ids",
        "marker_pair_y_tolerance_ratio",
        "marker_pair_min_vertical_overlap",
        "marker_pair_max_height_ratio",
        "z_min", "z_max", "zoom_step",
        "align_thr_px", "principal_x", "principal_y",
        "reverse_pan", "reverse_tilt",
        "pan_offset", "tilt_offset", "border_margin_px",
        "ptz_timeout_s", "zoom_err", "angle_err_deg",
        "settle_extra_s", "detect_retry", "detect_retry_sleep",
        "align_max_iters", "seed", "strategies",
    )
    current_config = vars(cfg)
    mismatches = []
    for key in match_keys:
        old_value = previous_config.get(key)
        new_value = current_config.get(key)
        if key in ("aruco_ids", "strategies"):
            old_value = list(old_value) if old_value is not None else None
            new_value = list(new_value) if new_value is not None else None
        if old_value != new_value:
            mismatches.append((key, old_value, new_value))
    if mismatches:
        details = "\n".join(
            f"  {k}: previous={old!r}, current={new!r}"
            for k, old, new in mismatches
        )
        raise RuntimeError("两批实验的关键配置不一致，停止合并：\n" + details)

    with previous_csv.open("r", newline="", encoding="utf-8-sig") as f:
        previous_rows = list(csv.DictReader(f))

    # 仅按测量完整性定义有效，不按误差大小或是否达标筛选。
    previous_valid_rows = [
        r for r in previous_rows
        if _is_valid_paired_trial(r, cfg.strategies)
    ]
    if len(previous_valid_rows) != cfg.expected_previous_valid:
        raise RuntimeError(
            f"上一批有效配对测试数为 {len(previous_valid_rows)}，"
            f"与预期 {cfg.expected_previous_valid} 不一致。"
            "请核实 CSV，不能静默改变历史样本数。"
        )

    print(
        f"[历史数据] 尝试={len(previous_rows)}，"
        f"有效配对测试={len(previous_valid_rows)}，"
        f"未完成/无效={len(previous_rows) - len(previous_valid_rows)}",
        flush=True,
    )
    return previous_rows, previous_valid_rows, previous_config


def run_zoom_test(cfg):
    if (
        cfg.target_valid_trials < 1
        or cfg.expected_previous_valid < 0
        or cfg.max_additional_attempts < 1
        or not (1 == cfg.z_min < cfg.z_max <= 23)
        or cfg.zoom_step <= 0
    ):
        raise ValueError(
            "检查有效测试目标、历史有效数、补测上限、Zoom 范围和倍率步长"
        )

    if not Path(cfg.sdk_img_dir).is_dir():
        raise RuntimeError(f"SDK 抓拍目录不存在：{cfg.sdk_img_dir}")

    global STRATEGIES
    STRATEGIES = tuple(cfg.strategies)
    base = BASE_FIELDS
    extra = []
    for s in STRATEGIES:
        extra += [
            f"{s}_z_raw", f"{s}_z_pred", f"{s}_z_act", f"{s}_z_clipped",
            f"{s}_p_post", f"{s}_err_signed", f"{s}_err_abs", f"{s}_err_rel",
            f"{s}_met_target", f"{s}_complete_target",
            f"{s}_post_center_err_px", f"{s}_post_path",
        ]
    fieldnames = base + extra

    # 每次启动时加载当前微调参数，并与上一批参数快照核对。
    camera_config_used = load_camera_config()
    print("[本次使用的相机标定参数]")
    print(json.dumps(camera_config_used, ensure_ascii=False, indent=2), flush=True)

    if len(tuple(cfg.aruco_ids)) != 2 or len(set(cfg.aruco_ids)) != 2:
        raise ValueError("请在 aruco_ids 中配置两个不同的 ArUco ID")
    if cfg.marker_pair_y_tolerance_ratio <= 0:
        raise ValueError("marker_pair_y_tolerance_ratio 必须大于 0")
    if not 0 < cfg.marker_pair_min_vertical_overlap <= 1:
        raise ValueError("marker_pair_min_vertical_overlap 必须在 (0, 1] 内")
    if cfg.marker_pair_max_height_ratio < 1:
        raise ValueError("marker_pair_max_height_ratio 必须不小于 1")

    previous_rows, previous_valid_rows, previous_config = _load_previous_batch(
        cfg, camera_config_used
    )
    previous_valid_count = len(previous_valid_rows)
    if previous_valid_count >= cfg.target_valid_trials:
        raise RuntimeError(
            f"上一批已有 {previous_valid_count} 次有效测试，"
            f"已达到/超过目标 {cfg.target_valid_trials}，无需补测。"
        )
    needed_valid = cfg.target_valid_trials - previous_valid_count

    print(
        f"[补测计划] 历史有效={previous_valid_count}，"
        f"目标有效={cfg.target_valid_trials}，"
        f"本次需补充={needed_valid}，"
        f"最多新增尝试={cfg.max_additional_attempts}",
        flush=True,
    )
    print(
        f"[ArUco ROI] 使用 ID={tuple(cfg.aruco_ids)}，"
        "按两个标志的最外侧边界构造水平矩形 ROI",
        flush=True,
    )

    dictionary, params = get_aruco_dict(cfg.aruco_dict), make_aruco_params()
    start_pose = get_position()

    out = Path(cfg.out_root) / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)

    config_snapshot = vars(cfg).copy()
    config_snapshot["camera_config_module"] = "camera_config.camera_config"
    config_snapshot["camera_config_used"] = camera_config_used
    config_snapshot["previous_csv_path"] = str(
        Path(cfg.previous_csv_path).resolve()
    )
    config_snapshot["previous_valid_count"] = previous_valid_count
    config_snapshot["target_valid_trials"] = cfg.target_valid_trials
    config_snapshot["additional_valid_required"] = needed_valid
    config_snapshot["supplemental_start_pose"] = list(start_pose)
    (out / "config.json").write_text(
        json.dumps(config_snapshot, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 将随机数序列推进到上一批结束位置，避免补测重复上一批的 p_star 序列。
    rng = random.Random(cfg.seed)
    previous_random_draws = sum(
        1 for r in previous_rows
        if _as_float_or_none(r.get("p_star")) is not None
    )
    for _ in range(previous_random_draws):
        rng.random()

    # 历史记录全部保留；未完成记录也保留，但不计入有效样本。
    all_rows = []
    valid_index = 0
    for old in previous_rows:
        row = dict(old)
        row["batch"] = "previous"
        if _is_valid_paired_trial(row, cfg.strategies):
            valid_index += 1
            row["valid_index"] = valid_index
        else:
            row["valid_index"] = ""
        all_rows.append(row)

    new_rows = []
    next_i = max(
        [
            int(float(r["i"]))
            for r in previous_rows
            if str(r.get("i", "")).strip()
        ] or [0]
    ) + 1
    attempted_new = 0
    valid_total = previous_valid_count
    start_time = time.time()

    cumulative_path = out / "zoom_results.csv"
    supplement_path = out / "zoom_results_supplement.csv"

    def write_row(writer, row, file_obj):
        writer.writerow({k: row.get(k, "") for k in fieldnames})
        file_obj.flush()

    try:
        with cumulative_path.open("w", newline="", encoding="utf-8-sig") as fc, \
             supplement_path.open("w", newline="", encoding="utf-8-sig") as fs:
            cumulative_writer = csv.DictWriter(
                fc, fieldnames=fieldnames, extrasaction="ignore"
            )
            supplement_writer = csv.DictWriter(
                fs, fieldnames=fieldnames, extrasaction="ignore"
            )
            cumulative_writer.writeheader()
            supplement_writer.writeheader()

            for old_row in all_rows:
                write_row(cumulative_writer, old_row, fc)

            while (
                valid_total < cfg.target_valid_trials
                and attempted_new < cfg.max_additional_attempts
            ):
                attempted_new += 1
                trial_i = next_i + attempted_new - 1
                row = {
                    "batch": "supplement",
                    "valid_index": "",
                    "i": trial_i,
                    "status": "failed",
                    "stage": "not_started",
                }
                tag = f"zmulti_{out.name}_{trial_i:03d}"

                try:
                    run_trial(
                        cfg, row, tag, start_pose,
                        dictionary, params, rng, camera_config_used
                    )
                    if _is_valid_paired_trial(row, cfg.strategies):
                        valid_total += 1
                        row["valid_index"] = valid_total
                    else:
                        row["status"] = "failed"
                        row["error"] = (
                            "incomplete_paired_measurement:"
                            "one_or_more_strategy_occupancies_missing"
                        )
                except Exception as exc:
                    # 遮挡、标志未检出、PTZ/SDK异常均记录为失败尝试，
                    # 随后继续补测；不按误差大小或是否达到阈值剔除。
                    row["status"] = "failed"
                    row["error"] = f"{type(exc).__name__}:{exc}"

                new_rows.append(row)
                all_rows.append(row)
                write_row(cumulative_writer, row, fc)
                write_row(supplement_writer, row, fs)

                msg = (
                    f"[补测 {attempted_new}/{cfg.max_additional_attempts}] "
                    f"累计有效={valid_total}/{cfg.target_valid_trials} "
                    f"本次={row['status']} stage={row.get('stage')}"
                )
                if row.get("p_star") not in (None, ""):
                    msg += f" p*={float(row['p_star']):.6f}"
                if row.get("zoom_pattern"):
                    msg += (
                        f" | {row.get('zoom_pattern')}"
                        f" | 唯一倍率实拍={row.get('strategy_capture_count', 0)}"
                    )
                if row.get("error"):
                    msg += f" | {row['error']}"
                print(msg, flush=True)

            target_reached = valid_total >= cfg.target_valid_trials

    finally:
        valid_all = [
            r for r in all_rows
            if _is_valid_paired_trial(r, cfg.strategies)
        ]
        valid_new = [
            r for r in new_rows
            if _is_valid_paired_trial(r, cfg.strategies)
        ]
        failed_new = [
            r for r in new_rows
            if not _is_valid_paired_trial(r, cfg.strategies)
        ]

        summary = dict(
            target_valid_trials=cfg.target_valid_trials,
            previous_attempted=len(previous_rows),
            previous_valid=len(previous_valid_rows),
            previous_failed=len(previous_rows) - len(previous_valid_rows),
            supplemental_attempted=len(new_rows),
            supplemental_valid=len(valid_new),
            supplemental_failed=len(failed_new),
            total_attempted=len(all_rows),
            total_valid=len(valid_all),
            target_reached=(
                len(valid_all) >= cfg.target_valid_trials
            ),
            failed_by_stage=dict(Counter(
                r.get("stage", "unknown")
                for r in all_rows
                if not _is_valid_paired_trial(r, cfg.strategies)
            )),
            failure_reasons=dict(Counter(
                str(r.get("error") or "unknown")
                for r in all_rows
                if not _is_valid_paired_trial(r, cfg.strategies)
            )),
            elapsed_s=time.time() - start_time,
            strategies={
                s: _summary_for_strategy(valid_all, s)
                for s in cfg.strategies
            },
        )
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if cfg.restore_pose:
            try:
                move_and_settle(start_pose, cfg)
            except Exception as exc:
                print(f"相机回初始姿态失败：{exc}", flush=True)

    print(f"[累计结果] {json.dumps(summary, ensure_ascii=False, indent=2)}")
    print(f"结果目录：{out.resolve()}")
    if not summary["target_reached"]:
        print(
            "[提示] 已达到补测尝试上限，但尚未获得目标数量的有效测试。"
            "可检查失败原因后增大 max_additional_attempts 继续补测。",
            flush=True,
        )
    return out


if __name__ == "__main__":
    run_zoom_test(ZoomTestCfg(
        target_valid_trials=100,
        previous_csv_path=r"zoom_test_multi_strategy/20261203_133810/zoom_results.csv",
        expected_previous_valid=49,
        max_additional_attempts=250,
        reverse_pan=False,
        reverse_tilt=False,
        strategies=("max", "min", "mean"),
    ))
