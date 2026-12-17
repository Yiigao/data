# -*- coding: utf-8 -*-
"""
PTZ审稿补充实验一体化脚本（单文件，无命令行参数）

运行环境：放在原项目中，在顶部设置PROJECT_ROOT。需要numpy、scipy及原项目的
utils/translate_z.py、utils/pixel_to_pt.py、utils/ptz_move_cost.py。
第三方依赖安装：pip install numpy "scipy>=1.9"；绘图可选pip install matplotlib。
正式默认运行五组主方法与两个CETSP参考。顶部RUN_CETSP控制参考组。
做相机实测前：将REPLAY_RUN_DIRECTORY设为保存的pilot/formal/reference目录，
固定REPLAY_*筛选项，再切换MODE='replay'。statistics使用同一目录设置。
场景生成/候选生成/beam集合组织已内置，来源为用户附件，不需要static_cap或原批量文件。

MODE='pilot'：五组方法及小规模CETSP；规模统一在TARGET_COUNTS等顶部参数设置。
MODE='formal'：五组正式方法及启用的CETSP参考；规模由顶部三个参数控制。
MODE='reference'：小规模独立离散CETSP参考（Full、joint、fixed），复用同一场景库。
MODE='replay'：只回放已保存路径，不重新规划；延迟加载原相机SDK。
MODE='camera_statistics'：只重算 REPLAY_RESUME_SESSION 的实机回放统计，无需连接相机。
MODE='statistics'：仅重新汇总、配对统计与CSV输出。
MODE='diagnostics'：读取已保存结果，导出原始/归一化/执行坐标与逐维差值，不连接相机、不重新求解。
MODE='selftest'：纯本地功能检查，不访问服务/设备、不需要utils。

注意：默认时间函数被声明为只含运动和对焦，须核对原utils实现；若还含固定开销，
在TIME_FUNCTION_INCLUDED_CMD_S/TIME_FUNCTION_INCLUDED_ACQ_S中填写已包含部分。
从原函数扣除已包含常数后，每次抓拍统一对齐时间模型加Tcmd0.01310+Tacq0.08942秒。
不能用模拟结果声称相机实测。覆盖率仅对应构造的分层PTZ多边形模型。
离散CETSP的最优解/下界仅针对保存的有限采样点集，不是连续全局最优。
相机读取、真实回放、CETSP MILP分别在独立进程中运行，保留worker日志；不启用重复OpenMP运行库绕过选项。
默认READ_CAMERA_FOV=True会查询相机视场角和位置，不会移动、对焦或抓拍；只有MODE='replay'才执行保存路径。
覆盖验收允许每维0.1误差，同时保存严格覆盖率；采样与优化仍使用严格可行域。
"""
from __future__ import annotations
import ast
import csv
from contextlib import contextmanager
import datetime as dt
import hashlib
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback
import types
import urllib.request
import urllib.error
import subprocess
import tempfile
import uuid

# ==================== 用户只需修改本节 ====================
MODE = 'camera_statistics'      # pilot / formal / reference / replay / camera_statistics / statistics / diagnostics / selftest
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / 'ptz_review_experiments'
RESUME_RUN_DIRECTORY = None  # 默认每次建立新目录；续跑时填写已有运行目录的完整路径
EXPERIMENT_ID = 'review_v1'     # 项目标签；规模/参数变化自动分目录，无需手工更换
SCENE_LIBRARY = OUTPUT_ROOT / 'shared_scenes_v1'
API_EUCLIDEAN = 'http://172.31.97.249:8888/api/gsoa/euclidean'
API_PTZ = 'http://172.31.97.249:8888/api/gsoa/ptz'
API_OGSOA = 'http://172.31.97.249:7777/api/gsoa'
METHOD_SOLVE_LIMIT_S = 120  # 每场景、每方法、每次重复的规划墙钟预算（秒）
API_SERVER_TIME_UNIT = 'ms'   # 依据原批量程序；若服务实际返回秒，改为s
API_SEED_FIELD = None          # 仅当服务支持时填字段名；默认不发送未知字段
API_RETURNS_CLOSED_TOUR = True  # 若返回重复的首点作为闭合副本，仅移除该副本
API_START_MATCH_ATOL = 1e-6    # 仅用于识别固定起点的浮点误差，独立于覆盖容差
METHODS = ['Full', 'No-grouping', 'Geometry-cost', 'OGSOA-GRO', 'Original-Greedy']
RUN_CETSP = True
CETSP_FIXED_SET = True
CETSP_ENUMERATION_LIMIT_S = 100  # 联合枚举另受当前方法剩余预算的一半约束
CETSP_MAX_N = 100               # pilot和正式均受此上限控制；确认耗时后可改20
CETSP_MAX_SAMPLES = 180
CETSP_LAYERS_PER_REGION = 3
CETSP_POINTS_PER_LAYER = 'center'  # center / center_corners
CETSP_MIP_REL_GAP = 0.0
# 三种规划模式均使用这组规模；改变规模后自动建立新结果目录。
TARGET_COUNTS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]                   # 正式示例：[10, 20, 40, 70, 100]
SCENES_PER_SETTING = 5                    # 每个目标数×重叠设置的独立场景数
PLANNER_REPEATS = 5                       # 四组接口与两个CETSP每场景各5次；确定性Greedy一次
OVERLAPS = ['low', 'medium', 'high']
PRINT_SCENE_SUMMARY = True
EXPORT_COORDINATE_DIAGNOSTICS = True
AUTO_RECORD_FAILURES = True  # 所有失败自动归档；不需要切换diagnostics模式
DIAGNOSTICS_METHODS = ['No-grouping','OGSOA-GRO','Full','Geometry-cost']
DIAGNOSTICS_SCENE_IDS = []   # 空列表导出全部场景；也可填['N050_medium_000']
BASE_SEED = 20261013
SCIPY_WORKER_PYTHON = sys.executable  # 可指定单独的干净SciPy环境python.exe
CAMERA_WORKER_PYTHON = sys.executable # 使用原项目能连接设备的解释器
WORKER_STARTUP_ALLOWANCE_S = 60
READ_CAMERA_FOV = True          # 启动时从相机读取，失败直接报错；不会移动或抓拍
CAMERA_FOV_ZOOM_TOLERANCE = 0.1
VIEW_FOV = {'x': 49.96, 'y': 29.36}  # 仅READ_CAMERA_FOV=False时使用此手动值
SCENE_REFERENCE_PAN_TILT = [0.0, 0.0]  # 生成广域场景的相机朝向，供像素反投影使用
SNAPSHOT_ZOOM = 1.0
START_PTZ = [*SCENE_REFERENCE_PAN_TILT, SNAPSHOT_ZOOM]  # batch按画布中心重新计算
IMAGING_RATIO = 0.01
T_CMD_S = 0.01310
T_ACQ_S = 0.08942
TIME_FUNCTION_INCLUDED_CMD_S = 0.0
TIME_FUNCTION_INCLUDED_ACQ_S = 0.0
TIME_MODEL_DESCRIPTION = 'travel_time_ptz assumed motion+focus; verify against original implementation'
COMMAND_CALLS_PER_CAPTURE = 1
COMMAND_CALLS_PER_RETURN = 1
PTZ_DECIMALS = 1              # SDK执行坐标精度；量化后重新检查覆盖，不擅自修复失败路线
PAN_RANGE = [0.0, 360.0]
PAN_MOTION_USES_SHORTEST_ARC = True  # 环形pan按最短转角计时；临时展开值不用于设备下发
TILT_RANGE = [-5.0, 90.0]
ZOOM_RANGE = [1.0, 23.0]
COVERAGE_PTZ_TOLERANCE = [1, 1, 1]  # 验收容差：[Pan度,Tilt度,Zoom]，不修改规划可行域
VOLUME_TOLERANCE_DEG = 1e-6    # 不用设备到位容差放宽成像可行域
CAPTURE_BEAM_WIDTH = 12
CAPTURE_BEAM_EXPAND = 8
OVERLAP_LAYER_STRIDE = 1
OVERLAP_NODE_SEEDS = 4
OVERLAP_EDGE_SEEDS = 6
GREEDY_LAYERS_PER_REGION = 5
GREEDY_POINTS_PER_LAYER = 'center_corners'
RETRY_FAILED = True
RESUME_SUCCESS = True
BOOTSTRAP_REPEATS = 10000
FRIEDMAN_PERMUTATIONS = 10000
SUMMARY_EVERY_SCENES = 5  # 每完成几个场景刷新总表；所有逐次JSON实时保存
ALPHA = 0.05
# 回放/仅统计：指定已有结果目录；None自动使用本项目最近一次规划运行目录
REPLAY_RUN_DIRECTORY = r"ptz_review_experiments/review_v1/formal/N10-100_S5_R5_20261105_160309"
REPLAY_RESUME_SESSION = '20261109_012925_578553'  # camera下的已有会话名；None表示新建会话
REPLAY_METHODS = [
    'Full',
    'No-grouping',
    'Geometry-cost',
    'OGSOA-GRO',
    'Original-Greedy',
    'CETSP-fixed',
    'CETSP-joint',
]

# REPLAY_N_VALUES = [10]
# REPLAY_SCENE_INDICES = [1]
# REPLAY_REPEATS = 1

REPLAY_N_VALUES = [80, 90, 100]
REPLAY_SCENE_INDICES = [1, 3]  # 每种重叠等级各取两个场景
REPLAY_PLANNER_REPEAT = 0
REPLAY_REPEATS = 2
REPLAY_ORDER_SEED = 20261108
REPLAY_INCLUDE_INVALID = False
REPLAY_RESET_TOLERANCE = [1.0, 1.0, 0.2]
REPLAY_FOCUS_ARGS = (8, 5, 2.5) # 与用户原static_cap调用一致
REPLAY_CAPTURE_COOLDOWN_S = 0.3  # 每次对焦后、截图前等待；只计入路线墙钟时间
REPLAY_RETRY_ROUNDS = 1  # 新会话首轮后的补测轮数；续测模式下为本次运行的轮数
CAMERA_START_TILT_MIN = -5.0
# =========================================================

EMBEDDED_GEOMETRY_SOURCE = r'''
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IEEE-oriented synthetic experiment script for:
  4.2.1 Single-target layered modeling validity
  4.2.2 Overlap-feasible candidate generation
  4.2.3 Minimal-snapshot organization performance

V5 updates
----------
1) Overlap is defined by shared feasible pixel-center regions across layers,
   not by raw bounding-box overlap.
2) Table 4.2.1 and Table 4.2.3 avoid saturated "1.0" style primary metrics.
3) Outputs are reduced to IEEE-friendly main-paper figures/tables.
4) All generated raw boxes are saved per scene as CSV + PNG.
"""

import argparse
import math
import os
import random
import time
from typing import Dict, List, Tuple, Optional, Set

import numpy as np

try:
    from utils import translate_z
except Exception as e:
    raise ImportError(
        "Failed to import translate_z.py. Please place this script in your project root "
        "and run it in the same PyCharm interpreter/environment.\n"
        f"Original error: {e}"
    )

CANVAS_W = 2560
CANVAS_H = 1440
CAMERA_Z_MIN = 1.0
CAMERA_Z_MAX = 23.0
CAMERA_Z_STEP = 0.1
MIN_IMAGING_RATIO = 0.01
DEFAULT_OVERLAP_LEVELS = ["low", "medium", "high"]

ZOOM_WINDOW_LUT = {}
ZOOM_WINDOW_LUT_KEY = None
DEFAULT_BEAM_WIDTH = 12
DEFAULT_BEAM_EXPAND = 8
BEAM_WIDTH = DEFAULT_BEAM_WIDTH
BEAM_EXPAND = DEFAULT_BEAM_EXPAND
DEFAULT_OVERLAP_LAYER_STRIDE = 1
DEFAULT_OVERLAP_COMPONENT_SEEDS = 4
DEFAULT_OVERLAP_EDGE_SEEDS = 6
OVERLAP_LAYER_STRIDE = DEFAULT_OVERLAP_LAYER_STRIDE
OVERLAP_COMPONENT_SEEDS = DEFAULT_OVERLAP_COMPONENT_SEEDS
OVERLAP_EDGE_SEEDS = DEFAULT_OVERLAP_EDGE_SEEDS


def popcount(x: int) -> int:
    try:
        return int(x).bit_count()
    except AttributeError:
        return bin(int(x)).count("1")


def clip_z(z: float) -> float:
    return max(CAMERA_Z_MIN, min(CAMERA_Z_MAX, float(z)))


def box_geometry(box: List[float]) -> Tuple[float, float, float, float, float, float, float, float]:
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return x1, y1, x2, y2, w, h, cx, cy


def boxes_overlap(box_a: List[float], box_b: List[float], gap: float = 0.0) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (
        ax2 + gap <= bx1 or bx2 + gap <= ax1 or
        ay2 + gap <= by1 or by2 + gap <= ay1
    )


def raw_box_overlap_pair_ratio(dets: List[dict]) -> float:
    n = len(dets)
    if n < 2:
        return 0.0
    total_pairs = n * (n - 1) / 2
    overlap_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if boxes_overlap(dets[i]["xyxy"], dets[j]["xyxy"], gap=0.0):
                overlap_pairs += 1
    return overlap_pairs / total_pairs


def inverse_translate_Z_numeric(z: float, viewing_angle_dict, canvas_w=CANVAS_W, canvas_h=CANVAS_H):
    aspect = canvas_h / canvas_w
    lo = max(8.0, canvas_w * 0.005)
    hi = float(canvas_w)

    def f(win_w):
        win_h = win_w * aspect
        zz = translate_z.translate_Z(
            float(win_w), float(win_h), viewing_angle_dict,
            canvas_w=canvas_w, canvas_h=canvas_h
        )
        if zz is None:
            return None
        return float(zz)

    z_lo = f(lo)
    z_hi = f(hi)
    if z_lo is None or z_hi is None:
        raise RuntimeError("inverse_translate_Z endpoint evaluation failed")

    if not (z_hi <= z <= z_lo or z_lo <= z <= z_hi):
        if abs(z - z_hi) <= abs(z - z_lo):
            return float(hi), float(hi * aspect)
        return float(lo), float(lo * aspect)

    left, right = lo, hi
    for _ in range(60):
        mid = (left + right) / 2.0
        z_mid = f(mid)
        if z_mid is None:
            right = mid
            continue
        if z_mid > z:
            left = mid
        else:
            right = mid

    win_w = (left + right) / 2.0
    win_h = win_w * aspect
    return float(win_w), float(win_h)

def sdk_ztoonvif(y):
    x = (y - 1) / 23
    return x

def inverse_translate_Z(z, viewing_angle_dict):
    viewing_angle_x = viewing_angle_dict['x']
    viewing_angle_y = viewing_angle_dict['y']
    # 模型参数
    kH1 = 1.87837538
    kH2 = 0.89869125
    kH3 = 0.27214642
    kV1 = 1.11636674
    kV2 = 0.83942483
    kV3 = 0.25487924
    z = sdk_ztoonvif(z)
    # 计算水平和垂直视场角
    FOVH_need = kH1 * np.exp(kH2 / (z + kH3))
    FOVV_need = kV1 * np.exp(kV2 / (z + kV3))

    # 原视场角转换为弧度
    original_h_half = np.deg2rad(viewing_angle_x) / 2
    original_v_half = np.deg2rad(viewing_angle_y) / 2

    # 计算新视场角的半角正切值
    tan_new_h_half = np.tan(np.deg2rad(FOVH_need) / 2)
    tan_new_v_half = np.tan(np.deg2rad(FOVV_need) / 2)

    # 计算宽高比例
    length_ratio = tan_new_h_half / np.tan(original_h_half)
    height_ratio = tan_new_v_half / np.tan(original_v_half)

    # 计算像素尺寸并四舍五入
    length = int(np.round(2560 * length_ratio))
    height = int(np.round(1440 * height_ratio))

    return length, height

def _z_cache_key(z: float) -> float:
    return round(float(z), 6)


def init_zoom_window_lut(view_dict: Dict[str, float]):
    global ZOOM_WINDOW_LUT, ZOOM_WINDOW_LUT_KEY
    key = (
        round(float(view_dict["x"]), 6),
        round(float(view_dict["y"]), 6),
        round(float(CAMERA_Z_STEP), 6),
    )
    if ZOOM_WINDOW_LUT_KEY == key and ZOOM_WINDOW_LUT:
        return
    z_values = np.round(np.arange(CAMERA_Z_MIN, CAMERA_Z_MAX + 1e-9, CAMERA_Z_STEP), 6)
    ZOOM_WINDOW_LUT = {
        _z_cache_key(float(z)): inverse_translate_Z(float(z), view_dict)
        for z in z_values
    }
    ZOOM_WINDOW_LUT_KEY = key


def get_zoom_window(z: float, view_dict: Dict[str, float]):
    init_zoom_window_lut(view_dict)
    key = _z_cache_key(z)
    if key not in ZOOM_WINDOW_LUT:
        ZOOM_WINDOW_LUT[key] = inverse_translate_Z(float(z), view_dict)
    return ZOOM_WINDOW_LUT[key]


def get_zoom_windows_for_values(z_values, view_dict: Dict[str, float]):
    init_zoom_window_lut(view_dict)
    out = {}
    for z in z_values:
        zf = float(z)
        out[zf] = get_zoom_window(zf, view_dict)
    return out


def target_zoom_range_from_box(box: List[float], view_dict: Dict[str, float], snapshot_zoom: float,
                               canvas_w=CANVAS_W, canvas_h=CANVAS_H,
                               min_ratio: Optional[float] = None) -> Tuple[Optional[float], Optional[float], float]:
    if min_ratio is None:
        min_ratio = MIN_IMAGING_RATIO
    x1, y1, x2, y2, box_w, box_h, _, _ = box_geometry(box)
    box_area = box_w * box_h
    fov_area = float(canvas_w * canvas_h)
    current_ratio = box_area / fov_area

    fov_aspect_ratio = canvas_h / canvas_w
    box_aspect_ratio = box_h / box_w

    if current_ratio >= min_ratio:
        zmin = float(snapshot_zoom)
    else:
        fov_max_area = box_area / float(min_ratio)
        fov_max_w = math.sqrt(fov_max_area / fov_aspect_ratio)
        fov_max_h = fov_max_w * fov_aspect_ratio
        zmin = translate_z.translate_Z(float(fov_max_w), float(fov_max_h), view_dict,
                                       canvas_w=canvas_w, canvas_h=canvas_h)
        zmin = clip_z(zmin)
        zmin = max(float(snapshot_zoom), float(zmin))

    if box_aspect_ratio > fov_aspect_ratio:
        fov_min_h = box_h
        fov_min_w = fov_min_h / fov_aspect_ratio
    elif box_aspect_ratio < fov_aspect_ratio:
        fov_min_w = box_w
        fov_min_h = fov_min_w * fov_aspect_ratio
    else:
        fov_min_w = box_w
        fov_min_h = box_h

    zmax = translate_z.translate_Z(float(fov_min_w), float(fov_min_h), view_dict,
                                   canvas_w=canvas_w, canvas_h=canvas_h)
    zmax = clip_z(zmax)

    if zmin > zmax:
        zmin, zmax = zmax, zmin

    return float(zmin), float(zmax), float(current_ratio)


def z_layers_including_exact_zmax(zmin: float, zmax: float, step=CAMERA_Z_STEP) -> List[float]:
    if zmax < zmin:
        return []
    layers = list(np.round(np.arange(zmin, zmax + 1e-9, step), 1))
    if not layers:
        layers = [round(zmin, 1)]
    if abs(layers[-1] - zmax) > 1e-6:
        layers.append(float(zmax))
    out, seen = [], set()
    for z in layers:
        key = round(float(z), 4)
        if key not in seen:
            seen.add(key)
            out.append(float(z))
    return out


def feasible_pixel_region_fast(box: List[float], z: float,
                               zoom_windows: Dict[float, Tuple[float, float]],
                               view_dict: Optional[Dict[str, float]] = None):
    zf = float(z)
    if zf in zoom_windows:
        wz, hz = zoom_windows[zf]
    else:
        if view_dict is None:
            raise KeyError(zf)
        wz, hz = get_zoom_window(zf, view_dict)
        zoom_windows[zf] = (wz, hz)

    _, _, _, _, w, h, cx, cy = box_geometry(box)
    half_range_x = (wz - w) / 2.0
    half_range_y = (hz - h) / 2.0
    if half_range_x < 0 or half_range_y < 0:
        return None
    return (float(cx - half_range_x), float(cx + half_range_x), float(cy - half_range_y), float(cy + half_range_y))


def region_intersection(regions: List[Tuple[float, float, float, float]]):
    if not regions:
        return None
    lx = max(r[0] for r in regions)
    ux = min(r[1] for r in regions)
    ly = max(r[2] for r in regions)
    uy = min(r[3] for r in regions)
    if lx > ux or ly > uy:
        return None
    return (float(lx), float(ux), float(ly), float(uy))


def region_area(region) -> float:
    if region is None:
        return 0.0
    lx, ux, ly, uy = region
    return max(0.0, ux - lx) * max(0.0, uy - ly)


def intersect_two_regions(a: Tuple[float, float, float, float],
                          b: Tuple[float, float, float, float]):
    lx = a[0] if a[0] >= b[0] else b[0]
    ux = a[1] if a[1] <= b[1] else b[1]
    if lx > ux:
        return None
    ly = a[2] if a[2] >= b[2] else b[2]
    uy = a[3] if a[3] <= b[3] else b[3]
    if ly > uy:
        return None
    return (float(lx), float(ux), float(ly), float(uy))


def connected_components_from_neighbors(node_ids: List[int], neighbors: List[set]) -> List[List[int]]:
    remaining = set(node_ids)
    components = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        comp = [start]
        while stack:
            u = stack.pop()
            for v in neighbors[u]:
                if v in remaining:
                    remaining.remove(v)
                    stack.append(v)
                    comp.append(v)
        components.append(comp)
    return components


def greedy_group_from_seed_nodes(seed_nodes: Tuple[int, ...],
                                 ordered_nodes: List[int],
                                 regions: List[Tuple[float, float, float, float]]):
    cur = regions[seed_nodes[0]]
    members = [seed_nodes[0]]
    if len(seed_nodes) >= 2:
        for v in seed_nodes[1:]:
            cur = intersect_two_regions(cur, regions[v])
            if cur is None:
                return None
            members.append(v)
    member_set = set(members)
    for v in ordered_nodes:
        if v in member_set:
            continue
        nxt = intersect_two_regions(cur, regions[v])
        if nxt is not None:
            cur = nxt
            members.append(v)
            member_set.add(v)
    if len(members) < 2:
        return None
    return tuple(sorted(members))


def build_layer_candidate_keys_fast(layer_names: List[str], layer_regions: Dict[str, tuple]):
    n = len(layer_names)
    if n < 2:
        return {}, set()

    regions = [layer_regions[name] for name in layer_names]
    area_cache = [region_area(r) for r in regions]
    neighbors = [set() for _ in range(n)]
    pair_hits = {}

    for i in range(n):
        ri = regions[i]
        for j in range(i + 1, n):
            inter = intersect_two_regions(ri, regions[j])
            if inter is None or region_area(inter) <= 1e-9:
                continue
            neighbors[i].add(j)
            neighbors[j].add(i)
            pair_hits[(layer_names[i], layer_names[j])] = inter

    active_nodes = [i for i in range(n) if neighbors[i]]
    if not active_nodes:
        return pair_hits, set()

    components = connected_components_from_neighbors(active_nodes, neighbors)
    group_keys = set()

    for comp in components:
        if len(comp) < 3:
            continue
        comp_set = set(comp)
        degree = {i: len(neighbors[i] & comp_set) for i in comp}
        ordered_nodes = sorted(comp, key=lambda i: (-degree[i], -area_cache[i], layer_names[i]))

        seed_count = min(max(1, OVERLAP_COMPONENT_SEEDS), len(ordered_nodes))
        for seed in ordered_nodes[:seed_count]:
            key_idx = greedy_group_from_seed_nodes((seed,), ordered_nodes, regions)
            if key_idx is not None and len(key_idx) >= 3:
                group_keys.add(tuple(layer_names[i] for i in key_idx))

        edge_candidates = []
        for i in comp:
            for j in neighbors[i] & comp_set:
                if j <= i:
                    continue
                edge_candidates.append((-(degree[i] + degree[j]), -min(area_cache[i], area_cache[j]), i, j))
        edge_candidates.sort()
        edge_limit = min(max(0, OVERLAP_EDGE_SEEDS), len(edge_candidates))
        for _, _, i, j in edge_candidates[:edge_limit]:
            key_idx = greedy_group_from_seed_nodes((i, j), ordered_nodes, regions)
            if key_idx is not None and len(key_idx) >= 3:
                group_keys.add(tuple(layer_names[k] for k in key_idx))

    return pair_hits, group_keys


def common_pixel_layers_for_models(model_list: List[dict]) -> Dict[float, Tuple[float, float, float, float]]:
    if not model_list:
        return {}
    z_sets = [set(m["pixel_layers"].keys()) for m in model_list]
    common_z = sorted(set.intersection(*z_sets)) if z_sets else []
    pixel_layers = {}
    for z in common_z:
        regs = [m["pixel_layers"][z] for m in model_list]
        inter = region_intersection(regs)
        if inter is not None:
            pixel_layers[float(z)] = inter
    return pixel_layers


def bron_kerbosch_pivot(R: Set[str], P: Set[str], X: Set[str], neighbors: Dict[str, Set[str]], out_cliques: List[Tuple[str, ...]]):
    if not P and not X:
        out_cliques.append(tuple(sorted(R)))
        return
    union_px = P | X
    pivot = None
    if union_px:
        pivot = max(union_px, key=lambda u: len(P & neighbors.get(u, set())))
    pivot_neighbors = neighbors.get(pivot, set()) if pivot is not None else set()
    for v in list(P - pivot_neighbors):
        bron_kerbosch_pivot(R | {v}, P & neighbors.get(v, set()), X & neighbors.get(v, set()), neighbors, out_cliques)
        P.remove(v)
        X.add(v)


def maximal_cliques_from_layer(layer_names: List[str], layer_regions: Dict[str, tuple]) -> List[Tuple[str, ...]]:
    neighbors = {name: set() for name in layer_names}
    for i in range(len(layer_names)):
        for j in range(i + 1, len(layer_names)):
            a = layer_names[i]
            b = layer_names[j]
            inter = region_intersection([layer_regions[a], layer_regions[b]])
            if inter is not None and region_area(inter) > 1e-9:
                neighbors[a].add(b)
                neighbors[b].add(a)
    out = []
    bron_kerbosch_pivot(set(), set(layer_names), set(), neighbors, out)
    return [tuple(sorted(c)) for c in out if len(c) >= 2]


def make_overlap_record_from_members(member_names: Tuple[str, ...], pixel_layers: Dict[float, tuple]) -> dict:
    member_key = tuple(sorted(member_names))
    z_list = sorted(pixel_layers.keys())
    mean_area = float(sum(region_area(pixel_layers[z]) for z in z_list) / len(z_list)) if z_list else 0.0
    best_z = min(z_list) if z_list else None
    return {"name": "&".join(member_key), "members": list(member_key), "pixel_layers": {float(z): pixel_layers[z] for z in z_list},
            "layer_count": len(z_list), "mean_area": mean_area, "best_z": best_z}


def dedup_candidates_keep_all_layers(candidates: List[dict]) -> List[dict]:
    merged = {}
    for cand in candidates:
        key = tuple(sorted(cand["members"]))
        pixel_layers = cand.get("pixel_layers", {})
        if not pixel_layers:
            continue
        if key not in merged:
            merged[key] = {"name": "&".join(key), "members": list(key),
                           "pixel_layers": {float(z): region for z, region in pixel_layers.items()}}
        else:
            for z, region in pixel_layers.items():
                z = float(z)
                if z not in merged[key]["pixel_layers"]:
                    merged[key]["pixel_layers"][z] = region
                else:
                    old_region = merged[key]["pixel_layers"][z]
                    if region_area(region) > region_area(old_region):
                        merged[key]["pixel_layers"][z] = region
    out = []
    for key, item in merged.items():
        z_list = sorted(item["pixel_layers"].keys())
        if not z_list:
            continue
        mean_area = float(sum(region_area(item["pixel_layers"][z]) for z in z_list) / len(z_list))
        item.update({"layer_count": len(z_list), "mean_area": mean_area, "best_z": float(min(z_list))})
        out.append(item)
    return out


def prune_subset_candidates(overlap_models: List[dict]) -> List[dict]:
    kept = []
    models = sorted(overlap_models, key=lambda m: (-len(m["members"]), float(m.get("best_z", CAMERA_Z_MAX)), m["name"]))
    member_sets = [set(m["members"]) for m in models]
    for i, m in enumerate(models):
        s = member_sets[i]
        dominated = False
        for j, n in enumerate(models):
            if i == j:
                continue
            t = member_sets[j]
            if len(t) <= len(s):
                continue
            if s < t:
                dominated = True
                break
        if not dominated:
            kept.append(m)
    return kept


def generate_adaptive_overlap_models(target_models: List[dict]) -> List[dict]:
    if not target_models:
        return []

    z_to_regions = {}
    for m in target_models:
        for z, region in m["pixel_layers"].items():
            z_to_regions.setdefault(float(z), {})[m["name"]] = region

    all_z = sorted(z_to_regions.keys())
    if OVERLAP_LAYER_STRIDE <= 1:
        sample_z = all_z
        pair_layers_are_exact = True
    else:
        sample_z = all_z[::OVERLAP_LAYER_STRIDE]
        if all_z and sample_z[-1] != all_z[-1]:
            sample_z.append(all_z[-1])
        pair_layers_are_exact = False

    pair_pixel_layers = {}
    group_member_keys = set()

    for z in sample_z:
        layer_regions = z_to_regions[z]
        layer_names = sorted(layer_regions.keys())
        if len(layer_names) < 2:
            continue
        pair_hits, group_keys = build_layer_candidate_keys_fast(layer_names, layer_regions)
        for key, inter in pair_hits.items():
            pair_pixel_layers.setdefault(tuple(sorted(key)), {})[float(z)] = inter
        for key in group_keys:
            if len(key) >= 3:
                group_member_keys.add(tuple(sorted(key)))

    name_to_model = {m["name"]: m for m in target_models}

    group_candidates = []
    for key in sorted(group_member_keys):
        model_list = [name_to_model[n] for n in key]
        pixel_layers = common_pixel_layers_for_models(model_list)
        if pixel_layers:
            group_candidates.append(make_overlap_record_from_members(key, pixel_layers))

    if group_candidates:
        group_candidates = prune_subset_candidates(group_candidates)

    covered_pairs = set()
    for g in group_candidates:
        members = sorted(g["members"])
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                covered_pairs.add((members[i], members[j]))

    pair_candidates = []
    if pair_layers_are_exact:
        for key, pixel_layers in pair_pixel_layers.items():
            if key in covered_pairs:
                continue
            if pixel_layers:
                pair_candidates.append(make_overlap_record_from_members(key, pixel_layers))
    else:
        for key in sorted(pair_pixel_layers.keys()):
            if key in covered_pairs:
                continue
            model_list = [name_to_model[n] for n in key]
            pixel_layers = common_pixel_layers_for_models(model_list)
            if pixel_layers:
                pair_candidates.append(make_overlap_record_from_members(key, pixel_layers))

    candidates = group_candidates + pair_candidates
    candidates.sort(key=lambda m: (-len(m["members"]), float(m.get("best_z", CAMERA_Z_MAX)), m["name"]))
    return candidates


def build_cover_candidates(models: dict) -> List[dict]:
    target_models = models.get("targets", [])
    overlap_models = models.get("overlaps", [])
    candidates = []

    for ov in overlap_models:
        if ov.get("pixel_layers"):
            candidates.append(ov)

    for t in target_models:
        if t.get("pixel_layers"):
            candidates.append({
                "name": t["name"],
                "members": [t["name"]],
                "pixel_layers": {float(z): region for z, region in t["pixel_layers"].items()},
                "is_single": True,
                "best_z": min(t["pixel_layers"].keys()) if t.get("pixel_layers") else CAMERA_Z_MAX,
            })

    # 同一组成员在多个 z 层都可行时，必须合并并保留全部 pixel_layers，
    # 不能再按 best_z 只留下最小 z 的那个候选。
    candidates = dedup_candidates_keep_all_layers(candidates)
    candidates.sort(key=lambda m: (-len(m["members"]), float(m.get("best_z", CAMERA_Z_MAX)), m["name"]))
    return candidates


def build_bitmask_cover_problem(models: dict):
    target_models = models.get("targets", [])
    all_targets = sorted(t["name"] for t in target_models)
    target_to_bit = {name: (1 << i) for i, name in enumerate(all_targets)}
    candidates = build_cover_candidates(models)
    cand_masks = []
    for c in candidates:
        mask = 0
        for name in c["members"]:
            mask |= target_to_bit[name]
        cand_masks.append(mask)
    full_mask = 0
    for b in target_to_bit.values():
        full_mask |= b
    return all_targets, target_to_bit, candidates, cand_masks, full_mask


def choose_branch_target_mask(uncovered_mask: int, cand_masks: List[int], target_count: int):
    best_bit = None
    best_coverers = None
    best_count = None
    for bit_idx in range(target_count):
        bit = 1 << bit_idx
        if not (uncovered_mask & bit):
            continue
        coverers = [i for i, m in enumerate(cand_masks) if m & bit]
        cnt = len(coverers)
        if best_count is None or cnt < best_count:
            best_count = cnt
            best_bit = bit
            best_coverers = coverers
            if cnt <= 1:
                break
    return best_bit, best_coverers or []


def greedy_cover_upper_bound_mask(uncovered_mask: int, candidates: List[dict], cand_masks: List[int]):
    chosen = []
    while uncovered_mask:
        best_idx = None
        best_gain = -1
        best_z = CAMERA_Z_MAX
        best_size = -1
        for i, c in enumerate(candidates):
            gain = popcount(uncovered_mask & cand_masks[i])
            if gain > best_gain:
                best_idx = i
                best_gain = gain
                best_z = float(c.get("best_z", CAMERA_Z_MAX))
                best_size = len(c["members"])
            elif gain == best_gain and gain > 0:
                z = float(c.get("best_z", CAMERA_Z_MAX))
                size = len(c["members"])
                if size > best_size or (size == best_size and z < best_z):
                    best_idx = i
                    best_z = z
                    best_size = size
        if best_idx is None or best_gain <= 0:
            return None
        chosen.append(best_idx)
        uncovered_mask &= ~cand_masks[best_idx]
    return chosen


def lower_bound_cover_mask(uncovered_mask: int, cand_masks: List[int]) -> int:
    if uncovered_mask == 0:
        return 0
    max_cover = 0
    for mask in cand_masks:
        cover = popcount(uncovered_mask & mask)
        if cover > max_cover:
            max_cover = cover
    if max_cover <= 0:
        return 10 ** 9
    return int(math.ceil(popcount(uncovered_mask) / float(max_cover)))


def select_forced_groups_mask(uncovered_mask: int, cand_masks: List[int], target_count: int):
    forced_idxs = []
    forced_set = set()
    while True:
        newly_forced = set()
        for bit_idx in range(target_count):
            bit = 1 << bit_idx
            if not (uncovered_mask & bit):
                continue
            coverers = [i for i, m in enumerate(cand_masks) if m & bit]
            if len(coverers) == 1:
                newly_forced.add(coverers[0])
        newly_forced -= forced_set
        if not newly_forced:
            break
        for idx in sorted(newly_forced):
            forced_idxs.append(idx)
            forced_set.add(idx)
            uncovered_mask &= ~cand_masks[idx]
    return forced_idxs, uncovered_mask


def remove_redundant_groups_mask(solution_idxs: List[int], cand_masks: List[int], full_mask: int) -> List[int]:
    solution_idxs = list(solution_idxs)
    changed = True
    while changed:
        changed = False
        for pos in range(len(solution_idxs)):
            covered = 0
            for j, idx in enumerate(solution_idxs):
                if j == pos:
                    continue
                covered |= cand_masks[idx]
            if covered == full_mask:
                del solution_idxs[pos]
                changed = True
                break
    return solution_idxs


def branch_and_bound_min_cover_mask(uncovered_mask: int, candidates: List[dict], cand_masks: List[int], target_count: int):
    greedy_sol = greedy_cover_upper_bound_mask(uncovered_mask, candidates, cand_masks)
    best_solution = list(greedy_sol) if greedy_sol is not None else None
    best_len = len(best_solution) if best_solution is not None else 10 ** 9
    visited = {}

    def dfs(cur_mask: int, partial: List[int]):
        nonlocal best_solution, best_len
        if cur_mask == 0:
            if len(partial) < best_len:
                best_solution = list(partial)
                best_len = len(partial)
            return
        if len(partial) >= best_len:
            return
        prev = visited.get(cur_mask)
        if prev is not None and prev <= len(partial):
            return
        visited[cur_mask] = len(partial)
        lb = lower_bound_cover_mask(cur_mask, cand_masks)
        if len(partial) + lb >= best_len:
            return

        target_bit, coverers = choose_branch_target_mask(cur_mask, cand_masks, target_count)
        if target_bit is None or not coverers:
            return

        coverers.sort(key=lambda i: (-popcount(cur_mask & cand_masks[i]), -len(candidates[i]["members"]), float(candidates[i].get("best_z", CAMERA_Z_MAX)), candidates[i]["name"]))
        for idx in coverers:
            new_mask = cur_mask & ~cand_masks[idx]
            dfs(new_mask, partial + [idx])

    dfs(uncovered_mask, [])
    return best_solution


def iter_set_bits(mask: int):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def split_cover_problem_by_components(uncovered_mask: int, cand_masks: List[int], target_count: int):
    """
    Decompose the remaining exact set-cover problem into independent connected components.

    Two targets belong to the same component if there exists at least one candidate
    that covers both of them (directly or transitively through other candidates).
    """
    # Precompute which candidates can cover each remaining target bit
    target_coverers = {}
    for bit_idx in range(target_count):
        bit = 1 << bit_idx
        if not (uncovered_mask & bit):
            continue
        coverers = [i for i, m in enumerate(cand_masks) if (m & uncovered_mask) & bit]
        target_coverers[bit] = coverers

    visited = set()
    components = []

    for start_bit in list(target_coverers.keys()):
        if start_bit in visited:
            continue

        queue = [start_bit]
        comp_mask = 0
        comp_candidate_idxs = set()

        while queue:
            bit = queue.pop()
            if bit in visited:
                continue
            visited.add(bit)
            comp_mask |= bit

            for cand_idx in target_coverers.get(bit, []):
                comp_candidate_idxs.add(cand_idx)
                linked_mask = cand_masks[cand_idx] & uncovered_mask
                for nb in iter_set_bits(linked_mask):
                    if nb not in visited:
                        queue.append(nb)

        components.append((comp_mask, sorted(comp_candidate_idxs)))

    return components


def dedup_component_candidates(local_candidates: List[dict], local_masks: List[int]):
    """
    Deduplicate candidates with identical coverage masks inside a component.

    关键修正：
    不能因为 coverage mask 相同，就只保留 best_z 更小的那个候选；
    否则同一组目标在多个 z 层都可共享抓拍时，其余可行 z 层会被丢掉。

    这里改为：
    1) 对相同 mask 的候选合并全部 pixel_layers；
    2) 对同一 z 若出现多份区域，保留面积更大的交集区域；
    3) 最后仅将 best_z 作为排序/优先级辅助字段，而不是层保留准则。
    """
    merged = {}

    for i, (c, m) in enumerate(zip(local_candidates, local_masks)):
        if m == 0:
            continue

        if m not in merged:
            merged[m] = {
                "src_idx": i,
                "candidate": {
                    "name": c["name"],
                    "members": list(c["members"]),
                    "pixel_layers": {float(z): region for z, region in c.get("pixel_layers", {}).items()},
                    "best_z": float(c.get("best_z", CAMERA_Z_MAX)),
                }
            }
            if "is_single" in c:
                merged[m]["candidate"]["is_single"] = c["is_single"]
            continue

        dst = merged[m]["candidate"]
        src_layers = c.get("pixel_layers", {})
        for z, region in src_layers.items():
            z = float(z)
            if z not in dst["pixel_layers"]:
                dst["pixel_layers"][z] = region
            else:
                if region_area(region) > region_area(dst["pixel_layers"][z]):
                    dst["pixel_layers"][z] = region

        z_list = sorted(dst["pixel_layers"].keys())
        if z_list:
            dst["best_z"] = float(min(z_list))
            dst["layer_count"] = len(z_list)
            dst["mean_area"] = float(sum(region_area(dst["pixel_layers"][z]) for z in z_list) / len(z_list))

    items = []
    for m, pack in merged.items():
        cand = pack["candidate"]
        z_list = sorted(cand["pixel_layers"].keys())
        if z_list:
            cand["best_z"] = float(min(z_list))
            cand["layer_count"] = len(z_list)
            cand["mean_area"] = float(sum(region_area(cand["pixel_layers"][z]) for z in z_list) / len(z_list))
        items.append((m, pack["src_idx"], cand))

    items.sort(key=lambda x: (-len(x[2]["members"]), float(x[2].get("best_z", CAMERA_Z_MAX)), x[2]["name"]))
    new_candidates = [item[2] for item in items]
    new_masks = [item[0] for item in items]
    keep_idxs = [item[1] for item in items]
    return new_candidates, new_masks, keep_idxs


def beam_search_cover_mask(uncovered_mask: int,
                           candidates: List[dict],
                           cand_masks: List[int],
                           target_count: int,
                           beam_width: int = None,
                           beam_expand: int = None):
    """
    Approximate set-cover solver based on beam search.
    Keeps multiple promising partial solutions instead of a single greedy path.
    """
    if uncovered_mask == 0:
        return []

    beam_width = BEAM_WIDTH if beam_width is None else int(beam_width)
    beam_expand = BEAM_EXPAND if beam_expand is None else int(beam_expand)

    greedy_sol = greedy_cover_upper_bound_mask(uncovered_mask, candidates, cand_masks)
    best_solution = list(greedy_sol) if greedy_sol is not None else None
    best_len = len(best_solution) if best_solution is not None else 10 ** 9

    # frontier: list of (selected_tuple, remaining_mask)
    frontier = [(tuple(), uncovered_mask)]
    seen = {}

    while frontier:
        expanded = []

        for selected, cur_mask in frontier:
            if cur_mask == 0:
                if len(selected) < best_len:
                    best_solution = list(selected)
                    best_len = len(selected)
                continue

            if len(selected) >= best_len:
                continue

            lb = lower_bound_cover_mask(cur_mask, cand_masks)
            if len(selected) + lb >= best_len:
                continue

            prev = seen.get(cur_mask)
            if prev is not None and prev <= len(selected):
                continue
            seen[cur_mask] = len(selected)

            candidate_order = []
            for i, c in enumerate(candidates):
                gain = popcount(cur_mask & cand_masks[i])
                if gain <= 0:
                    continue
                candidate_order.append((
                    -gain,
                    -len(c["members"]),
                    float(c.get("best_z", CAMERA_Z_MAX)),
                    c["name"],
                    i,
                ))

            if not candidate_order:
                continue

            candidate_order.sort()
            top_choices = [item[-1] for item in candidate_order[:beam_expand]]

            for idx in top_choices:
                new_mask = cur_mask & ~cand_masks[idx]
                new_selected = selected + (idx,)

                if new_mask == 0:
                    if len(new_selected) < best_len:
                        best_solution = list(new_selected)
                        best_len = len(new_selected)
                    continue

                if len(new_selected) >= best_len:
                    continue

                est = len(new_selected) + lower_bound_cover_mask(new_mask, cand_masks)
                if est >= best_len:
                    continue

                remaining = popcount(new_mask)
                expanded.append((est, len(new_selected), remaining, new_selected, new_mask))

        if not expanded:
            break

        # Keep only the best state per remaining-mask before beam truncation
        best_per_mask = {}
        for est, slen, rem, sel, mask in expanded:
            rank = (est, slen, rem)
            old = best_per_mask.get(mask)
            if old is None or rank < old[:3]:
                best_per_mask[mask] = (est, slen, rem, sel, mask)

        next_states = sorted(best_per_mask.values(), key=lambda x: (x[0], x[1], x[2]))
        frontier = [(sel, mask) for _, _, _, sel, mask in next_states[:beam_width]]

    if best_solution is None:
        return greedy_cover_upper_bound_mask(uncovered_mask, candidates, cand_masks) or []
    return best_solution


def solve_cover_by_components(uncovered_mask: int, candidates: List[dict], cand_masks: List[int], target_count: int):
    """
    Solve the cover problem component by component using beam search.
    """
    if uncovered_mask == 0:
        return []

    components = split_cover_problem_by_components(uncovered_mask, cand_masks, target_count)
    all_solution_idxs = []

    for comp_mask, comp_global_idxs in components:
        local_candidates = [candidates[i] for i in comp_global_idxs]
        local_masks = [(cand_masks[i] & comp_mask) for i in comp_global_idxs]

        local_candidates, local_masks, local_to_comp = dedup_component_candidates(local_candidates, local_masks)

        local_solution = beam_search_cover_mask(
            comp_mask, local_candidates, local_masks, target_count,
            beam_width=BEAM_WIDTH, beam_expand=BEAM_EXPAND
        )
        if local_solution is None:
            local_solution = greedy_cover_upper_bound_mask(comp_mask, local_candidates, local_masks) or []

        # map local indices back to global candidate indices
        all_solution_idxs.extend(comp_global_idxs[local_to_comp[i]] for i in local_solution)

    return all_solution_idxs


def select_min_cover_groups(models: dict) -> dict:
    target_models = models.get("targets", [])
    all_targets, target_to_bit, candidates, cand_masks, full_mask = build_bitmask_cover_problem(models)
    target_count = len(all_targets)

    forced_idxs, uncovered_mask = select_forced_groups_mask(full_mask, cand_masks, target_count)

    if uncovered_mask:
        core_idxs = solve_cover_by_components(uncovered_mask, candidates, cand_masks, target_count)
    else:
        core_idxs = []

    solution_idxs = forced_idxs + core_idxs
    solution_idxs = remove_redundant_groups_mask(solution_idxs, cand_masks, full_mask)
    solution = [candidates[i] for i in solution_idxs]

    selected_overlaps, selected_targets = [], []
    target_by_name = {t["name"]: t for t in target_models}
    for c in solution:
        if len(c["members"]) == 1:
            name = c["members"][0]
            if name in target_by_name:
                selected_targets.append(target_by_name[name])
        else:
            selected_overlaps.append(c)

    return {
        "selected_targets": selected_targets,
        "selected_overlaps": selected_overlaps,
        "solution_size": len(solution),
        "solution": solution,
    }


def build_models(dets: List[dict], view_dict: Dict[str, float], snapshot_zoom: float) -> dict:
    target_models = []
    global_z_min = CAMERA_Z_MAX
    global_z_max = CAMERA_Z_MIN
    target_specs = []
    for idx, det in enumerate(dets):
        box = det["xyxy"]
        zmin, zmax, current_ratio = target_zoom_range_from_box(box, view_dict, snapshot_zoom,
                                                               canvas_w=CANVAS_W, canvas_h=CANVAS_H,
                                                               min_ratio=MIN_IMAGING_RATIO)
        if zmin is None or zmax is None:
            continue
        layers = z_layers_including_exact_zmax(zmin, zmax, CAMERA_Z_STEP)
        if not layers:
            continue
        target_specs.append({"idx": idx, "det": det, "box": box, "zmin": zmin, "zmax": zmax,
                             "current_ratio": current_ratio, "layers": layers})
    z_values = sorted({z for spec in target_specs for z in spec["layers"]})
    zoom_windows = get_zoom_windows_for_values(z_values, view_dict)
    for spec in target_specs:
        det = spec["det"]
        box = spec["box"]
        pixel_layers = {}
        for z in spec["layers"]:
            region = feasible_pixel_region_fast(box, z, zoom_windows, view_dict=view_dict)
            if region is not None:
                pixel_layers[float(z)] = region
        if not pixel_layers:
            continue
        z_keys = sorted(pixel_layers.keys())
        global_z_min = min(global_z_min, z_keys[0])
        global_z_max = max(global_z_max, z_keys[-1])
        target_models.append({"name": f"T{spec['idx']}", "box": box, "box_center": det["box_center"],
                              "current_ratio": spec["current_ratio"], "zmin": spec["zmin"], "zmax": spec["zmax"],
                              "pixel_layers": pixel_layers})
    overlap_models = generate_adaptive_overlap_models(target_models)
    if global_z_min > global_z_max:
        global_z_min, global_z_max = CAMERA_Z_MIN, CAMERA_Z_MAX
    return {"targets": target_models, "overlaps": overlap_models,
            "global_z_min": global_z_min, "global_z_max": global_z_max}



def sample_box_size(rng: random.Random) -> Tuple[float, float]:
    # Roll back to the v3-style box-size distribution.
    w = rng.uniform(25, 180)
    aspect = rng.uniform(0.55, 1.9)
    h = w * aspect
    if h > 220:
        scale = 220 / h
        h *= scale
        w *= scale
    return w, h


def make_box(cx: float, cy: float, w: float, h: float) -> Optional[List[float]]:
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    if x1 < 0 or y1 < 0 or x2 > CANVAS_W or y2 > CANVAS_H:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def predefined_anchor_bank():
    xs = [0.15 * CANVAS_W, 0.35 * CANVAS_W, 0.65 * CANVAS_W, 0.85 * CANVAS_W]
    ys = [0.18 * CANVAS_H, 0.40 * CANVAS_H, 0.62 * CANVAS_H, 0.82 * CANVAS_H]
    return [(x, y) for y in ys for x in xs]


def choose_distributed_anchors(rng: random.Random, count: int):
    bank = predefined_anchor_bank()
    rng.shuffle(bank)
    if count <= len(bank):
        return bank[:count]
    out = []
    for i in range(count):
        x, y = bank[i % len(bank)]
        x += rng.uniform(-40, 40)
        y += rng.uniform(-30, 30)
        out.append((x, y))
    return out


def generate_virtual_detections_base_v3(n: int, overlap_level: str, seed: int):
    """
    Roll back to the v3 spatial-generation logic:
    raw overlap is mainly controlled by target-center dispersion and clustering density.
    """
    rng = random.Random(seed)
    dets = []
    centers_used = []

    if overlap_level == "low":
        cluster_count = min(max(6, n // 7 + 3), 12)
        sigma_x, sigma_y = 38, 30
        base_min_dist = 120.0
    elif overlap_level == "medium":
        cluster_count = min(max(4, n // 10 + 2), 8)
        sigma_x, sigma_y = 65, 50
        base_min_dist = 70.0
    else:
        cluster_count = min(max(3, n // 18 + 2), 6)
        sigma_x, sigma_y = 52, 42
        base_min_dist = 28.0

    anchors = choose_distributed_anchors(rng, cluster_count)
    relax_schedule = [1.0, 0.85, 0.70, 0.55, 0.40, 0.0]

    for relax in relax_schedule:
        attempts = 0
        min_dist = base_min_dist * relax
        while len(dets) < n and attempts < 40000:
            attempts += 1

            ccx, ccy = anchors[len(dets) % len(anchors)]
            cx = rng.gauss(ccx, sigma_x)
            cy = rng.gauss(ccy, sigma_y)

            w, h = sample_box_size(rng)
            box = make_box(cx, cy, w, h)
            if box is None:
                continue

            _, _, _, _, _, _, bx, by = box_geometry(box)

            if min_dist > 1e-6:
                if any(math.hypot(bx - px, by - py) < min_dist for px, py in centers_used):
                    continue

            x1, y1, x2, y2 = box
            dets.append({
                "xyxy": [x1, y1, x2, y2],
                "conf": 1.0,
                "cls": 0,
                "name": "synthetic",
                "box_center": [bx, by],
            })
            centers_used.append((bx, by))

        if len(dets) >= n:
            break

    fallback_attempts = 0
    while len(dets) < n and fallback_attempts < 50000:
        fallback_attempts += 1
        cx = rng.uniform(120, CANVAS_W - 120)
        cy = rng.uniform(100, CANVAS_H - 100)
        w, h = sample_box_size(rng)
        box = make_box(cx, cy, w, h)
        if box is None:
            continue

        x1, y1, x2, y2 = box
        bx = (x1 + x2) / 2.0
        by = (y1 + y2) / 2.0
        dets.append({
            "xyxy": [x1, y1, x2, y2],
            "conf": 1.0,
            "cls": 0,
            "name": "synthetic",
            "box_center": [bx, by],
        })

    if len(dets) < n:
        raise RuntimeError(
            f"Only generated {len(dets)} / {n} boxes for overlap={overlap_level}. "
            f"Try reducing --target_counts or increasing canvas size."
        )
    return dets


def build_target_models_quick(dets: List[dict], view_dict: Dict[str, float], snapshot_zoom: float = 1.0):
    """
    Lightweight target-only modeling for generation scoring.
    No overlap candidate generation, only target pixel layers.
    """
    target_models = []
    target_specs = []

    for idx, det in enumerate(dets):
        box = det["xyxy"]
        zmin, zmax, current_ratio = target_zoom_range_from_box(
            box=box,
            view_dict=view_dict,
            snapshot_zoom=snapshot_zoom,
            canvas_w=CANVAS_W,
            canvas_h=CANVAS_H,
            min_ratio=MIN_IMAGING_RATIO,
        )
        if zmin is None or zmax is None:
            continue
        layers = z_layers_including_exact_zmax(zmin, zmax, CAMERA_Z_STEP)
        if not layers:
            continue
        target_specs.append({
            "idx": idx,
            "det": det,
            "box": box,
            "zmin": zmin,
            "zmax": zmax,
            "current_ratio": current_ratio,
            "layers": layers,
        })

    z_values = sorted({z for spec in target_specs for z in spec["layers"]})
    zoom_windows = get_zoom_windows_for_values(z_values, view_dict)

    for spec in target_specs:
        det = spec["det"]
        box = spec["box"]
        pixel_layers = {}
        for z in spec["layers"]:
            region = feasible_pixel_region_fast(box, z, zoom_windows, view_dict=view_dict)
            if region is not None:
                pixel_layers[float(z)] = region
        if not pixel_layers:
            continue
        target_models.append({
            "name": f"T{spec['idx']}",
            "box": box,
            "box_center": det["box_center"],
            "current_ratio": spec["current_ratio"],
            "zmin": spec["zmin"],
            "zmax": spec["zmax"],
            "pixel_layers": pixel_layers,
        })
    return target_models


def pairwise_feasible_overlap_ratio(target_models: List[dict]) -> float:
    n = len(target_models)
    if n < 2:
        return 0.0
    overlap_pairs = 0
    total_pairs = n * (n - 1) / 2
    for i in range(n):
        mi = target_models[i]
        zi = set(mi["pixel_layers"].keys())
        for j in range(i + 1, n):
            mj = target_models[j]
            common_z = zi & set(mj["pixel_layers"].keys())
            has_overlap = False
            for z in common_z:
                inter = region_intersection([mi["pixel_layers"][z], mj["pixel_layers"][z]])
                if inter is not None and region_area(inter) > 1e-9:
                    has_overlap = True
                    break
            if has_overlap:
                overlap_pairs += 1
    return overlap_pairs / total_pairs


def overlap_targets_for_regime(overlap_level: str):
    """
    Target raw-box overlap and feasible-region overlap levels.
    Raw overlap is kept relatively low; feasible-region overlap increases more clearly.
    """
    if overlap_level == "low":
        return 0.005, 0.10
    elif overlap_level == "medium":
        return 0.020, 0.25
    else:
        return 0.050, 0.45


def scene_score(raw_overlap: float, feasible_overlap: float, overlap_level: str) -> float:
    raw_t, feas_t = overlap_targets_for_regime(overlap_level)

    # Feasible-region overlap should dominate the regime semantics.
    score = 1.5 * (raw_overlap - raw_t) ** 2 + 4.0 * (feasible_overlap - feas_t) ** 2

    # Penalize raw-box overlap too much, regardless of regime.
    if raw_overlap > 0.18:
        score += 5.0 * (raw_overlap - 0.18) ** 2

    # Encourage monotonic feasible overlap regimes.
    if overlap_level == "low" and feasible_overlap > 0.22:
        score += 2.0 * (feasible_overlap - 0.22) ** 2
    elif overlap_level == "medium" and not (0.12 <= feasible_overlap <= 0.42):
        delta = min(abs(feasible_overlap - 0.12), abs(feasible_overlap - 0.42))
        score += 2.5 * delta * delta
    elif overlap_level == "high" and feasible_overlap < 0.28:
        score += 4.0 * (0.28 - feasible_overlap) ** 2

    return score


def attach_scene_metadata(dets: List[dict], overlap_level: str, scene_metrics: Dict[str, float]):
    out = []
    for d in dets:
        dd = dict(d)
        dd["designed_regime"] = overlap_level
        dd["scene_raw_box_overlap_pair_ratio"] = float(scene_metrics["raw_box_overlap_pair_ratio"])
        dd["scene_feasible_overlap_pair_ratio"] = float(scene_metrics["feasible_overlap_pair_ratio"])
        out.append(dd)
    return out


def generate_virtual_detections(n: int, overlap_level: str, seed: int,
                                view_dict: Dict[str, float], snapshot_zoom: float = 1.0):
    """
    Hybrid generator:
    1) Roll back raw-box generation to the v3 spatial overlap mechanism.
    2) Among multiple v3-style candidate scenes, choose the one that best matches
       both raw-box overlap level and feasible-region overlap level.
    """
    best = None
    best_score = float("inf")

    # Try multiple v3-style scenes and keep the best one according to the joint criterion.
    for scene_retry in range(14):
        cur_seed = seed + 7919 * scene_retry
        dets = generate_virtual_detections_base_v3(n, overlap_level, cur_seed)

        raw_overlap = raw_box_overlap_pair_ratio(dets)
        target_models = build_target_models_quick(dets, view_dict, snapshot_zoom=snapshot_zoom)
        feasible_overlap = pairwise_feasible_overlap_ratio(target_models)

        metrics = {
            "raw_box_overlap_pair_ratio": raw_overlap,
            "feasible_overlap_pair_ratio": feasible_overlap,
        }
        score = scene_score(raw_overlap, feasible_overlap, overlap_level)

        if score < best_score:
            best_score = score
            best = attach_scene_metadata(dets, overlap_level, metrics)

    if best is None:
        raise RuntimeError(
            f"Failed to generate a valid hybrid synthetic scene for N={n}, overlap={overlap_level}."
        )
    return best


def save_generated_boxes(dets: List[dict], n: int, overlap_level: str, scene_idx: int, out_dir: str):

    scene_dir = os.path.join(out_dir, "generated_boxes", f"N{n}", overlap_level)
    os.makedirs(scene_dir, exist_ok=True)
    rows = []
    for i, d in enumerate(dets):
        x1, y1, x2, y2, w, h, cx, cy = box_geometry(d["xyxy"])
        rows.append({"target_id": i, "group_id": d.get("designed_group_id", -1),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                     "cx": cx, "cy": cy, "w": w, "h": h,
                     "designed_share_zoom": d.get("designed_share_zoom", np.nan),
                     "designed_common_center_x": d.get("designed_common_center_x", np.nan),
                     "designed_common_center_y": d.get("designed_common_center_y", np.nan)})
    pd.DataFrame(rows).to_csv(os.path.join(scene_dir, f"scene_{scene_idx:03d}_boxes.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10.5, 6))
    for i, d in enumerate(dets):
        x1, y1, x2, y2 = d["xyxy"]
        gid = d.get("designed_group_id", -1)
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=1.1)
        ax.add_patch(rect)
        ax.text(x1, y1 - 4, f"T{i}/G{gid}", fontsize=7)
        ccx = d.get("designed_common_center_x", None)
        ccy = d.get("designed_common_center_y", None)
        if ccx is not None and ccy is not None:
            ax.plot(ccx, ccy, marker="x", markersize=5)
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)
    ax.set_title(f"N={n}, overlap={overlap_level}, scene={scene_idx}")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(scene_dir, f"scene_{scene_idx:03d}_boxes.png"))
    plt.close(fig)


def sample_layer_quality_checks(target_models: List[dict], rng: random.Random, num_samples_per_target: int = 3) -> Tuple[int, int]:
    total = 0
    passed = 0
    for m in target_models:
        z_keys = sorted(m["pixel_layers"].keys())
        if not z_keys:
            continue
        sample_keys = rng.sample(z_keys, k=min(num_samples_per_target, len(z_keys)))
        _, _, _, _, w, h, _, _ = box_geometry(m["box"])
        target_area = w * h
        for z in sample_keys:
            region = m["pixel_layers"][z]
            lx, ux, ly, uy = region
            wz = ux - lx
            hz = uy - ly
            final_view_area = wz * hz
            achieved_ratio = target_area / max(final_view_area, 1e-9)
            total += 1
            if achieved_ratio + 1e-12 >= MIN_IMAGING_RATIO:
                passed += 1
    return passed, total


def mean_feasible_region_ratio(target_models: List[dict]) -> float:
    if not target_models:
        return 0.0
    frame_area = CANVAS_W * CANVAS_H
    vals = []
    for m in target_models:
        if not m["pixel_layers"]:
            continue
        layer_ratios = [region_area(r) / frame_area for r in m["pixel_layers"].values()]
        if layer_ratios:
            vals.append(float(np.mean(layer_ratios)))
    return float(np.mean(vals)) if vals else 0.0


def mean_zoom_span(target_models: List[dict]) -> float:
    if not target_models:
        return 0.0
    spans = [float(m["zmax"] - m["zmin"]) for m in target_models]
    return float(np.mean(spans)) if spans else 0.0


def coverage_rate(solution: List[dict], target_models: List[dict]) -> float:
    target_names = {t["name"] for t in target_models}
    covered = set()
    for c in solution:
        covered.update(c["members"])
    return len(covered & target_names) / max(len(target_names), 1)


def selected_overlap_ratio(solution: List[dict]) -> float:
    if not solution:
        return 0.0
    overlap_count = sum(1 for c in solution if len(c["members"]) > 1)
    return overlap_count / len(solution)


def greedy_solution_size(models: dict) -> int:
    all_targets, target_to_bit, candidates, cand_masks, full_mask = build_bitmask_cover_problem(models)
    sol = greedy_cover_upper_bound_mask(full_mask, candidates, cand_masks)
    return len(sol) if sol is not None else len(all_targets)


def candidate_validity_sampling(overlap_models: List[dict], num_samples: int, seed: int) -> Tuple[int, int]:
    rng = random.Random(seed)
    if not overlap_models:
        return 0, 0
    chosen = rng.sample(overlap_models, k=min(num_samples, len(overlap_models)))
    valid = sum(1 for c in chosen if len(c.get("pixel_layers", {})) > 0)
    return valid, len(chosen)



'''

def round_float(x, ndigits=6):
    return round(float(x), ndigits)

def region_points_for_pt_mapping(region):
    """
    映射到 PTZ 空间时使用的截面采样点：
    - 点：1点
    - 线：2端点 + 1中点
    - 面：4角点 + 4边中点
    不包含中心点
    """
    lx, ux, ly, uy = region
    eps = 1e-08
    if abs(lx - ux) < eps and abs(ly - uy) < eps:
        return [(lx, ly)]
    if abs(lx - ux) < eps:
        return [(lx, ly), (lx, (ly + uy) / 2.0), (lx, uy)]
    if abs(ly - uy) < eps:
        return [(lx, ly), ((lx + ux) / 2.0, ly), (ux, ly)]
    cx = (lx + ux) / 2.0
    cy = (ly + uy) / 2.0
    return [(lx, ly), (ux, ly), (ux, uy), (lx, uy), (cx, ly), (ux, cy), (cx, uy), (lx, cy)]

def compute_centroid_from_cross_sections(cross_sections):
    if not cross_sections:
        return [0.0, 0.0, 0.0]
    section_centers = []
    for z, vertices in cross_sections:
        if not vertices:
            continue
        xs = [float(v[0]) for v in vertices]
        ys = [float(v[1]) for v in vertices]
        section_centers.append((sum(xs) / len(xs), sum(ys) / len(ys), float(z)))
    if not section_centers:
        return [0.0, 0.0, 0.0]
    cx = sum((p[0] for p in section_centers)) / len(section_centers)
    cy = sum((p[1] for p in section_centers)) / len(section_centers)
    cz = sum((p[2] for p in section_centers)) / len(section_centers)
    return [round_float(cx), round_float(cy), round_float(cz)]

def pt_layers_to_cross_sections(pt_layers):
    cross_sections = []
    for z in sorted(pt_layers.keys()):
        pts = pt_layers[z]
        vertices = []
        for p, t, _ in pts:
            vertices.append([round_float(p), round_float(t)])
        cross_sections.append([round_float(z), vertices])
    return cross_sections

def model_item_to_planner_target(model_item):
    cross_sections = pt_layers_to_cross_sections(model_item.get('pt_layers', {}))
    centroid = compute_centroid_from_cross_sections(cross_sections)
    return {'centroid': centroid, 'cross_sections': cross_sections}

SCHEMA_VERSION = 4
G = None
PIXEL = None
TRAVEL = None


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, 'tolist'):
        return plain(value.tolist())
    if hasattr(value, 'item'):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@contextmanager
def output_lock(path, wait_s=120.0):
    """操作系统文件锁，进程退出后自动释放。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell()==0:
            stream.write(b'0')
            stream.flush()
        deadline = time.monotonic()+wait_s
        while True:
            try:
                stream.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic()>=deadline:
                    raise TimeoutError(f'输出目录正在被其他进程使用：{path.parent}')
                time.sleep(0.1)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=='nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def replace_output(temp, path, csv_fallback=False):
    for attempt in range(6):
        try:
            os.replace(temp, path)
            return path
        except PermissionError:
            if attempt<5:
                time.sleep(0.2*(attempt+1))
                continue
            if not csv_fallback:
                raise
            stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
            fallback = path.with_name(f'{path.stem}_未覆盖_{stamp}_{uuid.uuid4().hex[:8]}{path.suffix}')
            os.replace(temp, fallback)
            print(f'汇总文件被占用，最新数据已保存至 {fallback}', flush=True)
            return fallback


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    replace_output(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(plain(v), ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()})
    return replace_output(temp, path, csv_fallback=True)


def initialize_models():
    global G, PIXEL, TRAVEL
    sys.path.insert(0, str(PROJECT_ROOT))
    print('主进程：加载NumPy和纯几何/时间模型utils',flush=True)
    import numpy  # noqa: F401
    from utils import pixel_to_pt
    from utils.ptz_move_cost import travel_time_ptz
    PIXEL, TRAVEL = pixel_to_pt, travel_time_ptz
    G = types.ModuleType('embedded_capture_geometry')
    exec(compile(EMBEDDED_GEOMETRY_SOURCE, '<user_capture_geometry>', 'exec'), G.__dict__)
    G.MIN_IMAGING_RATIO = IMAGING_RATIO
    G.BEAM_WIDTH = CAPTURE_BEAM_WIDTH
    G.BEAM_EXPAND = CAPTURE_BEAM_EXPAND
    G.OVERLAP_LAYER_STRIDE = OVERLAP_LAYER_STRIDE
    G.OVERLAP_COMPONENT_SEEDS = OVERLAP_NODE_SEEDS
    G.OVERLAP_EDGE_SEEDS = OVERLAP_EDGE_SEEDS
    G.init_zoom_window_lut(VIEW_FOV)
    return {'pixel_to_pt': file_digest(pixel_to_pt.__file__),
            'translate_z': file_digest(G.translate_z.__file__),
            'ptz_move_cost': file_digest(importlib.import_module('utils.ptz_move_cost').__file__)}


def scene_reference_ptz():
    return quantize([*SCENE_REFERENCE_PAN_TILT, SNAPSHOT_ZOOM])


def scene_center_ptz():
    pt = PIXEL.re_absoute_coordinate_test_invert(
        scene_reference_ptz(), G.CANVAS_W / 2, G.CANVAS_H / 2, VIEW_FOV)
    if pt is None or len(pt) < 2:
        raise ValueError('场景中心像素无法转换为PTZ')
    return quantize([pt[0], pt[1], SNAPSHOT_ZOOM])


def model_config():
    return {'schema': SCHEMA_VERSION, 'fov': VIEW_FOV, 'start': START_PTZ,
            'scene_reference_ptz': scene_reference_ptz(), 'center_pixel': [G.CANVAS_W / 2, G.CANVAS_H / 2],
            'snapshot_zoom': SNAPSHOT_ZOOM, 'tau': IMAGING_RATIO,
            'source_geometry_hash': hashlib.sha256(EMBEDDED_GEOMETRY_SOURCE.encode()).hexdigest(),
            'seed': BASE_SEED, 'pan': PAN_RANGE, 'tilt': TILT_RANGE, 'zoom': ZOOM_RANGE,
            'ptz_decimals': PTZ_DECIMALS}


def run_config(profile, deps):
    names = ['API_EUCLIDEAN', 'API_PTZ', 'API_OGSOA', 'METHOD_SOLVE_LIMIT_S', 'API_SERVER_TIME_UNIT',
             'SCIPY_WORKER_PYTHON', 'CAMERA_WORKER_PYTHON', 'WORKER_STARTUP_ALLOWANCE_S',
             'READ_CAMERA_FOV', 'CAMERA_FOV_ZOOM_TOLERANCE', 'PAN_MOTION_USES_SHORTEST_ARC', 'API_SEED_FIELD', 'API_RETURNS_CLOSED_TOUR', 'API_START_MATCH_ATOL',
             'TARGET_COUNTS', 'SCENES_PER_SETTING', 'PLANNER_REPEATS', 'OVERLAPS',
             'METHODS', 'BOOTSTRAP_REPEATS', 'FRIEDMAN_PERMUTATIONS', 'SUMMARY_EVERY_SCENES', 'RUN_CETSP', 'CETSP_FIXED_SET', 'CETSP_ENUMERATION_LIMIT_S',
             'CETSP_MAX_N', 'CETSP_MAX_SAMPLES', 'CETSP_LAYERS_PER_REGION', 'CETSP_POINTS_PER_LAYER',
             'CETSP_MIP_REL_GAP', 'T_CMD_S', 'T_ACQ_S', 'TIME_FUNCTION_INCLUDED_CMD_S',
             'TIME_FUNCTION_INCLUDED_ACQ_S', 'TIME_MODEL_DESCRIPTION', 'COMMAND_CALLS_PER_CAPTURE', 'COMMAND_CALLS_PER_RETURN',
             'COVERAGE_PTZ_TOLERANCE', 'VOLUME_TOLERANCE_DEG', 'CAPTURE_BEAM_WIDTH', 'CAPTURE_BEAM_EXPAND',
             'OVERLAP_LAYER_STRIDE', 'OVERLAP_NODE_SEEDS', 'OVERLAP_EDGE_SEEDS', 'GREEDY_LAYERS_PER_REGION', 'GREEDY_POINTS_PER_LAYER']
    return {'model': model_config(), 'profile': profile, 'dependencies': deps,
            'options': {name: globals()[name] for name in names},
            'implementation_hash': digest([ast.dump(n) for n in ast.parse(Path(__file__).read_text(encoding='utf-8')).body
                                          if isinstance(n,ast.FunctionDef)])}


def lock_config(path, config):
    if path.exists() and read_json(path) != plain(config):
        raise RuntimeError(f'配置与已有目录不一致：{path}。请更换EXPERIMENT_ID或恢复原参数。')
    save_json(path, config)


def hull(points):
    pts = sorted(set((float(p[0]), float(p[1])) for p in points))
    if len(pts) <= 2:
        return pts
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def in_polygon(p, poly, tol=VOLUME_TOLERANCE_DEG):
    poly = hull(poly)
    if not poly:
        return False
    x, y = p
    if len(poly) == 1:
        return math.hypot(x-poly[0][0], y-poly[0][1]) <= tol
    if len(poly) == 2:
        a, b = poly
        dx, dy = b[0]-a[0], b[1]-a[1]
        length2 = dx*dx+dy*dy
        u = max(0.0, min(1.0, ((x-a[0])*dx+(y-a[1])*dy)/length2))
        return math.hypot(x-a[0]-u*dx, y-a[1]-u*dy) <= tol
    for a, b in zip(poly, poly[1:]+poly[:1]):
        cross = (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])
        if cross < -tol*max(math.hypot(b[0]-a[0], b[1]-a[1]), 1e-12):
            return False
    return True


def inside_strict(ptz, target):
    """分层凸多边形内判定；中间z采用相邻截面的Minkowski线性插值。
    pan跨0/360时以可行域首截面为基准解缠。此为保存的分层模型，不声称真实光学严格边界。
    """
    p, t, z = map(float, ptz)
    sections = sorted(target['cross_sections'], key=lambda s: float(s[0]))
    if not sections or z < sections[0][0]-1e-8 or z > sections[-1][0]+1e-8:
        return False
    vertices0 = next((vertices for level,vertices in sections if vertices),None)
    if not vertices0:
        return False
    anchor = float(vertices0[0][0])
    p = anchor+((p-anchor+180.0)%360.0)-180.0
    def unwrap(vertices):
        return [(anchor+((float(v[0])-anchor+180.0)%360.0)-180.0,float(v[1])) for v in vertices]
    for level, vertices in sections:
        if abs(float(level)-z) <= 1e-8:
            return in_polygon((p,t), unwrap(vertices))
    for (za, va), (zb, vb) in zip(sections, sections[1:]):
        if za < z < zb:
            ratio = (z-za)/(zb-za)
            a, b = unwrap(va), unwrap(vb)
            # 凸多边形Minkowski插值；不依赖原采样点排列顺序。
            pts = [((1-ratio)*x+ratio*u, (1-ratio)*y+ratio*v) for x,y in a for u,v in b]
            return in_polygon((p,t), pts)
    return False


def inside(ptz, target):
    """验收判定：PTZ点到分层体的各坐标误差分别不超过顶部容差。
    等价于查询以该点为中心的轴对齐误差盒是否与体相交。
    只用于验收；规划采样仍调用inside_strict，不扩张优化可行域。
    """
    if inside_strict(ptz,target):
        return True
    dp,dt,dz = map(float,COVERAGE_PTZ_TOLERANCE)
    if min(dp,dt,dz)<0 or not all(math.isfinite(x) for x in (dp,dt,dz)):
        raise ValueError('覆盖容差必须是三个有限非负数')
    if dp==dt==dz==0:
        return False
    sections = [(float(level),vertices) for level,vertices in target['cross_sections'] if vertices]
    sections.sort(key=lambda x:x[0])
    if not sections:
        return False
    p,t,z = map(float,ptz)
    anchor = float(sections[0][1][0][0])
    p = anchor+((p-anchor+180.0)%360.0)-180.0
    def unwrap(vertices):
        return hull([(anchor+((float(v[0])-anchor+180.0)%360.0)-180.0,float(v[1])) for v in vertices])
    def overlaps(poly):
        expanded = [(x+sx,y+sy) for x,y in poly for sx in (-dp,dp) for sy in (-dt,dt)]
        return in_polygon((p,t),expanded)
    lo,hi = z-dz,z+dz
    eps = 1e-9
    if hi<sections[0][0]-eps or lo>sections[-1][0]+eps:
        return False
    if len(sections)==1:
        return lo-eps<=sections[0][0]<=hi+eps and overlaps(unwrap(sections[0][1]))
    for (za,va),(zb,vb) in zip(sections,sections[1:]):
        left,right = max(lo,za),min(hi,zb)
        if left>right+eps:
            continue
        if zb<=za:
            if overlaps(unwrap(va)+unwrap(vb)):
                return True
            continue
        a,b = unwrap(va),unwrap(vb)
        projected = []
        for level in (left,right):
            ratio = max(0.,min(1.,(level-za)/(zb-za)))
            projected.extend(((1-ratio)*x+ratio*u,(1-ratio)*y+ratio*v) for x,y in a for u,v in b)
        # 在该z区间内的体投影为两端截面的凸包；与PT误差矩形相交即通过。
        if overlaps(hull(projected)):
            return True
    return False


def normalize_pan(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'非法Pan角度：{value}')
    return value % 360.0


def normalize_ptz(point):
    if len(point) != 3 or not all(math.isfinite(float(v)) for v in point):
        raise ValueError(f'非法PTZ点：{point}')
    return [normalize_pan(point[0]), float(point[1]), float(point[2])]


def quantize(point):
    # 先消除负角/多圈表示，量化后再次取模，避免359.96舍入为360.0。
    p,t,z = normalize_ptz(point)
    p = normalize_pan(round(p,PTZ_DECIMALS))
    t,z = round(t,PTZ_DECIMALS),round(z,PTZ_DECIMALS)
    if not (PAN_RANGE[0] <= p < PAN_RANGE[1] and TILT_RANGE[0] <= t <= TILT_RANGE[1]
            and ZOOM_RANGE[0] <= z <= ZOOM_RANGE[1]):
        raise ValueError(f'量化后PTZ越界：{[p,t,z]}；Pan已归一化，需检查Tilt/Zoom或自定义范围')
    return [p,t,z]


def move_focus(a, b):
    start,end = normalize_ptz(a),normalize_ptz(b)
    if PAN_MOTION_USES_SHORTEST_ARC:
        # 时间模型依赖角度差：构造等价的相邻圈坐标，使差值处于[-180,180)。
        # 该临时展开坐标仅传给标定时间函数；保存/设备执行坐标始终为[0,360)。
        end[0] = start[0]+((end[0]-start[0]+180.0)%360.0)-180.0
    value = float(TRAVEL(start,end)) - TIME_FUNCTION_INCLUDED_CMD_S - TIME_FUNCTION_INCLUDED_ACQ_S
    if not math.isfinite(value) or value < -1e-9:
        raise ValueError('运动对焦函数返回非法时间；检查已包含开销配置。')
    return max(0.0,value)


def capture_cost(a, b):
    return move_focus(a, b) + COMMAND_CALLS_PER_CAPTURE*T_CMD_S + T_ACQ_S


def return_cost(a):
    return move_focus(a, START_PTZ) + COMMAND_CALLS_PER_RETURN*T_CMD_S


def score_path(path):
    current = quantize(START_PTZ)
    path = [quantize(point) for point in path]
    steps = []
    for index, p in enumerate(path):
        mf = move_focus(current, p)
        steps.append({'step': index, 'from_ptz': current[:], 'ptz': list(p), 'capture': True,
                      'motion_focus_s': mf, 'command_calls': COMMAND_CALLS_PER_CAPTURE,
                      'command_s': COMMAND_CALLS_PER_CAPTURE*T_CMD_S,
                      'acquisition_s': T_ACQ_S,
                      'total_s': mf + COMMAND_CALLS_PER_CAPTURE*T_CMD_S + T_ACQ_S})
        current = list(p)
    return_step = None
    if path:
        return_total = return_cost(current)
        command_s = COMMAND_CALLS_PER_RETURN*T_CMD_S
        return_step = {'step': len(path), 'from_ptz': current, 'ptz': quantize(START_PTZ),
                       'capture': False, 'motion_focus_s': return_total-command_s,
                       'command_calls': COMMAND_CALLS_PER_RETURN, 'command_s': command_s,
                       'acquisition_s': 0.0, 'total_s': return_total}
        steps.append(return_step)
    return {'viewpoint_count': len(path), 'steps': steps, 'return_step': return_step,
            'return_s': return_step['total_s'] if return_step else 0.0,
            'motion_focus_s': sum(s['motion_focus_s'] for s in steps),
            'command_s': sum(s['command_s'] for s in steps),
            'acquisition_s': sum(s['acquisition_s'] for s in steps),
            'predicted_execution_s': sum(s['total_s'] for s in steps),
            'protocol': 'closed path; initial positioning excluded; final return without capture',
            'timing_model': TIME_MODEL_DESCRIPTION}


def maximum_assignment(path, regions):
    matches = {}
    def augment(i, seen):
        for j, point in enumerate(path):
            if j in seen or not inside(point, regions[i]):
                continue
            seen.add(j)
            if j not in matches or augment(matches[j], seen):
                matches[j] = i
                return True
        return False
    for i in range(len(regions)):
        augment(i, set())
    return matches


def validate_route(path, originals, required, independent=False):
    strict_seen = {t['name'] for t in originals for p in path if inside_strict(p,t)}
    coverage = [[t['name'] for t in originals if inside(p, t)] for p in path]
    seen = set(itertools.chain.from_iterable(coverage))
    names = {t['name'] for t in originals}
    missing = sorted(names-seen)
    assignment = maximum_assignment(path, required) if independent else {}
    missing_regions = [r['name'] for r in required if not any(inside(p, r) for p in path)]
    valid = bool(path) and not missing and not missing_regions
    if independent:
        valid = valid and len(assignment) == len(required) and len(path) == len(required)
    return {'valid': valid, 'coverage_rate': len(seen & names)/len(names) if names else 1.0,
            'missing_targets': missing, 'missing_required_regions': missing_regions,
            'strict_coverage_rate':len(strict_seen & names)/len(names) if names else 1.0,
            'strict_missing_targets':sorted(names-strict_seen),
            'tolerance_accepted_targets':sorted((seen & names)-strict_seen),
            'coverage_ptz_tolerance':COVERAGE_PTZ_TOLERANCE,
            'step_covered_targets': coverage,
            'independent_capture_assignment': {str(k): required[v]['name'] for k,v in assignment.items()},
            'membership_rule': 'convex layered PTZ sections; Minkowski interpolation between z layers',
            'scope': 'modeled coverage, not real-image capture success'}


def map_model(model):
    mapped = {}
    for z, region in sorted(model['pixel_layers'].items(), key=lambda kv: float(kv[0])):
        points = []
        for cx, cy in region_points_for_pt_mapping(region):
            pt = PIXEL.re_absoute_coordinate_test_invert(scene_reference_ptz(), cx, cy, VIEW_FOV)
            if pt is None or not all(math.isfinite(float(v)) for v in pt[:2]):
                raise ValueError(f"像素到PT转换失败：{model['name']}")
            points.append([float(pt[0]), float(pt[1]), float(z)])
        mapped[float(z)] = points
    # 可行域截面保持局部展开坐标；仅执行路径归一化，以免破坏跨零区域的几何形状。
    target = model_item_to_planner_target({'pt_layers': mapped})
    if not target['cross_sections']:
        raise ValueError('空可行体')
    target.update(name=model['name'], members=model.get('members', [model['name']]))
    return target


def layer_indices(length, count):
    if length <= count:
        return list(range(length))
    if count == 1:
        return [length//2]
    return sorted({round(i*(length-1)/(count-1)) for i in range(count)})


def region_samples(target, layer_count, point_rule):
    sections = target['cross_sections']
    points = []
    for index in layer_indices(len(sections), layer_count):
        z, vertices = sections[index]
        # 平面凸包的顶点均值必在凸包内；pan以首顶点为参照解缠。
        anchor = float(vertices[0][0])
        vertices = [(anchor+((float(v[0])-anchor+180)%360)-180, float(v[1])) for v in vertices]
        poly = hull(vertices)
        center = [sum(x for x,y in poly)/len(poly), sum(y for x,y in poly)/len(poly)]
        candidates = [center]
        if point_rule == 'center_corners':
            # 内缩点降低0.1度量化落到边界外的风险；实际仍逐点验证。
            candidates += [[0.9*x+0.1*center[0], 0.9*y+0.1*center[1]] for x,y in poly]
        elif point_rule != 'center':
            raise ValueError('未知采样规则')
        for p,t in candidates:
            try:
                q = quantize([p % 360, t, z])
            except ValueError:
                continue
            if inside_strict(q, target) and q not in points:
                points.append(q)
    return points


def load_scene(n, overlap, scene_index):
    key = f'N{n:03d}_{overlap}_{scene_index:03d}'
    path = SCENE_LIBRARY / digest(model_config())[:12] / f'{key}.json'
    config = model_config()
    if path.exists():
        scene = read_json(path)
        if scene['config'] != plain(config):
            raise RuntimeError(f'场景库配置冲突：{path}。更换SCENE_LIBRARY。')
        return scene
    # 与计数和方法循环顺序无关，pilot/formal共用相同场景ID。
    seed = BASE_SEED + n*100000 + OVERLAPS.index(overlap)*10000 + scene_index
    dets = G.generate_virtual_detections(n, overlap, seed, VIEW_FOV, SNAPSHOT_ZOOM)
    scene = {'id': key, 'n': n, 'overlap': overlap, 'scene_index': scene_index,
             'scene_seed': seed, 'config': config, 'detections': dets}
    scene['scene_hash'] = digest(scene)
    save_json(path, scene)
    return scene


def build_scene_inputs(scene):
    t0 = time.perf_counter()
    # 只做单目标建模，避免No-grouping/OGSOA承担分组计算耗时。
    targets = G.build_target_models_quick(scene['detections'], VIEW_FOV, SNAPSHOT_ZOOM)
    if len(targets) != scene['n']:
        raise ValueError('目标建模数量与输入不符，禁止静默丢弃')
    pixel_single_s = time.perf_counter()-t0
    t0 = time.perf_counter()
    singles = [map_model(t) for t in targets]
    single_map_s = time.perf_counter()-t0
    t0 = time.perf_counter()
    overlaps = G.generate_adaptive_overlap_models(targets)
    candidate_s = time.perf_counter()-t0
    models = {'targets': targets, 'overlaps': overlaps}
    t0 = time.perf_counter()
    chosen = G.select_min_cover_groups(models)
    organization_s = time.perf_counter()-t0
    t0 = time.perf_counter()
    grouped = [map_model(m) for m in chosen['solution']]
    group_map_s = time.perf_counter()-t0
    members = set(itertools.chain.from_iterable(t['members'] for t in grouped))
    if members != {t['name'] for t in singles}:
        raise ValueError('紧凑抓拍集未覆盖全部目标')
    return {'single_pixel_models': targets, 'singles': singles, 'grouped': grouped,
            'timings': {'single_pixel_s': pixel_single_s, 'single_mapping_s': single_map_s,
                        'candidate_generation_s': candidate_s, 'organization_s': organization_s,
                        'selected_mapping_s': group_map_s},
            'candidate_count': len(overlaps), 'compact_count': len(grouped),
            'cover_solver': 'user component-wise cover with beam settings inherited from attachment'}


def modeling_time(method, timings):
    if method in ('Full', 'Geometry-cost', 'Grouped-Greedy', 'Grouped-Fixed-Greedy', 'CETSP-fixed'):
        return sum(timings[k] for k in ('single_pixel_s','candidate_generation_s','organization_s','selected_mapping_s'))
    return timings['single_pixel_s']+timings['single_mapping_s']


def remaining_solve_time(deadline):
    remaining = deadline-time.perf_counter()
    if remaining <= 0:
        raise TimeoutError('已达到该方法的规划时间上限')
    return remaining


class PlannerAPIError(RuntimeError):
    def __init__(self,message,diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def planner_api(url, targets, seed, deadline):
    p,t,z = quantize(START_PTZ)
    # 三个接口均接受 targets。以单点截面把起点作为必须访问的固定节点。
    depot = {'centroid':[p,t,z], 'cross_sections':[[z,[[p,t]]]],
             'name':'__route_start__', 'members':[]}
    payload = {'targets':[depot,*targets]}
    if API_SEED_FIELD:
        payload[API_SEED_FIELD] = seed
    diagnostic = {'url':url,'request_payload':payload,'timeout_s':remaining_solve_time(deadline),
                  'requested_at':timestamp()}
    try:
        result,_ = run_isolated_worker('planner_api',{'diagnostic':diagnostic,'deadline':deadline},
                                       deadline=deadline)
    except TimeoutError as exc:
        diagnostic.update(exception_type='TimeoutError',error=str(exc))
        raise PlannerAPIError(str(exc),diagnostic) from exc
    if 'error' in result:
        raise PlannerAPIError(result['error'],result['diagnostics'])
    return result['raw'],result['elapsed_s'],payload


def request_planner_api(diagnostic, deadline):
    url,payload = diagnostic['url'],diagnostic['request_payload']
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url,data=json.dumps(plain(payload)).encode('utf-8'),
                                     headers={'Content-Type':'application/json'},method='POST')
        with urllib.request.urlopen(req,timeout=remaining_solve_time(deadline)) as response:
            text = response.read().decode('utf-8-sig',errors='replace')
            diagnostic.update(http_status=response.status,response_text=text)
        raw = json.loads(text)
        diagnostic['response_json'] = raw
        if not isinstance(raw,dict) or not isinstance(raw.get('coords'),list):
            raise ValueError('接口返回必须含coords列表')
        if not raw['coords']:
            raise ValueError('非空任务返回空路径')
        return {'raw':raw,'elapsed_s':time.perf_counter()-t0}
    except Exception as exc:
        if isinstance(exc,urllib.error.HTTPError):
            diagnostic['http_status'] = exc.code
            try:
                diagnostic['response_text'] = exc.read().decode('utf-8-sig',errors='replace')
            except Exception:
                pass
        diagnostic.update(exception_type=type(exc).__name__,error=str(exc),elapsed_s=time.perf_counter()-t0)
        return {'error':str(exc),'diagnostics':diagnostic}


def process_api_path(raw_path,return_details=False):
    trace = [{'raw_index':i,'raw_ptz':list(map(float,p)),'normalized_ptz':normalize_ptz(p)}
             for i,p in enumerate(raw_path)]
    if API_RETURNS_CLOSED_TOUR and len(trace)>1 and trace[0]['normalized_ptz']==trace[-1]['normalized_ptz']:
        trace.pop()
    start = quantize(START_PTZ)
    # 在执行量化前定位起点，避免误删量化后恰好与起点重合的真实抓拍点。
    start_indices = []
    for i,item in enumerate(trace):
        p,t,z = item['normalized_ptz']
        if (abs(signed_pan_difference(p,start[0])) <= API_START_MATCH_ATOL
                and abs(t-start[1]) <= API_START_MATCH_ATOL
                and abs(z-start[2]) <= API_START_MATCH_ATOL):
            start_indices.append(i)
    if len(start_indices)!=1:
        raise ValueError(f'接口环路应包含唯一固定起点 {start}，实际匹配 {len(start_indices)} 个')
    first = start_indices[0]
    trace = trace[first+1:]+trace[:first]
    if not trace:
        raise ValueError('接口环路切开后没有抓拍点')
    for item in trace:
        item['execution_ptz'] = quantize(item['normalized_ptz'])
    route = [item['execution_ptz'] for item in trace]
    return (route,trace) if return_details else route


def greedy_regions(regions, fixed_viewpoints=False, deadline=math.inf):
    samples = []
    for region in regions:
        remaining_solve_time(deadline)
        samples.append(region_samples(region,GREEDY_LAYERS_PER_REGION,GREEDY_POINTS_PER_LAYER))
    if any(not s for s in samples):
        raise ValueError('某区域在指定采样规则和执行精度下没有可行点')
    representative_points = None
    if fixed_viewpoints:
        representative_points = []
        for region, candidates in zip(regions, samples):
            center_pan, center_tilt, center_zoom = region['centroid']

            def center_distance(point):
                pan_error = signed_pan_difference(point[0], center_pan)
                return (pan_error**2 + (point[1]-center_tilt)**2 + (point[2]-center_zoom)**2,
                        tuple(point))

            representative_points.append(min(candidates, key=center_distance))
        samples = [[point] for point in representative_points]

    remaining, current, route = set(range(len(regions))), START_PTZ[:], []
    visit_order = []
    while remaining:
        remaining_solve_time(deadline)
        cost, i, _, point = min((capture_cost(current,p),i,tuple(p),p)
                                for i in sorted(remaining) for p in samples[i])
        route.append(point)
        visit_order.append(i)
        current = point
        remaining.remove(i)
    return route, {'rule':('nearest neighbor over fixed feasible representatives' if fixed_viewpoints
                           else 'nearest feasible sampled state among unvisited regions'),
                   'region_visit_order':visit_order,
                   'representative_points':representative_points,
                   'layers_per_region':GREEDY_LAYERS_PER_REGION,
                   'points_per_layer':GREEDY_POINTS_PER_LAYER,
                   'sample_counts':[len(s) for s in samples]}


def original_greedy(scene, deadline=math.inf):
    t0 = time.perf_counter()
    points = []
    for det in scene['detections']:
        remaining_solve_time(deadline)
        zmin,zmax,_ = G.target_zoom_range_from_box(det['xyxy'],VIEW_FOV,SNAPSHOT_ZOOM,
                                                   min_ratio=IMAGING_RATIO)
        if zmin is None:
            raise ValueError('原Greedy目标不可行')
        cx,cy = det['box_center']
        pt = PIXEL.re_absoute_coordinate_test_invert(scene_reference_ptz(),cx,cy,VIEW_FOV)
        if pt is None:
            raise ValueError('原Greedy映射失败')
        points.append(quantize([pt[0],pt[1],zmin]))
    direct_modeling_s = time.perf_counter()-t0
    route, current = [],START_PTZ[:]
    while points:
        remaining_solve_time(deadline)
        index = min(range(len(points)),key=lambda i:capture_cost(current,points[i]))
        current = points.pop(index)
        route.append(current)
    return route, {'rule':'target box center at zmin; nearest neighbor by capture time; no 2-opt',
                   'direct_modeling_s':direct_modeling_s}


def exhaustive_common_regions(targets, deadline=math.inf):
    """枚举非空公共像素区域，保留所有子组，不以最大组替代时间优化候选。
    预算到期返回部分候选并标记不完整；这不影响后续有限离散模型的可行性解释。
    """
    enumeration_limit = min(CETSP_ENUMERATION_LIMIT_S, remaining_solve_time(deadline)/2)
    deadline = time.perf_counter()+enumeration_limit
    found = list(targets)
    visited = 0
    complete = True
    class BudgetExceeded(Exception):
        pass
    def extend(members, layers, start):
        nonlocal visited
        for j in range(start,len(targets)):
            visited += 1
            if time.perf_counter()>deadline or len(found)>=2000:
                raise BudgetExceeded()
            other = targets[j]['pixel_layers']
            common = {}
            for z in layers.keys() & other.keys():
                r = G.intersect_two_regions(layers[z],other[z])
                if r is not None:
                    common[z] = r
            if not common:
                continue
            next_members = members+[targets[j]['name']]
            found.append({'name':'&'.join(next_members),'members':next_members,'pixel_layers':common})
            extend(next_members, common, j+1)
    try:
        for i,target in enumerate(targets):
            extend([target['name']],target['pixel_layers'],i+1)
    except BudgetExceeded:
        complete = False
    return found, {'enumeration_complete':complete,'enumerated_region_count':len(found),
                   'enumeration_nodes':visited,'enumeration_limit_s':enumeration_limit,'region_resource_limit':2000}


def cetsp_samples(inputs, fixed, deadline=math.inf):
    t0 = time.perf_counter()
    if fixed:
        regions = inputs['grouped']
        enum_info = {'enumeration_complete':None,'region_source':'same compact capture set as Full'}
    else:
        pixel_regions,enum_info = exhaustive_common_regions(inputs['single_pixel_models'],deadline)
        regions = []
        for region in pixel_regions:
            remaining_solve_time(deadline)
            regions.append(map_model(region))
        enum_info['region_source'] = 'single-target and enumerated common pixel regions'
    requirements = inputs['grouped'] if fixed else inputs['singles']
    records = []
    for region_index,region in enumerate(regions):
        remaining_solve_time(deadline)
        for p in region_samples(region,CETSP_LAYERS_PER_REGION,CETSP_POINTS_PER_LAYER):
            covers = [region_index] if fixed else [i for i,r in enumerate(requirements) if inside_strict(p,r)]
            if covers:
                records.append({'point':p,'covers':covers,'origin_region':region['name']})
    # 联合问题相同坐标去重；固定集保留按访问任务区分的点副本。
    if not fixed:
        unique = {}
        for r in records:
            key = tuple(r['point'])
            if key not in unique:
                unique[key] = r
        records = list(unique.values())
    before = len(records)
    # 有限采样预算：先保障每个要求至少有一个点，再确定性增加其余点。
    retained, used, covered = [],set(),set()
    for i in range(len(requirements)):
        remaining_solve_time(deadline)
        options = [(j,r) for j,r in enumerate(records) if i in r['covers']]
        if not options:
            raise ValueError(f"CETSP采样未覆盖区域：{requirements[i]['name']}")
        j,r = min(options,key=lambda jr:(capture_cost(START_PTZ,jr[1]['point']),jr[0]))
        if j not in used:
            retained.append(r); used.add(j); covered.update(r['covers'])
    if len(retained)>CETSP_MAX_SAMPLES:
        raise ValueError('CETSP点预算不足以保留必要可行样本')
    # 公共区域来源优先轮转，避免只保留开头的单目标区域。
    remaining = [(j,r) for j,r in enumerate(records) if j not in used]
    remaining.sort(key=lambda jr:(-len(jr[1]['covers']),jr[1]['origin_region'],tuple(jr[1]['point'])))
    if len(remaining)>CETSP_MAX_SAMPLES-len(retained):
        # 在排序后候选的整个范围均匀采样；明确报告截断，不宣称连续完整。
        indices = layer_indices(len(remaining),max(1,CETSP_MAX_SAMPLES-len(retained))) if len(retained)<CETSP_MAX_SAMPLES else []
        remaining = [remaining[i] for i in indices]
    retained.extend(r for j,r in remaining)
    if len(retained)>CETSP_MAX_SAMPLES:
        raise AssertionError('sample budget exceeded')
    return retained,len(requirements),{**enum_info,'sample_count_before_cap':before,
                                       'sample_count':len(retained),'sample_cap_applied':before>len(retained),
                                       'layers_per_region':CETSP_LAYERS_PER_REGION,
                                       'point_rule':CETSP_POINTS_PER_LAYER,
                                       'sample_preparation_s':time.perf_counter()-t0,
                                       'optimality_scope':'saved finite samples only; not continuous PTZ optimum'}


def _solve_discrete_route_local(samples, requirement_count, exact_one=False, limit=METHOD_SOLVE_LIMIT_S, edge_costs=None, deadline=math.inf):
    """起终点为同一相机状态。虚拟终点边计入返程，MTZ约束排除子回路。"""
    print('MILP worker: loading NumPy',flush=True)
    import numpy as np
    print('MILP worker: loading scipy.optimize.milp',flush=True)
    from scipy.optimize import milp, Bounds, LinearConstraint
    print('MILP worker: SciPy loaded',flush=True)
    from scipy.sparse import coo_matrix
    t0 = time.perf_counter()
    count = len(samples)
    if not count:
        raise ValueError('空CETSP采样集')
    sink = count+1
    arcs = [(0,j) for j in range(1,count+1)]
    arcs += [(i,j) for i in range(1,count+1) for j in range(1,count+1) if i!=j]
    arcs += [(i,sink) for i in range(1,count+1)]
    edge_index = {a:i for i,a in enumerate(arcs)}
    edge_count = len(arcs)
    ybase,ubase = edge_count,edge_count+count
    size = edge_count+2*count
    objective = np.zeros(size)
    if edge_costs is not None:
        if len(edge_costs)!=edge_count:
            raise ValueError('跨进程MILP边代价数量不一致')
        objective[:edge_count] = edge_costs
    else:
        for k,(i,j) in enumerate(arcs):
            origin = START_PTZ if i==0 else samples[i-1]['point']
            objective[k] = return_cost(origin) if j==sink else capture_cost(origin,samples[j-1]['point'])
    integrality = np.zeros(size,dtype=int)
    integrality[:edge_count+count] = 1
    lower = np.zeros(size)
    upper = np.ones(size)
    upper[ubase:] = count
    rr,cc,vv,lb,ub = [],[],[],[],[]
    def constraint(terms,lo,hi):
        row = len(lb)
        for col,value in terms:
            rr.append(row);cc.append(col);vv.append(value)
        lb.append(lo);ub.append(hi)
    constraint([(edge_index[(0,j)],1) for j in range(1,count+1)],1,1)
    constraint([(edge_index[(i,sink)],1) for i in range(1,count+1)],1,1)
    for i in range(1,count+1):
        yi = ybase+i-1
        incoming = [(edge_index[(j,i)],1) for j in range(0,count+1) if j!=i]
        outgoing = [(edge_index[(i,j)],1) for j in range(1,count+2) if j!=i]
        constraint(incoming+[(yi,-1)],0,0)
        constraint(outgoing+[(yi,-1)],0,0)
        constraint([(ubase+i-1,1),(yi,-1)],0,np.inf)
        constraint([(ubase+i-1,1),(yi,-count)],-np.inf,0)
    for requirement in range(requirement_count):
        terms = [(ybase+i,1) for i,r in enumerate(samples) if requirement in r['covers']]
        if not terms:
            raise ValueError('采样集未覆盖全部任务')
        constraint(terms,1,1 if exact_one else np.inf)
    big_m = count+1
    for i in range(1,count+1):
        for j in range(1,count+1):
            if i!=j:
                constraint([(ubase+i-1,1),(ubase+j-1,-1),(edge_index[(i,j)],big_m)],
                           -np.inf,big_m-1)
    matrix = coo_matrix((vv,(rr,cc)),shape=(len(lb),size)).tocsc()
    build_s = time.perf_counter()-t0
    t0 = time.perf_counter()
    # 留出少量时间用于读取可行解及进程间返回。
    remaining = remaining_solve_time(deadline)
    solver_limit = min(float(limit), remaining-min(0.15, remaining*0.1))
    result = milp(objective,integrality=integrality,bounds=Bounds(lower,upper),
                  constraints=LinearConstraint(matrix,np.asarray(lb),np.asarray(ub)),
                  options={'time_limit':solver_limit,'mip_rel_gap':CETSP_MIP_REL_GAP,'disp':False})
    solve_s = time.perf_counter()-t0
    info = {'solver_status':int(result.status),'solver_message':str(result.message),
            'proven_optimal':bool(result.status==0), 'model_build_s':build_s,'solver_s':solve_s,
            'mip_gap':getattr(result,'mip_gap',None),'lower_bound_s':getattr(result,'mip_dual_bound',None),
            'objective_s':getattr(result,'fun',None),'variable_count':size,'constraint_count':len(lb)}
    if result.x is None:
        return None,info
    x = result.x
    residual = matrix@x
    feasible = (np.all(residual>=np.asarray(lb)-1e-5) and np.all(residual<=np.asarray(ub)+1e-5)
                and np.max(np.abs(x[:edge_count+count]-np.round(x[:edge_count+count])))<1e-5)
    if not feasible:
        raise ValueError('MILP返回值未通过约束或整数性复核')
    successors = {i:j for k,(i,j) in enumerate(arcs) if x[k]>0.5}
    route,visited,node = [],set(),0
    while True:
        if node not in successors:
            raise ValueError('MILP路径不连通')
        node = successors[node]
        if node==sink:
            break
        if node in visited:
            raise ValueError('MILP包含子回路')
        visited.add(node)
        route.append(samples[node-1]['point'])
    selected = {i+1 for i in range(count) if x[ybase+i]>0.5}
    if visited!=selected:
        raise ValueError('MILP路径未包含全部选中点')
    recovered_cost = sum(float(objective[edge_index[(i,j)]]) for i,j in successors.items())
    if not math.isclose(recovered_cost,float(result.fun),rel_tol=1e-6,abs_tol=1e-5):
        raise ValueError('MILP目标与统一时间评价不一致')
    info['selected_sample_indices'] = [next(i for i,r in enumerate(samples) if r['point']==p) for p in route]
    return route,info


def run_method(method, scene, inputs, repeat, path, config_hash):
    seed = scene['scene_seed']+repeat*100003
    result = {'schema_version':SCHEMA_VERSION,'method':method,'scene_id':scene['id'],
              'n':scene['n'],'overlap':scene['overlap'],'scene_index':scene['scene_index'],
              'scene_hash':scene['scene_hash'],'repeat':repeat,'seed_requested':seed,
              'server_seed_controlled':bool(API_SEED_FIELD),'config_hash':config_hash,
              'created_at':timestamp(),'solve_limit_s':METHOD_SOLVE_LIMIT_S,'start_ptz':START_PTZ,'fov':VIEW_FOV,'status':'started',
              'geometry_timings':inputs['timings'], 'modeling_s':modeling_time(method,inputs['timings'])}
    save_json(path,result)
    grouped = method in ('Full','Geometry-cost','Grouped-Greedy','Grouped-Fixed-Greedy','CETSP-fixed')
    regions = inputs['grouped'] if grouped else inputs['singles']
    independent = method in ('No-grouping','Original-Greedy')
    try:
        t0 = time.perf_counter()
        deadline = t0+METHOD_SOLVE_LIMIT_S
        result['stage'] = 'planning'
        raw,api_wall,payload = None,None,None
        extras = {}
        coordinate_trace = None
        samples = None
        if method in ('Full','No-grouping','Geometry-cost','OGSOA-GRO'):
            url = API_EUCLIDEAN if method=='Geometry-cost' else API_OGSOA if method=='OGSOA-GRO' else API_PTZ
            result['endpoint'] = url
            result['stage'] = 'api_request'
            raw,api_wall,payload = planner_api(url,regions,seed,deadline)
            result.update(raw_api_response=raw,api_payload=payload)
            result['stage'] = 'coordinate_processing'
            route,coordinate_trace = process_api_path(raw['coords'],return_details=True)
            extras['endpoint'] = url
            extras['api_roundtrip_s'] = api_wall
            extras['server_time_raw'] = raw.get('t')
            extras['server_time_unit'] = API_SERVER_TIME_UNIT
            if isinstance(raw.get('t'),(int,float)):
                extras['server_planning_s'] = float(raw['t'])/(1000 if API_SERVER_TIME_UNIT=='ms' else 1)
            extras['path_postprocess'] = 'cut_cycle_at_fixed_start'
        elif method in ('Grouped-Greedy','Grouped-Fixed-Greedy'):
            route,extras = greedy_regions(regions,fixed_viewpoints=(method=='Grouped-Fixed-Greedy'),deadline=deadline)
        elif method=='Original-Greedy':
            route,extras = original_greedy(scene,deadline)
        elif method.startswith('CETSP-'):
            fixed = method=='CETSP-fixed'
            result['stage'] = 'cetsp_sampling'
            samples,requirements,sample_info = cetsp_samples(inputs,fixed,deadline)
            result['stage'] = 'cetsp_solver'
            route,solver_info = solve_discrete_route(samples,requirements,exact_one=fixed,deadline=deadline)
            extras = {**sample_info,**solver_info}
            if route is None:
                result.update(status='timeout' if solver_info['solver_status']==1 else 'no_feasible_solution',planner_info=extras,
                              planning_wall_s=time.perf_counter()-t0)
                save_json(path.with_name(path.stem+'_samples.json'),{'samples':samples,'info':sample_info})
                return finalize_run_record(path,result,inputs,scene)
        else:
            raise ValueError('未知方法：'+method)
        remaining_solve_time(deadline)
        planning_wall = time.perf_counter()-t0
        if method.startswith('CETSP-'):
            save_json(path.with_name(path.stem+'_samples.json'),{'samples':samples,'info':sample_info})
        if method=='Original-Greedy':
            result['modeling_s'] = extras['direct_modeling_s']
            planning_wall = max(0.0,planning_wall-extras['direct_modeling_s'])
        result.update(stage='coordinate_processing',prequantized_path=plain(route))
        route = [quantize(p) for p in route]
        result.update(execution_path=route, closed_path=[START_PTZ, *route, START_PTZ],
                      coordinate_trace=coordinate_trace, stage='coverage_validation')
        validation = validate_route(route,inputs['singles'],regions,independent)
        if method=='CETSP-fixed':
            # 固定集参考每个区域一次访问，验证注入式分配。
            matching = maximum_assignment(route,regions)
            validation['fixed_set_assignment_count'] = len(matching)
            validation['valid'] &= len(route)==len(regions) and len(matching)==len(regions)
        result.update(validation=validation,stage='time_evaluation')
        score = score_path(route)
        for step,covered in zip(score['steps'],validation['step_covered_targets']):
            step['covered_targets'] = covered
        result.update(status='ok' if validation['valid'] else 'invalid_coverage',
                      stage='completed' if validation['valid'] else 'coverage_validation',
                      input_region_count=len(regions), execution_path=route,
                      raw_api_response=raw, api_payload=payload, planner_info=extras, coordinate_trace=coordinate_trace,
                      planning_wall_s=planning_wall, validation=validation, simulation=score,
                      total_predicted_task_s=result['modeling_s']+planning_wall+score['predicted_execution_s'])
        if method=='No-grouping':
            result['independent_capture_policy'] = 'one acquisition per original target, validated by injective assignment; service internals unverified'
    except KeyboardInterrupt:
        result.update(status='interrupted',error='用户中断当前运行',traceback=traceback.format_exc())
        finalize_run_record(path,result,inputs,scene)
        raise
    except Exception as exc:
        result.update(status='failed',error=str(exc),traceback=traceback.format_exc())
        if samples is not None:
            save_json(path.with_name(path.stem+'_samples.json'),{'samples':samples,'info':sample_info})
        if isinstance(exc,TimeoutError) or (
                isinstance(exc,PlannerAPIError) and exc.diagnostics.get('exception_type')=='TimeoutError'):
            result.update(status='timeout',planning_wall_s=time.perf_counter()-t0)
        if isinstance(exc,PlannerAPIError):
            result['api_diagnostics'] = plain(exc.diagnostics)
            result['api_payload'] = exc.diagnostics.get('request_payload')
            if isinstance(exc.diagnostics.get('response_json'),dict):
                result['raw_api_response'] = exc.diagnostics['response_json']
    return finalize_run_record(path,result,inputs,scene)


def batch(profile):
    global START_PTZ
    validate_scale()
    camera_context = read_fov_from_camera()
    deps = initialize_models()
    START_PTZ = scene_center_ptz()
    config = run_config(profile,deps)
    confighash = digest(config)
    run_dir = automatic_run_directory(profile,config)
    run_dir.mkdir(parents=True,exist_ok=True)
    with output_lock(run_dir/'.planning.lock', wait_s=0.0):
        lock_config(run_dir/'config.json',config)
        save_json(OUTPUT_ROOT/EXPERIMENT_ID/'latest_run.json',
                  {'run_directory':str(run_dir.resolve()),'profile':profile,'config_hash':confighash,'at':timestamp()})
        save_json(run_dir/'environment.json',{'python':sys.version,'platform':platform.platform(),
                                             'source_file_hash':file_digest(__file__),'camera_fov_context':camera_context,'at':timestamp()})
        counts,scene_count,repeats = list(TARGET_COUNTS),SCENES_PER_SETTING,PLANNER_REPEATS
        main_methods = ['Full'] if profile=='reference' else METHODS
        # formal默认五组主方法及启用的两个CETSP参考；RUN_CETSP可单独关闭。
        include_reference = RUN_CETSP and profile in ('pilot','formal','reference')
        all_methods = main_methods+(['CETSP-joint']+(['CETSP-fixed'] if CETSP_FIXED_SET else []) if include_reference else [])
        design = {'target_counts':counts,'overlaps':OVERLAPS,'scenes_per_setting':scene_count,
                  'independent_scene_count':len(counts)*len(OVERLAPS)*scene_count,
                  'methods':all_methods,'repeats_per_method':{
                      method:repeats if method!='Original-Greedy' else 1 for method in all_methods},
                  'method_solve_limit_s':METHOD_SOLVE_LIMIT_S,
                  'api_seed_controlled':bool(API_SEED_FIELD),'primary_outcomes':PRIMARY_METRICS}
        design['planned_planner_calls'] = sum(
            len(OVERLAPS)*scene_count*(repeats if method!='Original-Greedy' else 1)
            for n in counts for method in all_methods if not method.startswith('CETSP') or n<=CETSP_MAX_N)
        save_json(run_dir/'experiment_design.json',design)
        print(f'独立场景 {design["independent_scene_count"]}；计划规划调用 {design["planned_planner_calls"]} 次',flush=True)
        print(f'{profile}: {len(counts)*len(OVERLAPS)*scene_count}个独立场景；随机规划每场景{repeats}次；输出{run_dir}',flush=True)
        completed_scenes = 0
        for n in counts:
            for overlap in OVERLAPS:
                for index in range(scene_count):
                    scene = load_scene(n,overlap,index)
                    folder = run_dir/'scenes'/scene['id']
                    save_json(folder/'scene.json',scene)
                    input_path = folder/'inputs.json'
                    try:
                        if input_path.exists():
                            stored = read_json(input_path)
                            if stored.get('scene_hash')!=scene['scene_hash'] or stored.get('config_hash')!=confighash:
                                raise RuntimeError('缓存输入与场景/配置不一致')
                            inputs = stored['inputs']
                            # JSON层键恢复，供穷尽参考和几何函数使用。
                            for target in inputs['single_pixel_models']:
                                target['pixel_layers'] = {float(z):tuple(r) for z,r in target['pixel_layers'].items()}
                        else:
                            inputs = build_scene_inputs(scene)
                            save_json(input_path,{'scene_hash':scene['scene_hash'],'config_hash':confighash,'inputs':inputs})
                    except Exception:
                        failure = {'status':'modeling_failed','stage':'scene_modeling','scene_id':scene['id'],
                                   'method':'scene_modeling','n':n,'overlap':overlap,'repeat':0,
                                   'error':'场景建模失败','traceback':traceback.format_exc()}
                        save_json(folder/'scene_failure.json',failure)
                        archive_failure_record(folder/'scene_failure.json',failure,scene=scene)
                        print(scene['id'],'建模失败，详见scene_failure.json',flush=True)
                        continue
                    (folder/'scene_failure.json').unlink(missing_ok=True)
                    for method in all_methods:
                        num_repeats = repeats if method in ('Full','No-grouping','Geometry-cost','OGSOA-GRO','CETSP-fixed','CETSP-joint') else 1
                        if method.startswith('CETSP') and n>CETSP_MAX_N:
                            continue
                        for repeat in range(num_repeats):
                            path = folder/'methods'/f'{method}_r{repeat:02d}.json'
                            if path.exists():
                                old = read_json(path)
                                if old.get('config_hash')!=confighash:
                                    raise RuntimeError('已有方法结果配置不同')
                                if (old['status']=='ok' and RESUME_SUCCESS) or (old['status']!='ok' and not RETRY_FAILED):
                                    continue
                            print(scene['id'],method,f'r{repeat}', '开始',flush=True)
                            result = run_method(method,scene,inputs,repeat,path,confighash)
                            print_method_result(result)
                    # 按场景增量保存索引，不每次重复bootstrap。
                    completed_scenes += 1
                    if completed_scenes % SUMMARY_EVERY_SCENES==0:
                        summarize(run_dir,with_statistics=False)
                    if PRINT_SCENE_SUMMARY:
                        print_scene_summary(folder)
        summarize(run_dir,with_statistics=True)
        print((run_dir/'结果概览.txt').read_text(encoding='utf-8'),flush=True)
        print('结果目录：',run_dir,flush=True)
        print('可直接用Excel打开：结果概览.csv；配对差值与95%CI见paired_effects_ci95.csv。',flush=True)


def bootstrap_pair(delta, groups, seed):
    import numpy as np
    values = np.asarray(delta,dtype=float)
    if not len(values):
        return None,None
    if len(values)==1 or any(groups.count(g)<2 for g in set(groups)):
        return None,None
    rng = np.random.default_rng(seed)
    strata = {}
    for i,g in enumerate(groups):
        strata.setdefault(g,[]).append(i)
    draws = np.zeros(BOOTSTRAP_REPEATS)
    # 分层保留各N×重叠设置的场景数；同一场景内方法保持配对。
    for indices in strata.values():
        v = values[indices]
        sampled = rng.integers(0,len(v),size=(BOOTSTRAP_REPEATS,len(v)))
        draws += v[sampled].sum(axis=1)
    draws /= len(values)
    return [float(x) for x in np.quantile(draws,[0.025,0.975])]


PRIMARY_METRICS = ['viewpoint_count', 'predicted_execution_s']


def comparison_scopes(records):
    ids = sorted({r['scene_id'] for r in records})
    result = [('all', ids)]
    result += [(f'N{n}', sorted({r['scene_id'] for r in records if r['n']==n}))
               for n in sorted({r['n'] for r in records})]
    result += [(f'overlap_{o}', sorted({r['scene_id'] for r in records if r['overlap']==o}))
               for o in sorted({r['overlap'] for r in records})]
    result += [(f'N{n}_{o}', sorted({r['scene_id'] for r in records if r['n']==n and r['overlap']==o}))
               for n,o in sorted({(r['n'],r['overlap']) for r in records})]
    return result


def holm_adjust(rows, p_key, output_key):
    ordered = sorted((r for r in rows if r.get(p_key) is not None), key=lambda r:r[p_key])
    previous = 0.0
    for i,row in enumerate(ordered):
        previous = max(previous, min(1.0, (len(ordered)-i)*row[p_key]))
        row[output_key] = previous


def paired_statistics(scene_means, output, metric):
    """独立场景配对。正差值表示Full节省，精确符号检验允许非正态和并列。"""
    import numpy as np
    from scipy.stats import binomtest
    complete = [r for r in scene_means if r['complete'] and r.get(metric) is not None]
    by_method = {}
    for row in complete:
        by_method.setdefault(row['method'], {})[row['scene_id']] = row
    full_records = by_method.get('Full', {})
    rows = []
    for method,baseline_records in sorted(by_method.items()):
        if method=='Full':
            continue
        shared = sorted(set(baseline_records) & set(full_records))
        records = [baseline_records[sid] for sid in shared]
        for scope,keys in comparison_scopes(records):
            if not keys:
                continue
            baseline = np.asarray([baseline_records[sid][metric] for sid in keys], float)
            full = np.asarray([full_records[sid][metric] for sid in keys], float)
            delta = baseline-full
            strata = [(baseline_records[sid]['n'],baseline_records[sid]['overlap']) for sid in keys]
            low,high = bootstrap_pair(delta,strata,BASE_SEED)
            relative = np.full(len(keys),np.nan)
            np.divide(100*delta,baseline,out=relative,where=baseline>0)
            usable = np.isfinite(relative)
            relative_groups = [group for group,keep in zip(strata,usable) if keep]
            rlow,rhigh = bootstrap_pair(relative[usable],relative_groups,BASE_SEED)
            positive,negative = int(np.sum(delta>1e-9)),int(np.sum(delta < -1e-9))
            ties = len(keys)-positive-negative
            probability = (positive+0.5*ties)/len(keys)
            sd = float(np.std(delta,ddof=1)) if len(keys)>1 else None
            rows.append({
                'metric':metric,'comparison':f'{method} minus Full','baseline_method':method,'scope':scope,
                'independent_scene_count':len(keys),'mean_paired_difference':float(np.mean(delta)),
                'median_paired_difference':float(np.median(delta)),'paired_difference_sd':sd,
                'ci95_low':low,'ci95_high':high,
                'baseline_mean':float(np.mean(baseline)),'full_mean':float(np.mean(full)),
                'mean_scene_reduction_fraction':float(np.mean(relative[usable])/100) if np.any(usable) else None,
                'mean_scene_reduction_percent':float(np.mean(relative[usable])) if np.any(usable) else None,
                'reduction_percent_ci95_low':rlow,'reduction_percent_ci95_high':rhigh,
                'relative_effect_scene_count':int(np.sum(usable)),
                'full_better':positive,'tied':ties,'full_worse':negative,
                'probability_full_better_ties_half':probability,
                'paired_dz':float(np.mean(delta)/sd) if sd is not None and sd>1e-12 else None,
                'sign_test_p':float(binomtest(positive,positive+negative,0.5).pvalue) if positive+negative else 1.0,
                'test':'two-sided exact paired sign test; zero differences excluded',
                'ci_method':'95% scene-paired percentile bootstrap stratified by N and overlap',
                'ci_note':'' if low is not None else 'CI unavailable: fewer than two scenes in at least one retained stratum',
                'analysis_population':'pairwise complete successful scene means',
                'scope_role':'primary' if scope=='all' and metric in PRIMARY_METRICS else 'exploratory'
            })
    for scope in {r['scope'] for r in rows}:
        holm_adjust([r for r in rows if r['scope']==scope],'sign_test_p','holm_p')
    return rows


def friedman_permutation(values, seed, repeats):
    """方法标签在各独立场景内置换，保留场景区组和并列秩。"""
    import numpy as np
    from scipy.stats import rankdata, chi2
    matrix = np.asarray(values,float)
    n,k = matrix.shape
    ranks = rankdata(matrix,axis=1,method='average')
    centered = ranks-(k+1)/2
    denominator = float(np.sum(centered**2))
    if denominator<1e-12:
        return 0.0,1.0,1.0,0.0,np.mean(ranks,axis=0)
    rank_sums = centered.sum(axis=0)
    observed = float((k-1)*np.sum(rank_sums**2)/denominator)
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0,repeats,128):
        count = min(128,repeats-start)
        order = np.argsort(rng.random((count,n,k)),axis=2)
        permuted = np.take_along_axis(np.broadcast_to(centered,(count,n,k)),order,axis=2)
        statistics = (k-1)*np.sum(permuted.sum(axis=1)**2,axis=1)/denominator
        extreme += int(np.sum(statistics>=observed-1e-10))
    return observed,(extreme+1)/(repeats+1),float(chi2.sf(observed,k-1)),observed/(n*(k-1)),np.mean(ranks,axis=0)


def write_reviewer_analysis(run_dir, config, runs, means, aggregates):
    import numpy as np
    options = config.get('options',{})
    global BOOTSTRAP_REPEATS
    BOOTSTRAP_REPEATS = options.get('BOOTSTRAP_REPEATS',BOOTSTRAP_REPEATS)
    effects = []
    for metric in PRIMARY_METRICS+['planning_wall_s','total_predicted_task_s']:
        effects.extend(paired_statistics(means,run_dir,metric))
    # 主检验族覆盖两个主要指标及所有预设Full对比，整体校正。
    primary = [r for r in effects if r['scope_role']=='primary']
    holm_adjust(primary,'sign_test_p','primary_family_holm_p')
    for scope in {r['scope'] for r in effects if r['scope']!='all'}:
        holm_adjust([r for r in effects if r['scope']==scope and r['metric'] in PRIMARY_METRICS],
                    'sign_test_p','exploratory_family_holm_p')
    emit_csv(run_dir/'paired_effects_ci95.csv',effects)
    emit_csv(run_dir/'paper_paired_effects.csv',primary)
    paired_rows = []
    for metric in PRIMARY_METRICS:
        table = {(r['scene_id'],r['method']):r for r in means if r['complete']}
        for row in means:
            full = table.get((row['scene_id'],'Full'))
            if row['method']=='Full' or not row['complete'] or full is None:
                continue
            baseline = row[metric]
            difference = baseline-full[metric]
            paired_rows.append({'scene_id':row['scene_id'],'n':row['n'],'overlap':row['overlap'],
                                'metric':metric,'baseline_method':row['method'],
                                'baseline_scene_mean':baseline,'full_scene_mean':full[metric],
                                'paired_difference':difference,
                                'reduction_percent':100*difference/baseline if baseline>0 else None})
    emit_csv(run_dir/'scene_paired_differences.csv',paired_rows)

    main_methods = options.get('METHODS',METHODS)
    table = {(r['scene_id'],r['method']):r for r in means if r['complete']}
    tests,ranks_rows = [],[]
    if len(main_methods)>=3:
        for scope,ids in comparison_scopes(means):
            shared = [sid for sid in ids if all((sid,m) in table for m in main_methods)]
            if len(shared)<2:
                continue
            for metric in PRIMARY_METRICS:
                matrix = [[table[(sid,m)][metric] for m in main_methods] for sid in shared]
                stat,p,approx,w,ranks = friedman_permutation(
                    matrix,BASE_SEED,options.get('FRIEDMAN_PERMUTATIONS',FRIEDMAN_PERMUTATIONS))
                tests.append({'metric':metric,'scope':scope,'independent_scene_count':len(shared),
                              'method_count':len(main_methods),'methods':main_methods,
                              'statistic':stat,'permutation_p':p,'chi_square_approx_p':approx,
                              'kendall_W':w,'permutations':options.get('FRIEDMAN_PERMUTATIONS',FRIEDMAN_PERMUTATIONS),
                              'scope_role':'primary' if scope=='all' else 'exploratory',
                              'analysis_population':'complete common scenes across main methods'})
                for method,rank in zip(main_methods,ranks):
                    ranks_rows.append({'metric':metric,'scope':scope,'method':method,
                                       'mean_rank_lower_is_better':float(rank),
                                       'independent_scene_count':len(shared)})
    for scope in {r['scope'] for r in tests}:
        holm_adjust([r for r in tests if r['scope']==scope],'permutation_p','holm_p')
    emit_csv(run_dir/'friedman_tests.csv',tests)
    emit_csv(run_dir/'method_mean_ranks.csv',ranks_rows)
    save_json(run_dir/'friedman.json',{'tests':tests,'method_ranks':ranks_rows})

    planned_methods = main_methods[:]
    if options.get('RUN_CETSP') and config.get('profile') in ('pilot','formal','reference'):
        planned_methods += ['CETSP-joint']+(['CETSP-fixed'] if options.get('CETSP_FIXED_SET') else [])
    if config.get('profile')=='reference':
        planned_methods = ['Full']+['CETSP-joint']+(['CETSP-fixed'] if options.get('CETSP_FIXED_SET') else [])
    planned_methods = list(dict.fromkeys(planned_methods))
    availability = []
    for n in options.get('TARGET_COUNTS',[]):
        for overlap in options.get('OVERLAPS',[]):
            for method in planned_methods:
                if method.startswith('CETSP') and n>options.get('CETSP_MAX_N',0):
                    continue
                selected = [r for r in runs if (r['n'],r['overlap'],r['method'])==(n,overlap,method)]
                selected_means = [r for r in means if (r['n'],r['overlap'],r['method'])==(n,overlap,method)]
                expected_repeats = options.get('PLANNER_REPEATS',1) if method in ('Full','No-grouping','Geometry-cost','OGSOA-GRO','CETSP-fixed','CETSP-joint') else 1
                planned_scenes = options.get('SCENES_PER_SETTING',1)
                valid = sum(r['status']=='ok' for r in selected)
                availability.append({'n':n,'overlap':overlap,'method':method,
                    'planned_independent_scenes':planned_scenes,'planned_repeats_per_scene':expected_repeats,
                    'planned_runs':planned_scenes*expected_repeats,'recorded_runs':len(selected),'valid_runs':valid,
                    'valid_fraction_of_planned_runs':valid/(planned_scenes*expected_repeats),
                    'timeout_runs':sum(r['status']=='timeout' for r in selected),
                    'invalid_coverage_runs':sum(r['status']=='invalid_coverage' for r in selected),
                    'failed_or_no_solution_runs':sum(r['status'] not in ('ok','timeout','invalid_coverage','started') for r in selected),
                    'complete_independent_scenes':sum(r['complete'] for r in selected_means),
                    'excluded_or_unfinished_scenes':planned_scenes-sum(r['complete'] for r in selected_means),
                    'optimal_cetsp_runs':sum(r.get('proven_optimal') is True for r in selected),
                    'strict_full_coverage_runs':sum(r.get('strict_coverage_rate')==1 for r in selected)})
    emit_csv(run_dir/'availability_and_failures.csv',availability)
    emit_csv(run_dir/'paper_mean_sd.csv',aggregates)
    def fmt(value):
        return '--' if value is None else f'{value:.3f}'
    paper_lines = [
        '# PTZ comparison and ablation results','',
        'All differences are baseline minus Full. Positive values favor PTZ-NOVA.',
        'Scene means average the scheduled successful repeats. All scheduled repeats must succeed for a scene-method record to enter inference.',
        'Means and SD describe independent scene means. Confidence intervals are unadjusted 95% paired percentile bootstrap intervals.',
        'Overall paired effects average the retained scenes, with bootstrap resampling within target-count and overlap strata.',
        'Primary p values use exact two-sided sign tests, with Holm adjustment across the two primary outcomes and all Full contrasts.',
        'Friedman tests use within-scene method-label permutations and Kendall W. N-specific and overlap-specific tests are exploratory.',
        'Pairwise comparisons use their own complete scene pairs. Friedman uses common complete blocks across the main methods.',
        'Effects are conditional on successful complete scenes. Consult availability_and_failures.csv for all planned, failed and excluded observations.',
        'Simulation includes the initial leg, final return, command overhead and image acquisition. It evaluates modeled execution time.',
        'Planning wall time includes client worker startup and transport. Server planning time is separately reported in run_results.csv.',
        f'Bootstrap resamples: {BOOTSTRAP_REPEATS}. Friedman permutations: {options.get("FRIEDMAN_PERMUTATIONS",FRIEDMAN_PERMUTATIONS)}.',
        'Interface repetitions are repeated calls. Random seed control is '+str(bool(options.get('API_SEED_FIELD')))+'.',
        'Coverage tolerance is '+str(options.get('COVERAGE_PTZ_TOLERANCE'))+'. Strict coverage is also retained.',
        'CETSP optimality applies to the retained finite samples. Time-limited feasible solutions remain labeled with their optimality status.',
        'Method references: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.friedmanchisquare.html ; https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html ; https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html','',
        '| Outcome | Baseline | Paired scenes | Mean saving [95% CI] | Mean saving % [95% CI] | Holm p |',
        '|---|---|---:|---|---|---|']
    latex = [r'\begin{tabular}{llrlll}',r'\hline',
             r'Outcome & Baseline & Scenes & Saving [95\% CI] & Reduction (\%) & Holm $p$ \\',r'\hline']
    for r in primary:
        absolute = f'{fmt(r["mean_paired_difference"])} [{fmt(r["ci95_low"])}, {fmt(r["ci95_high"])}]'
        relative = f'{fmt(r["mean_scene_reduction_percent"])} [{fmt(r["reduction_percent_ci95_low"])}, {fmt(r["reduction_percent_ci95_high"])}]'
        label = 'Views' if r['metric']=='viewpoint_count' else 'Execution (s)'
        paper_lines.append(f'| {label} | {r["baseline_method"]} | {r["independent_scene_count"]} | {absolute} | {relative} | {r["primary_family_holm_p"]:.4g} |')
        latex.append(f'{label} & {r["baseline_method"]} & {r["independent_scene_count"]} & {absolute} & {relative} & {r["primary_family_holm_p"]:.4g} '+r'\\')
    latex += [r'\hline',r'\end{tabular}']
    (run_dir/'paper_paired_effects.tex').write_text('\n'.join(latex),encoding='utf-8')
    (run_dir/'paper_results.md').write_text('\n'.join(paper_lines),encoding='utf-8')
    notes = ['统计核查说明',
        f'独立实验单位是一个生成场景，接口算法与CETSP在同一场景的{options.get("PLANNER_REPEATS",1)}次运行属于重复测量。',
        '先取每场景各方法的重复均值，再做场景间配对。重复未全部成功的场景方法记录不进入主要推断。',
        '配对差值=对比方法-Full，正值表示Full更优。视点差以个计，执行时间差以秒计。',
        '相对降幅先在每个场景计算，再取场景平均，并给出95%CI。',
        '总体结果按保留场景等权平均；缺失不平衡时须结合各设置的可用场景数解释。',
        '总体两个主要指标的全部Full比较一起做Holm校正。置信区间为逐项95%区间，未做同时置信区间校正。',
        '符号检验检验非零配对差值的方向概率，均值差及其CI另用于描述改善幅度。',
        'Friedman置换检验采用相同场景作区组，Kendall W报告总体方法效应；细分结果作为探索性分析。',
        'paper_paired_effects.csv及tex用于论文表格，paper_results.md便于直接查看。',
        'availability_and_failures.csv汇总计划次数、有效次数、超时、覆盖失败、场景排除和CETSP最优性。',
        'mean_sd_*.png/pdf为独立场景均值±SD，paired_effects_ci95.png/pdf为配对均值差及95%CI。',
        'effect_by_n_*.png/pdf为每个目标规模的配对差值和95%CI。',
        '规划墙钟时间含子进程与网络开销，server_planning_s和solver_s为各自报告的求解器时间。',
        f'覆盖容差为{options.get("COVERAGE_PTZ_TOLERANCE")}，严格覆盖率同时导出。']
    (run_dir/'统计核查说明.txt').write_text('\n'.join(notes),encoding='utf-8')
    make_paper_figures(run_dir,aggregates,effects,planned_methods)
    return effects


def make_paper_figures(run_dir,aggregates,effects,methods):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        (run_dir/'figures_unavailable.txt').write_text('Install matplotlib and rerun MODE=statistics to generate figures.',encoding='utf-8')
        return
    labels = {'Full':'PTZ-NOVA','No-grouping':'No grouping','Geometry-cost':'Geometry cost',
              'OGSOA-GRO':'OGSOA-GRO','Original-Greedy':'Original Greedy',
              'CETSP-fixed':'CETSP fixed','CETSP-joint':'CETSP joint'}
    colors = dict(zip(methods,plt.get_cmap('tab10').colors))
    def save(fig,name):
        fig.tight_layout()
        for suffix in ('png','pdf'):
            fig.savefig(run_dir/f'{name}.{suffix}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    for metric,ylabel in [('viewpoint_count','Capture viewpoints'),
                          ('predicted_execution_s','Predicted execution time (s)')]:
        fig,axes = plt.subplots(1,3,figsize=(14,4))
        for ax,overlap in zip(axes,['low','medium','high']):
            for method in methods:
                rows = sorted([r for r in aggregates if r['method']==method and r['overlap']==overlap
                               and r.get(metric+'_mean') is not None],key=lambda r:r['n'])
                if not rows:
                    continue
                ax.plot([r['n'] for r in rows],[r[metric+'_mean'] for r in rows],
                        marker='o',markersize=3,color=colors[method],label=labels.get(method,method))
                valid = [r for r in rows if r.get(metric+'_sd') is not None]
                ax.errorbar([r['n'] for r in valid],[r[metric+'_mean'] for r in valid],
                            yerr=[r[metric+'_sd'] for r in valid],fmt='none',capsize=2,color=colors[method])
            ax.set(title=overlap+' overlap',xlabel='Target count',ylabel=ylabel)
            ax.grid(alpha=0.2)
        axes[-1].legend(fontsize=8)
        save(fig,'mean_sd_'+metric)
        fig,ax = plt.subplots(figsize=(8,4.5))
        for method in methods:
            rows = [r for r in effects if r['metric']==metric and r['baseline_method']==method
                    and r['scope'].startswith('N') and '_' not in r['scope'] and r['ci95_low'] is not None]
            rows.sort(key=lambda r:int(r['scope'][1:]))
            if not rows:
                continue
            x = [int(r['scope'][1:]) for r in rows]
            y = [r['mean_paired_difference'] for r in rows]
            ax.plot(x,y,marker='o',color=colors[method],label=labels.get(method,method))
            ax.vlines(x,[r['ci95_low'] for r in rows],[r['ci95_high'] for r in rows],color=colors[method],alpha=0.6)
        ax.axhline(0,color='gray',linestyle='--')
        ax.set(xlabel='Target count',ylabel='Baseline minus PTZ-NOVA ('+('views' if metric=='viewpoint_count' else 's')+')')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        save(fig,'effect_by_n_'+metric)
    fig,axes = plt.subplots(1,2,figsize=(13,4.5))
    for ax,metric,unit in zip(axes,PRIMARY_METRICS,['views','s']):
        rows = [r for r in effects if r['scope']=='all' and r['metric']==metric and r['ci95_low'] is not None]
        for i,r in enumerate(rows):
            ax.plot([r['ci95_low'],r['ci95_high']],[i,i],color=colors[r['baseline_method']])
            ax.plot(r['mean_paired_difference'],i,'o',color=colors[r['baseline_method']])
        ax.set_yticks(range(len(rows)),[labels.get(r['baseline_method'],r['baseline_method']) for r in rows])
        ax.axvline(0,color='gray',linestyle='--')
        ax.set_xlabel('Baseline minus PTZ-NOVA ('+unit+'), 95% CI')
    save(fig,'paired_effects_ci95')


def _summarize_local(run_dir,with_statistics=True):
    with output_lock(Path(run_dir)/'.summary.lock'):
        return _summarize_unlocked(run_dir,with_statistics)


def _summarize_unlocked(run_dir,with_statistics=True):
    run_dir = Path(run_dir)
    config = read_json(run_dir/'config.json') if (run_dir/'config.json').exists() else {}
    profile = config.get('profile','pilot')
    options = config.get('options',{})
    repetitions = options.get('PLANNER_REPEATS',1)
    rows = []
    for path in sorted((run_dir/'scenes').glob('*/methods/*_r*.json')):
        if not is_method_result_file(path):
            continue
        r = read_json(path)
        if AUTO_RECORD_FAILURES and r.get('status') not in ('ok','started') and not r.get('failure_archive'):
            archive_failure_record(path,r)
        sim = r.get('simulation',{})
        validation = r.get('validation',{})
        info = r.get('planner_info',{})
        rows.append({'scene_id':r['scene_id'],'n':r['n'],'overlap':r['overlap'],
                     'scene_index':r['scene_index'],'method':r['method'],'repeat':r['repeat'],
                     'status':r['status'],'failure_codes':r.get('failure_codes'),
                     'failure_archive':r.get('failure_archive'),'viewpoint_count':sim.get('viewpoint_count'),
                     'predicted_execution_s':sim.get('predicted_execution_s'),
                     'predicted_return_s':sim.get('return_s'),
                     'solve_limit_s':r.get('solve_limit_s'),
                     'motion_focus_s':sim.get('motion_focus_s'),'command_s':sim.get('command_s'),
                     'acquisition_s':sim.get('acquisition_s'),'coverage_rate':validation.get('coverage_rate'),
                     'strict_coverage_rate':validation.get('strict_coverage_rate'),
                     'tolerance_accepted_targets':validation.get('tolerance_accepted_targets'),
                     'modeling_s':r.get('modeling_s'),'planning_wall_s':r.get('planning_wall_s'),
                     'server_planning_s':info.get('server_planning_s'),'api_roundtrip_s':info.get('api_roundtrip_s'),
                     'total_predicted_task_s':r.get('total_predicted_task_s'),
                     'proven_optimal':info.get('proven_optimal'),'solver_status':info.get('solver_status'),
                     'mip_gap':info.get('mip_gap'),
                     'lower_bound_s':info.get('lower_bound_s'),'solver_s':info.get('solver_s'),
                     'milp_model_build_s':info.get('model_build_s'),
                     'worker_transport_and_startup_s':info.get('worker_transport_and_startup_s'),
                     'error':r.get('error'), 'result_file':str(path)})
    emit_csv(run_dir/'run_results.csv',rows)
    metrics = ['viewpoint_count','predicted_execution_s','modeling_s','planning_wall_s','coverage_rate','total_predicted_task_s',
               'strict_coverage_rate','server_planning_s','api_roundtrip_s','solver_s']
    groups = {}
    for row in rows:
        groups.setdefault((row['scene_id'],row['method']),[]).append(row)
    means = []
    for (sid,method),members in sorted(groups.items()):
        good = [r for r in members if r['status']=='ok']
        expected = repetitions if method in ('Full','No-grouping','Geometry-cost','OGSOA-GRO','CETSP-fixed','CETSP-joint') else 1
        item = {'scene_id':sid,'method':method,'n':members[0]['n'],'overlap':members[0]['overlap'],
                'expected_repeats':expected,'successful_repeats':len(good),
                'complete':len(good)==expected and {r['repeat'] for r in good}==set(range(expected))}
        for metric in metrics:
            values = [float(r[metric]) for r in good if r[metric] is not None]
            item[metric] = sum(values)/len(values) if values else None
            item[metric+'_within_scene_sd'] = math.sqrt(
                sum((v-item[metric])**2 for v in values)/(len(values)-1)) if len(values)>1 else None
            item[metric+'_observed_repeats'] = len(values)
        means.append(item)
    emit_csv(run_dir/'scene_means.csv',means)
    aggregates = []
    keys = sorted({(r['n'],r['overlap'],r['method']) for r in means})
    for n,o,m in keys:
        selected = [r for r in means if r['complete'] and (r['n'],r['overlap'],r['method'])==(n,o,m)]
        row = {'n':n,'overlap':o,'method':m,'complete_scene_count':len(selected)}
        for metric in metrics:
            values = [r[metric] for r in selected if r[metric] is not None]
            avg = sum(values)/len(values) if values else None
            row[metric+'_mean'] = avg
            row[metric+'_sd'] = math.sqrt(sum((v-avg)**2 for v in values)/(len(values)-1)) if len(values)>1 else None
        aggregates.append(row)
    emit_csv(run_dir/'aggregate_mean_sd.csv',aggregates)
    write_quick_summary(run_dir,rows,means,aggregates,config)
    save_json(run_dir/'status_summary.json',{'created_at':timestamp(),'attempted_runs':len(rows),
              'statuses':{s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},
              'independent_scenes_attempted':len({r['scene_id'] for r in rows}),
              'complete_scene_method_pairs':sum(r['complete'] for r in means),
              'planned_independent_scenes':len(options.get('TARGET_COUNTS',[]))*len(options.get('OVERLAPS',[]))*options.get('SCENES_PER_SETTING',1),
              'modeling_failed_scenes':len(list((run_dir/'scenes').glob('*/scene_failure.json'))),
              'statistics_rule':'average repeats within scene; use only complete scene-method records in paired inference',
              'sd_rule':'sample SD across independent scene means; no error bar when n=1'})
    if not with_statistics:
        return
    write_reviewer_analysis(run_dir,config,rows,means,aggregates)


def _read_fov_from_camera_local():
    """仅读取设备，不下发运动/对焦/抓拍命令。不自动改变仿真起始PTZ。"""
    global VIEW_FOV
    if not READ_CAMERA_FOV:
        values = {key:float(VIEW_FOV[key]) for key in ('x','y')}
        if any(not math.isfinite(v) or not 0<v<180 for v in values.values()):
            raise ValueError('手动视场角必须为0至180度之间的有限数')
        VIEW_FOV = values
        return {'source':'manual','fov':values}
    sys.path.insert(0,str(PROJECT_ROOT))
    from device_driver.new_device_instance import get_device
    from camera_contol import get_camera_info
    device = get_device()
    before = camera_position(get_camera_info,device)
    raw = get_camera_info.getGisInfo(device)
    after = camera_position(get_camera_info,device)
    if not isinstance(raw,dict) or 'x' not in raw or 'y' not in raw:
        raise ValueError(f'相机视场角返回格式无效：{raw!r}，要求包含x/y，单位为度')
    values = {key:float(raw[key]) for key in ('x','y')}
    if any(not math.isfinite(v) or not 0<v<180 for v in values.values()):
        raise ValueError(f'相机返回非法视场角：{values}；停止实验，不使用旧值回退')
    if abs(after[2]-before[2])>CAMERA_FOV_ZOOM_TOLERANCE+1e-9:
        raise RuntimeError('读取视场角期间相机变焦发生变化，请待相机停止后重新运行')
    if abs(after[2]-SNAPSHOT_ZOOM)>CAMERA_FOV_ZOOM_TOLERANCE+1e-9:
        raise RuntimeError(f'相机当前Zoom={after[2]:.3f}，仿真广域图设定SNAPSHOT_ZOOM={SNAPSHOT_ZOOM:.3f}。'
                           '请先手动将相机调至该变焦再运行，避免将不同变焦的视场角混用于建模；程序不会自动转动相机。')
    VIEW_FOV = values
    context = {'source':'camera.getGisInfo','fov':values,'raw_response':plain(raw),
               'ptz_before':before,'ptz_after':after,'configured_snapshot_zoom':SNAPSHOT_ZOOM,
               'configured_start_ptz':START_PTZ,'read_at':timestamp(),
               'note':'camera queried only; simulation start unchanged; no movement/capture performed'}
    print(f'从相机读取视场角：水平{values["x"]:.6f}°，垂直{values["y"]:.6f}°；读取时PTZ={after}',flush=True)
    return context


def initialize_camera():
    sys.path.insert(0,str(PROJECT_ROOT))
    from device_driver.new_device_instance import get_device
    from camera_contol import get_camera_info,screenshot_sdk
    return get_device(),get_camera_info,screenshot_sdk


def camera_position(info,device):
    p = info.pos_sdk(device)
    if p is None or len(p)<3:
        raise RuntimeError('设备未返回有效PTZ，不允许继续执行')
    point = list(map(float,p[:3]))
    if not all(math.isfinite(value) for value in point):
        raise RuntimeError(f'设备返回非有限PTZ：{point}')
    return point


def reset_camera(device,info,start):
    if start[1]<CAMERA_START_TILT_MIN:
        raise ValueError('起点超出设备安全范围')
    info.gotopos_sdk_sync_e(device,start)
    return verify_camera_at_start(info,device,start)


def verify_camera_at_start(info,device,start):
    actual = camera_position(info,device)
    errors = [abs(((actual[0]-start[0]+180)%360)-180),abs(actual[1]-start[1]),abs(actual[2]-start[2])]
    if any(e>tol for e,tol in zip(errors,REPLAY_RESET_TOLERANCE)):
        raise RuntimeError(f'设备未复位到保存的起点：actual={actual}, requested={start}, errors={errors}')
    return actual


def camera_execution_times(log):
    """旧日志的 measured_execution_s 为墙钟；新版显式保存墙钟以便重复汇总。"""
    wall_s = log.get('measured_execution_wall_s',log.get('measured_execution_s'))
    if wall_s is None:
        return None,None
    cooldown_s = log.get('measured_capture_cooldown_s')
    if cooldown_s is None:
        if (log.get('capture_cooldown_target_s') or 0.0)>0:
            raise ValueError(f'回放记录缺少实际截图等待时长，无法换算路线用时：{log.get("source_result")}')
        cooldown_s = 0.0
    return wall_s,wall_s-cooldown_s


def run_camera_replay_attempt(device,info,snapshot,folder,start,log):
    folder.mkdir(parents=True,exist_ok=False)
    record_path = folder/'measurement.json'
    save_json(record_path,log)
    total_cooldown_s = 0.0
    try:
        log['stage'] = 'camera_reset'
        log['actual_start'] = reset_camera(device,info,start)
        t_task = time.perf_counter()
        for step,point in enumerate(log['path']):
            log.update(active_step=step,target_ptz=point,stage='camera_positioning')
            t0 = time.perf_counter()
            info.gotopos_sdk_sync_e(device,point)
            t1 = time.perf_counter()
            log['stage'] = 'camera_focus'
            info.focus_sdk(device,*REPLAY_FOCUS_ARGS)
            t2 = time.perf_counter()
            cooldown_s = 0.0
            if REPLAY_CAPTURE_COOLDOWN_S:
                log['stage'] = 'camera_cooldown'
                t_cooldown = time.perf_counter()
                time.sleep(REPLAY_CAPTURE_COOLDOWN_S)
                cooldown_s = time.perf_counter()-t_cooldown
                total_cooldown_s += cooldown_s
            log['stage'] = 'camera_acquisition'
            t_capture = time.perf_counter()
            capture = snapshot.screenshot_capture(device,str(folder),'shot',str(step))
            t3 = time.perf_counter()
            log['steps'].append({'step':step,'ptz':point,'positioning_call_s':t1-t0,
                                 'focus_call_s':t2-t1,'capture_cooldown_s':cooldown_s,
                                 'acquisition_call_s':t3-t_capture,
                                 'capture_file':capture.get('full_path') if isinstance(capture,dict) else None})
        log.update(active_step=None,target_ptz=start,stage='camera_return')
        t0 = time.perf_counter()
        info.gotopos_sdk_sync_e(device,start)
        t1 = time.perf_counter()
        info.focus_sdk(device,*REPLAY_FOCUS_ARGS)
        t2 = time.perf_counter()
        log['return_step'] = {'ptz':start,'capture':False,
                              'positioning_call_s':t1-t0,'focus_call_s':t2-t1}
        log['measured_return_s'] = t2-t0
        log['measured_execution_wall_s'] = t2-t_task
        log['stage'] = 'camera_return_verify'
        log['actual_final_ptz'] = verify_camera_at_start(info,device,start)
        log['status'] = 'ok'
    except (Exception,KeyboardInterrupt) as exc:
        log.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',
                   error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())

    # 图片核查在计时之外。即使路线提前失败，也保留已拍图片与可定位的缺图点。
    images = sorted(p.resolve() for p in folder.iterdir() if p.is_file()
                    and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff')
                    and p.stat().st_size>0)
    image_set = set(images)
    missing = []
    for shot in log['steps']:
        if shot['capture_file']:
            shot['image_saved'] = Path(shot['capture_file']).resolve() in image_set
            if not shot['image_saved']:
                missing.append(shot['step'])
    log.update(saved_images=[str(p) for p in images],saved_image_count=len(images),
               expected_images=len(log['path']),missing_capture_steps=missing,
               measured_capture_cooldown_s=total_cooldown_s)
    _,log['measured_execution_s'] = camera_execution_times(log)
    if log['status']=='ok':
        if missing or len(images)<log['expected_images']:
            log.update(status='failed',stage='camera_acquisition_check',
                       error=f'新增非空图片 {len(images)}/{log["expected_images"]}，已定位缺图点索引：{missing}')
            if missing:
                log.update(active_step=missing[0],target_ptz=log['path'][missing[0]])
        else:
            log['stage'] = 'complete'
    save_json(record_path,log)
    if log['status']!='ok':
        archive_failure_record(record_path,log)
    return camera_measurement_row(record_path,log)


def camera_measurement_row(path,log):
    fields = ('scene_id','method','n','overlap','planner_repeat','execution_repeat','order',
              'status','stage','error','active_step','target_ptz','expected_images','saved_image_count',
              'missing_capture_steps','predicted_execution_s',
              'capture_cooldown_target_s','measured_capture_cooldown_s','failure_archive')
    attempt = log.get('attempt',1)
    wall_s,execution_s = camera_execution_times(log)
    return {**{key:log.get(key) for key in fields},'attempt':attempt,
            'measured_execution_s':execution_s,'measured_execution_wall_s':wall_s,
            'recovered_on_retry':attempt>1 and log['status']=='ok','record_file':str(path)}


def latest_camera_attempts(attempts):
    latest = {}
    for row in sorted(attempts,key=lambda r:r['attempt']):
        key = row['scene_id'],row['method'],row['execution_repeat']
        if key not in latest or latest[key]['status']!='ok':
            latest[key] = row
    return latest


def read_camera_attempts(session_dir):
    paths = list(session_dir.glob('*/*/exec_*/measurement.json'))
    paths.extend(session_dir.glob('*/*/exec_*/retry_*/measurement.json'))
    attempts = [camera_measurement_row(path,read_json(path)) for path in paths]
    return sorted(attempts,key=lambda r:(r['attempt'],r['order'] if r['order'] is not None else -1))


def write_camera_measurements(session_dir,attempts):
    latest = latest_camera_attempts(attempts)
    rows = sorted(latest.values(),key=lambda r:r['order'] if r['order'] is not None else -1)
    emit_csv(session_dir/'measurements.csv',rows)
    emit_csv(session_dir/'measurement_attempts.csv',attempts)
    return rows


def create_camera_schedule(run_dir):
    tasks = []
    for path in sorted((run_dir/'scenes').glob('*/methods/*_r*.json')):
        if not is_method_result_file(path):
            continue
        result = read_json(path)
        if result['method'] not in REPLAY_METHODS or result['repeat']!=REPLAY_PLANNER_REPEAT:
            continue
        if result['n'] not in REPLAY_N_VALUES or result['scene_index'] not in REPLAY_SCENE_INDICES:
            continue
        if result['status']!='ok' and not REPLAY_INCLUDE_INVALID:
            continue
        if not result.get('execution_path'):
            continue
        if not result.get('simulation',{}).get('return_step'):
            raise ValueError(f'旧结果缺少闭环返程计时，请用新版脚本重新规划后再回放：{path}')
        tasks.append((path,result))
    if not tasks:
        raise RuntimeError('没有满足回放筛选条件的已保存有效路径')
    if len({(r['scene_id'],r['method']) for _,r in tasks})!=len(tasks):
        raise ValueError('同一场景、方法与规划重复对应多个结果文件，无法唯一确定回放路线')
    rng = random.Random(REPLAY_ORDER_SEED)
    jobs = [(r,path,result) for r in range(REPLAY_REPEATS) for path,result in tasks]
    # 每个场景×执行重复内方法随机化；保持场景分块，减少外界条件跨场景变化。
    blocks = {}
    for rep,path,result in jobs:
        blocks.setdefault((result['scene_id'],rep),[]).append((rep,path,result))
    ordered = []
    for key,block in sorted(blocks.items()):
        rng.shuffle(block);ordered.extend(block)
    session = dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = run_dir/'camera'/session
    route_hashes = {path:file_digest(path) for path,_ in tasks}
    save_json(out/'schedule.json',{'order_seed':REPLAY_ORDER_SEED,'focus_args':REPLAY_FOCUS_ARGS,
              'capture_cooldown_target_s':REPLAY_CAPTURE_COOLDOWN_S,'retry_rounds':REPLAY_RETRY_ROUNDS,
              'reset_tolerance':REPLAY_RESET_TOLERANCE,'start_tilt_min':CAMERA_START_TILT_MIN,
              'jobs':[{'execution_repeat':rep,'result_path':str(p),'source_hash':route_hashes[p],
                       'scene':r['scene_id'],'method':r['method']}
                      for rep,p,r in ordered],
              'protocol':'initial positioning outside timer; final return and focus included; no acquisition on return; '
                         'pre-capture cooldown retained in wall time and excluded from reported route time',
              'scope':'synthetic-scene route timing; not real synthetic-target imaging success',
              'warning':'SDK focus/snapshot timings are measured as calls; internal buffering and async disk writes depend on driver'})
    return out


def resolve_camera_session(run_dir):
    name = REPLAY_RESUME_SESSION
    if not name or name in ('.','..') or Path(name).name!=name:
        raise ValueError('REPLAY_RESUME_SESSION 请填写 camera 下的会话目录名')
    session = run_dir/'camera'/name
    if not (session/'schedule.json').is_file():
        raise FileNotFoundError(f'回放会话缺少 schedule.json：{session}')
    return session


def _replay_local():
    # 不初始化仿真utils，不调用规划API，保证回放的是原路径。
    if not math.isfinite(REPLAY_CAPTURE_COOLDOWN_S) or REPLAY_CAPTURE_COOLDOWN_S<0:
        raise ValueError('REPLAY_CAPTURE_COOLDOWN_S 必须是非负有限秒数')
    if type(REPLAY_RETRY_ROUNDS) is not int or REPLAY_RETRY_ROUNDS<0:
        raise ValueError('REPLAY_RETRY_ROUNDS 必须是非负整数')
    run_dir = resolve_saved_run()
    if not (run_dir/'config.json').is_file():
        raise FileNotFoundError('回放目录缺少config.json，请指定已有运行目录')
    if REPLAY_RESUME_SESSION is None:
        out = create_camera_schedule(run_dir)
        rounds = 1+REPLAY_RETRY_ROUNDS
    else:
        if REPLAY_RETRY_ROUNDS==0:
            raise ValueError('续测时 REPLAY_RETRY_ROUNDS 至少为 1')
        out = resolve_camera_session(run_dir)
        rounds = REPLAY_RETRY_ROUNDS
    with output_lock(out/'.replay.lock'):
        schedule = read_json(out/'schedule.json')
        protocol = {'capture_cooldown_target_s':REPLAY_CAPTURE_COOLDOWN_S,'focus_args':list(REPLAY_FOCUS_ARGS),
                    'reset_tolerance':list(REPLAY_RESET_TOLERANCE),'start_tilt_min':CAMERA_START_TILT_MIN}
        for key,value in protocol.items():
            original = schedule.get(key,0.0 if key=='capture_cooldown_target_s' else value)
            if value!=original:
                raise ValueError(f'续测参数 {key} 与原会话不一致：原值 {original}，当前值 {value}')
        return execute_camera_schedule(out,schedule['jobs'],rounds)


def execute_camera_schedule(out,jobs,rounds):
    attempts = read_camera_attempts(out)
    latest = latest_camera_attempts(attempts)
    job_keys = [(job['scene'],job['method'],job['execution_repeat']) for job in jobs]
    if len(set(job_keys))!=len(job_keys) or latest.keys()-set(job_keys):
        raise ValueError('回放会话的任务编号重复，或有测量记录无法匹配原计划')
    pending = []
    for order,(job,key) in enumerate(zip(jobs,job_keys)):
        previous = latest.get(key)
        if previous and previous['status']=='ok':
            continue
        rep = job['execution_repeat']
        path = Path(job['result_path'])
        source_hash = file_digest(path)
        expected_hash = job.get('source_hash')
        if previous:
            previous_hash = read_json(previous['record_file']).get('source_hash')
            if previous_hash and previous_hash!=source_hash:
                raise ValueError(f'续测路线文件与原测量时不同：{path}')
        if expected_hash and expected_hash!=source_hash:
            raise ValueError(f'回放路线文件与原计划不一致：{path}')
        result = read_json(path)
        if (result['scene_id'],result['method'])!=key[:2] or not result.get('execution_path'):
            raise ValueError(f'回放路线与原计划的场景或方法不匹配，或路径为空：{path}')
        next_attempt = previous['attempt']+1 if previous else 1
        pending.append((order,rep,path,result,source_hash,next_attempt))
    if not pending:
        print(f'会话内 {len(jobs)} 项任务均已成功，无需补测：{out}',flush=True)
        return str(out)

    print(f'回放会话已有 {len(jobs)-len(pending)}/{len(jobs)} 项成功，本次待测 {len(pending)} 项：{out}',flush=True)
    device,info,snapshot = initialize_camera()
    try:
        for round_number in range(1,rounds+1):
            if not pending:
                break
            print(f'本次回放第 {round_number} 轮，待执行 {len(pending)} 个任务',flush=True)
            failed = []
            for order,rep,path,result,source_hash,attempt in pending:
                base = out/result['scene_id']/result['method']/f'exec_{rep:02d}'
                folder = base if attempt==1 else base/f'retry_{attempt-1:02d}'
                # 断电等情况可能留下目录但尚未写入measurement.json，保留现场并使用新编号。
                while folder.exists():
                    attempt += 1
                    folder = base/f'retry_{attempt-1:02d}'
                log = {'method':result['method'],'scene_id':result['scene_id'],'n':result['n'],
                       'overlap':result['overlap'],'planner_repeat':result['repeat'],
                       'execution_repeat':rep,'order':order,'attempt':attempt,'source_result':str(path),
                       'source_hash':source_hash,'predicted_execution_s':result['simulation']['predicted_execution_s'],
                       'predicted_return_s':result['simulation']['return_s'],
                       'capture_cooldown_target_s':REPLAY_CAPTURE_COOLDOWN_S,
                       'focus_args':REPLAY_FOCUS_ARGS,'reset_tolerance':REPLAY_RESET_TOLERANCE,
                       'path':result['execution_path'],'status':'started','steps':[],'created_at':timestamp()}
                row = run_camera_replay_attempt(device,info,snapshot,folder,result['start_ptz'],log)
                attempts.append(row)
                write_camera_measurements(out,attempts)
                print('相机回放',result['scene_id'],result['method'],rep,
                      f'尝试 {attempt}',row['status'],row['error'] or '',flush=True)
                if row['status']=='interrupted':
                    raise KeyboardInterrupt
                if row['status']=='failed':
                    failed.append((order,rep,path,result,source_hash,attempt+1))
            pending = failed
    except KeyboardInterrupt:
        print('用户中断；已完成记录保留。',flush=True)
        raise
    print(f'相机回放结束，成功 {len(jobs)-len(pending)}/{len(jobs)}，'
          f'最终失败 {len(pending)}；结果目录：{out}',flush=True)
    return str(out)


def _summarize_camera_local(session_dir):
    session_dir = Path(session_dir)
    with output_lock(session_dir/'.replay.lock'):
        return _summarize_camera_unlocked(session_dir)


def _summarize_camera_unlocked(session_dir):
    attempts = read_camera_attempts(session_dir)
    rows = write_camera_measurements(session_dir,attempts)
    schedule = read_json(session_dir/'schedule.json')
    save_json(session_dir/'camera_replay_summary.json',{
        'route_time_definition':'measured_execution_s = measured_execution_wall_s - measured_capture_cooldown_s',
        'planned_jobs':len(schedule['jobs']),'attempts':len(attempts),
        'first_pass_failures':sum(r['attempt']==1 and r['status']=='failed' for r in attempts),
        'successful_jobs':sum(r['status']=='ok' for r in rows),
        'recovered_jobs':sum(r['recovered_on_retry'] for r in rows),
        'failed_jobs':sum(r['status']=='failed' for r in rows),
        'interrupted_or_started_jobs':sum(r['status'] in ('interrupted','started') for r in rows),
        'not_started_jobs':len(schedule['jobs'])-len(rows)})
    expected = {}
    for job in schedule['jobs']:
        expected.setdefault((job['scene'],job['method']),set()).add(job['execution_repeat'])
    means = []
    for (sid,method),repeats in sorted(expected.items()):
        good = [r for r in rows if r['scene_id']==sid and r['method']==method and r['status']=='ok']
        if not good:
            continue
        values = [r['measured_execution_s'] for r in good]
        means.append({'scene_id':sid,'method':method,'n':good[0]['n'],'overlap':good[0]['overlap'],
                      'complete':{r['execution_repeat'] for r in good}==repeats,
                      'execution_repeats':len(good),
                      'measured_execution_s':sum(values)/len(values),
                      'predicted_execution_s':good[0]['predicted_execution_s']})
    emit_csv(session_dir/'camera_scene_means.csv',means)
    effects = paired_statistics(means,session_dir,'measured_execution_s')
    emit_csv(session_dir/'camera_paired_effects_ci95.csv',effects)


def selftest():
    """不替代实测：测试真实函数的几何判定、计时和MILP约束；外部模型仅在本函数注入。"""
    global TRAVEL,TIME_FUNCTION_INCLUDED_CMD_S,TIME_FUNCTION_INCLUDED_ACQ_S,G,COVERAGE_PTZ_TOLERANCE
    checks = []
    old = TRAVEL,TIME_FUNCTION_INCLUDED_CMD_S,TIME_FUNCTION_INCLUDED_ACQ_S,G,COVERAGE_PTZ_TOLERANCE
    try:
        COVERAGE_PTZ_TOLERANCE = [0.1,0.1,0.1]
        TRAVEL = lambda a,b: math.dist(a,b)
        TIME_FUNCTION_INCLUDED_CMD_S = 0.0
        TIME_FUNCTION_INCLUDED_ACQ_S = 0.0
        assert score_path([])['predicted_execution_s']==0
        timed = score_path([[1,0,1],[2,0,1]])
        assert math.isclose(timed['predicted_execution_s'],
                            4+2*(COMMAND_CALLS_PER_CAPTURE*T_CMD_S+T_ACQ_S)+COMMAND_CALLS_PER_RETURN*T_CMD_S)
        assert timed['viewpoint_count']==2 and timed['return_step']['ptz']==START_PTZ
        assert not timed['return_step']['capture'] and timed['return_step']['acquisition_s']==0
        checks.append('empty path and per-capture constants')
        TIME_FUNCTION_INCLUDED_CMD_S = T_CMD_S
        TRAVEL = lambda a,b: math.dist(a,b)+T_CMD_S
        assert math.isclose(score_path([[1,0,1],[2,0,1]])['predicted_execution_s'],timed['predicted_execution_s'])
        checks.append('command overhead not double counted')
        assert quantize([-18.1,-5.0,13.2])==[341.9,-5.0,13.2]
        assert quantize([359.96,0,1])==[0.0,0.0,1.0]
        assert quantize([720,0,1])==[0.0,0.0,1.0]
        for bad in ([0,-5.1,1],[0,0,23.1]):
            try:
                quantize(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('Tilt/Zoom非法值不应被Pan归一化放行')
        assert math.isclose(move_focus([359,0,1],[1,0,1]),move_focus([0,0,1],[2,0,1]))
        assert math.isclose(move_focus([0,0,1],[-18.1,0,1]),move_focus([0,0,1],[341.9,0,1]))
        crossing = {'name':'cross','cross_sections':[[1,[[-2,-1],[2,-1],[2,1],[-2,1]]]]}
        assert inside([359,0,1],crossing) and inside([-1,0,1],crossing)
        assert inside([1,0,1],crossing) and not inside([180,0,1],crossing)
        checks.append('negative/multiple-turn Pan normalization, rounded 360 boundary, shortest-arc timing and zero-crossing coverage')
        TRAVEL = lambda a,b: math.dist(a,b)
        TIME_FUNCTION_INCLUDED_CMD_S = 0.0
        target = {'name':'A','members':['A'],'cross_sections':[[1,[[0,0],[2,0],[2,2],[0,2]]],
                                                               [2,[[0,0],[2,0],[2,2],[0,2]]]]}
        assert inside([1,1,1],target) and inside([1,1,1.5],target)
        assert not inside([3,1,1.5],target) and not inside([1,1,3],target)
        assert in_polygon((1,0),[(0,0),(2,0)]) and not in_polygon((1,1),[(0,0),(2,0)])
        assert in_polygon((1,1),[(1,1)])
        checks.append('point/line/polygon and interpolated sections')
        assert not inside_strict([2.09,1,1],target) and inside([2.09,1,1],target)
        assert not inside([2.11,1,1],target)
        assert inside([1,1,2.09],target) and not inside([1,1,2.11],target)
        assert inside([2.09,2.09,2.09],target)
        slope = {'name':'slope','cross_sections':[[1,[[0,0]]],[2,[[1,0]]]]}
        assert inside([.65,0,1.5],slope) and not inside([.75,0,1.5],slope)
        checked = validate_route([[2.09,1,1]],[target],[target])
        assert checked['valid'] and checked['strict_coverage_rate']==0
        checks.append('0.1 per-axis PTZ tolerance, sloped volumes and separate strict coverage')

        b = dict(target,name='B',members=['B'])
        one = validate_route([[1,1,1]],[target,b],[target,b],True)
        two = validate_route([[1,1,1],[1,1,1]],[target,b],[target,b],True)
        assert not one['valid'] and two['valid']
        checks.append('independent captures cannot silently merge at shared state')
        serial = model_item_to_planner_target({'pt_layers':{1:[[10,20,1],[12,22,1]],2:[[11,21,2],[13,23,2]]}})
        assert serial['centroid']==[11.5,21.5,1.5]
        checks.append('original static_cap serialization')

        tree = ast.parse(EMBEDDED_GEOMETRY_SOURCE)
        # 不导入缺失的变焦标定模块，仅测试无需标定的真实候选/覆盖函数。
        tree.body = [node for node in tree.body if not isinstance(node,ast.Try)]
        G = types.ModuleType('geometry_local_selftest')
        exec(compile(tree,'<geometry_selftest>','exec'),G.__dict__)
        fixture = [{'name':'T0','pixel_layers':{1.0:(0.,2.,0.,2.)}},
                   {'name':'T1','pixel_layers':{1.0:(1.,3.,0.,2.)}},
                   {'name':'T2','pixel_layers':{1.0:(10.,12.,0.,2.)}}]
        overlaps = G.generate_adaptive_overlap_models(fixture)
        selection = G.select_min_cover_groups({'targets':fixture,'overlaps':overlaps})
        assert selection['solution_size']==2
        assert set(itertools.chain.from_iterable(x['members'] for x in selection['solution']))=={'T0','T1','T2'}
        common,enumeration = exhaustive_common_regions(fixture)
        assert enumeration['enumeration_complete'] and len(common)==4
        checks.append('original overlap candidate generation, compact cover and common-region enumeration')

        samples = [{'point':[1,0,1],'covers':[0]}, {'point':[2,0,1],'covers':[1]},
                   {'point':[1.5,0,1],'covers':[0,1]}]
        route,info = solve_discrete_route(samples,2,False,limit=10)
        brute = min((score_path([samples[i]['point'] for i in perm])['predicted_execution_s'],perm)
                    for length in range(1,len(samples)+1)
                    for perm in itertools.permutations(range(len(samples)),length)
                    if set(itertools.chain.from_iterable(samples[i]['covers'] for i in perm))=={0,1})
        assert info['proven_optimal'] and math.isclose(score_path(route)['predicted_execution_s'],brute[0],abs_tol=1e-6)
        checks.append('joint MILP agrees with exhaustive route enumeration')
        fixed = [{'point':[1,0,1],'covers':[0]},{'point':[2,0,1],'covers':[0]},
                 {'point':[3,0,1],'covers':[1]},{'point':[4,0,1],'covers':[1]}]
        route,info = solve_discrete_route(fixed,2,True,limit=10)
        brute = min(score_path([fixed[i]['point'] for i in perm])['predicted_execution_s']
                    for perm in itertools.permutations(range(4),2)
                    if sorted(fixed[i]['covers'][0] for i in perm)==[0,1])
        assert len(route)==2 and info['proven_optimal'] and math.isclose(score_path(route)['predicted_execution_s'],brute,abs_tol=1e-6)
        checks.append('fixed-set MILP agrees with exhaustive selected-state/order enumeration')
        means = []
        for i in range(4):
            for method,value in [('Full',float(i+1)),('Baseline',float(i+3))]:
                means.append({'scene_id':f's{i}','method':method,'n':5,'overlap':'low',
                              'complete':True,'predicted_execution_s':value})
        effects = paired_statistics(means,Path('.'),'predicted_execution_s')
        overall = next(r for r in effects if r['scope']=='all')
        assert overall['mean_paired_difference']==2 and overall['ci95_low']==2 and overall['ci95_high']==2
        checks.append('paired differences and scene-bootstrap confidence interval')
    finally:
        TRAVEL,TIME_FUNCTION_INCLUDED_CMD_S,TIME_FUNCTION_INCLUDED_ACQ_S,G,COVERAGE_PTZ_TOLERANCE = old
    result = {'status':'passed','checks':checks,'at':timestamp(),
              'scope':'local constructed-input validation only; no actual planning API, calibrated time model or camera exercised'}
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result



def validate_scale():
    if type(SUMMARY_EVERY_SCENES) is not int or SUMMARY_EVERY_SCENES<1:
        raise ValueError('SUMMARY_EVERY_SCENES必须为正整数')
    if not math.isfinite(METHOD_SOLVE_LIMIT_S) or METHOD_SOLVE_LIMIT_S <= 0:
        raise ValueError('METHOD_SOLVE_LIMIT_S 必须为正数')
    if not isinstance(TARGET_COUNTS,(list,tuple)) or not TARGET_COUNTS:
        raise ValueError('TARGET_COUNTS必须是非空列表，例如[5,10]')
    if any(type(n) is not int or n<1 for n in TARGET_COUNTS) or len(set(TARGET_COUNTS))!=len(TARGET_COUNTS):
        raise ValueError('目标数量必须是互不重复的正整数')
    if len(COVERAGE_PTZ_TOLERANCE)!=3 or any(not math.isfinite(float(v)) or v<0 for v in COVERAGE_PTZ_TOLERANCE):
        raise ValueError('COVERAGE_PTZ_TOLERANCE必须为三个非负有限数')
    for name in ('SCENES_PER_SETTING','PLANNER_REPEATS'):
        if type(globals()[name]) is not int or globals()[name]<1:
            raise ValueError(name+'必须是正整数')
    if not OVERLAPS or len(set(OVERLAPS))!=len(OVERLAPS) or any(o not in ('low','medium','high') for o in OVERLAPS):
        raise ValueError('OVERLAPS只能含low/medium/high，且不得重复')


def automatic_run_directory(profile,config):
    if RESUME_RUN_DIRECTORY is not None:
        folder = Path(RESUME_RUN_DIRECTORY)
        if not (folder/'config.json').is_file():
            raise FileNotFoundError(f'续跑目录缺少 config.json：{folder}')
        return folder
    opts = config['options']
    counts = opts['TARGET_COUNTS']
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    label = f'N{min(counts)}-{max(counts)}_S{opts["SCENES_PER_SETTING"]}_R{opts["PLANNER_REPEATS"]}'
    folder = OUTPUT_ROOT/EXPERIMENT_ID/profile/f'{label}_{stamp}'
    try:
        folder.mkdir(parents=True,exist_ok=False)
    except FileExistsError:
        folder = folder.with_name(f'{label}_{uuid.uuid4().hex[:8]}_{stamp}')
        folder.mkdir(parents=True,exist_ok=False)
    return folder


def resolve_saved_run():
    if REPLAY_RUN_DIRECTORY is not None:
        return Path(REPLAY_RUN_DIRECTORY)
    pointer = OUTPUT_ROOT/EXPERIMENT_ID/'latest_run.json'
    if pointer.exists():
        path = Path(read_json(pointer)['run_directory'])
        if (path/'config.json').exists():
            return path
    # 兼容旧版没有latest_run指针的输出。
    old = OUTPUT_ROOT/EXPERIMENT_ID/'pilot'
    if (old/'config.json').exists():
        return old
    raise FileNotFoundError('没有找到上次运行目录；请先运行pilot/formal/reference，或填写REPLAY_RUN_DIRECTORY。')


def display_number(value,digits=3):
    return '-' if value is None else f'{float(value):.{digits}f}'


def print_method_result(result):
    sim = result.get('simulation',{})
    valid = result.get('validation',{})
    coverage = valid.get('coverage_rate')
    text = (f'  {result["status"]} | 视点={sim.get("viewpoint_count","-")} '
            f'| 模拟抓拍={display_number(sim.get("predicted_execution_s"))} s '
            f'| 规划={display_number(result.get("planning_wall_s"))} s '
            f'| 覆盖={display_number(100*coverage if coverage is not None else None,1)}%')
    if result.get('failure_codes'):
        text += ' | 原因='+','.join(result['failure_codes'])
    if result.get('failure_archive'):
        text += ' | 记录='+result['failure_archive']
    if result.get('error'):
        text += ' | '+result['error'].replace('\n',' ')[:180]
    print(text,flush=True)


def print_scene_summary(folder):
    print('\n场景汇总：'+Path(folder).name,flush=True)
    grouped = {}
    for path in sorted((Path(folder)/'methods').glob('*_r*.json')):
        if not is_method_result_file(path):
            continue
        row = read_json(path)
        grouped.setdefault(row['method'],[]).append(row)
    for method,items in grouped.items():
        good = [r for r in items if r['status']=='ok']
        prefix = f'  {method}: 有效{len(good)}/{len(items)}'
        if good:
            k = sum(r['simulation']['viewpoint_count'] for r in good)/len(good)
            t = sum(r['simulation']['predicted_execution_s'] for r in good)/len(good)
            prefix += f'，视点均值{k:.2f}，模拟抓拍均值{t:.3f} s'
        print(prefix,flush=True)
    print('',flush=True)


def write_quick_summary(run_dir,rows,scene_means,aggregates,config):
    """每次方法运行后刷新中文概览；正式推断仍要求场景内所有重复都成功。"""
    options = config.get('options',{})
    full = {r['scene_id']:r for r in scene_means if r['method']=='Full' and r['complete']}
    quick = []
    def mean_sd(row,key):
        avg,sd = row.get(key+'_mean'),row.get(key+'_sd')
        if avg is None:
            return '-'
        return f'{avg:.3f}' if sd is None else f'{avg:.3f} ± {sd:.3f}'
    for aggregate in aggregates:
        n,o,method = aggregate['n'],aggregate['overlap'],aggregate['method']
        runs = [r for r in rows if (r['n'],r['overlap'],r['method'])==(n,o,method)]
        completed = [r for r in scene_means if r['complete'] and (r['n'],r['overlap'],r['method'])==(n,o,method)]
        paired = [r for r in completed if r['scene_id'] in full]
        reductions = [(r['predicted_execution_s']-full[r['scene_id']]['predicted_execution_s'])/r['predicted_execution_s']*100
                      for r in paired if r['predicted_execution_s']>0]
        returned = [r['coverage_rate'] for r in runs if r['coverage_rate'] is not None]
        quick.append({'目标数':n,'重叠等级':o,'方法':method,
                      '完整场景数':len(completed),'计划场景数':options.get('SCENES_PER_SETTING'),
                      '已尝试运行数':len(runs),'有效运行数':sum(r['status']=='ok' for r in runs),
                      '覆盖不足运行数':sum(r['status']=='invalid_coverage' for r in runs),
                      '失败或无解运行数':sum(r['status'] not in ('ok','invalid_coverage','started') for r in runs),
                      'CETSP达到求解限制运行数':sum(r.get('solver_status')==1 for r in runs),
                      '视点数_均值±SD':mean_sd(aggregate,'viewpoint_count'),
                      '模拟抓拍时间_s_均值±SD':mean_sd(aggregate,'predicted_execution_s'),
                      '建模时间_s_均值±SD':mean_sd(aggregate,'modeling_s'),
                      '规划墙钟时间_s_均值±SD':mean_sd(aggregate,'planning_wall_s'),
                      '完整任务预测时间_s_均值±SD':mean_sd(aggregate,'total_predicted_task_s'),
                      '已返回路径平均模型覆盖率_%':100*sum(returned)/len(returned) if returned else None,
                      '覆盖验收容差_P_T_Z':options.get('COVERAGE_PTZ_TOLERANCE',[0,0,0]),
                      '严格覆盖率_%':100*sum(r['strict_coverage_rate'] for r in runs if r.get('strict_coverage_rate') is not None)/sum(r.get('strict_coverage_rate') is not None for r in runs)
                        if any(r.get('strict_coverage_rate') is not None for r in runs) else None,
                      '与Full配对场景数':len(paired),
                      'Full节省模拟时间_配对均值_%':sum(reductions)/len(reductions) if reductions else None})
    emit_csv(Path(run_dir)/'结果概览.csv',quick)
    expected = len(options.get('TARGET_COUNTS',[]))*len(options.get('OVERLAPS',[]))*options.get('SCENES_PER_SETTING',1)
    failures = list((Path(run_dir)/'scenes').glob('*/scene_failure.json'))
    lines = ['PTZ实验结果概览',f'更新时间：{timestamp()}',f'结果目录：{run_dir}',
             f'独立场景：已尝试{len({r["scene_id"] for r in rows})} / 计划{expected}；建模失败{len(failures)}',
             f'运行结果：有效{sum(r["status"]=="ok" for r in rows)} / 已尝试{len(rows)}',
             '统计：先取同一场景内算法重复均值，再计算独立场景间均值和样本SD。',
             '场景内重复未全部成功时，不进入完整场景统计；单场景不显示SD或95%CI。',
             '模拟时间已含命令与采集开销；覆盖率按配置的PTZ验收容差判断，严格覆盖率另列。','']
    for r in quick:
        lines.append(f'N={r["目标数"]} {r["重叠等级"]} | {r["方法"]} | 完整场景{r["完整场景数"]}/{r["计划场景数"]} '
                     f'| 视点 {r["视点数_均值±SD"]} | 抓拍 {r["模拟抓拍时间_s_均值±SD"]} s '
                     f'| 规划 {r["规划墙钟时间_s_均值±SD"]} s '
                     f'| 覆盖 {display_number(r["已返回路径平均模型覆盖率_%"],1)}% '
                     f'| 失败/无解 {r["失败或无解运行数"]} | 覆盖不足 {r["覆盖不足运行数"]}')
    lines += ['','更详细的数据：run_results.csv（逐次）、scene_means.csv（逐场景）、',
              'aggregate_mean_sd.csv（分设置汇总）、paired_effects_ci95.csv（配对差值与95%CI）。',
              'CETSP达到限制后若有有效可行解仍保留，但不标记为已证明最优。']
    target = Path(run_dir)/'结果概览.txt'
    temporary = target.with_name(target.name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.write_text('\n'.join(lines),encoding='utf-8')
    replace_output(temporary,target)


def worker_settings():
    keys = ['PROJECT_ROOT','OUTPUT_ROOT','EXPERIMENT_ID','READ_CAMERA_FOV','VIEW_FOV',
            'START_PTZ','SNAPSHOT_ZOOM','CAMERA_FOV_ZOOM_TOLERANCE','CETSP_MIP_REL_GAP',
            'REPLAY_RUN_DIRECTORY','REPLAY_RESUME_SESSION','REPLAY_METHODS','REPLAY_N_VALUES','REPLAY_SCENE_INDICES',
            'REPLAY_PLANNER_REPEAT','REPLAY_REPEATS','REPLAY_ORDER_SEED','REPLAY_INCLUDE_INVALID',
            'REPLAY_RESET_TOLERANCE','REPLAY_FOCUS_ARGS','REPLAY_CAPTURE_COOLDOWN_S','REPLAY_RETRY_ROUNDS',
            'CAMERA_START_TILT_MIN',
            'BOOTSTRAP_REPEATS','FRIEDMAN_PERMUTATIONS','BASE_SEED','ALPHA']
    return {key:str(globals()[key]) if isinstance(globals()[key],Path) else globals()[key] for key in keys}


def run_isolated_worker(kind,data=None,timeout=None,deadline=None):
    folder = OUTPUT_ROOT/EXPERIMENT_ID/'worker_logs'/(kind+'_'+uuid.uuid4().hex[:12])
    folder.mkdir(parents=True,exist_ok=True)
    request_path,response_path = folder/'request.json',folder/'response.json'
    log_path = folder/'worker.log'
    save_json(request_path,{'kind':kind,'settings':worker_settings(),'data':data or {}})
    interpreter = SCIPY_WORKER_PYTHON if kind in ('milp','statistics','camera_statistics') else CAMERA_WORKER_PYTHON
    if kind=='planner_api':
        interpreter = sys.executable
    if not Path(interpreter).is_file():
        raise FileNotFoundError('独立进程解释器不存在：'+str(interpreter))
    command = [str(interpreter),str(Path(__file__).resolve()),'--internal-ptz-worker',str(request_path),str(response_path)]
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUNBUFFERED'] = '1'
    # 不设置KMP_DUPLICATE_LIB_OK；也不删除任何运行库文件。
    t0 = time.perf_counter()
    print(f'独立进程 {kind} 启动；日志：{log_path}',flush=True)
    if deadline is not None:
        remaining_solve_time(deadline)
    with log_path.open('w',encoding='utf-8') as log:
        process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                                   cwd=str(PROJECT_ROOT))
        try:
            exit_code = process.wait(timeout=remaining_solve_time(deadline) if deadline is not None else timeout)
        except (subprocess.TimeoutExpired,TimeoutError) as exc:
            process.kill()
            process.wait()
            raise TimeoutError(f'{kind}独立进程超时；日志：{log_path}') from exc
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
            raise
    wall = time.perf_counter()-t0
    if exit_code!=0 or not response_path.exists():
        tail = log_path.read_text(encoding='utf-8',errors='replace')[-2500:]
        raise RuntimeError(f'{kind}独立进程退出码{exit_code}。日志：{log_path}\n{tail}\n'
                           '若仍有OMP Error #15，冲突发生在该独立环境内部；请配置干净的对应WORKER_PYTHON环境。')
    response = read_json(response_path)
    if response.get('status')!='ok':
        raise RuntimeError(f'{kind}进程失败，日志：{log_path}\n'+response.get('error','未知错误'))
    return response['result'],{'worker_wall_s':wall,'worker_log':str(log_path),'worker_python':str(interpreter)}


def solve_discrete_route(samples,requirement_count,exact_one=False,limit=METHOD_SOLVE_LIMIT_S,deadline=None):
    # 时间模型仅留在父进程，子进程不导入utils或设备/深度学习依赖。
    start = time.perf_counter()
    deadline = start+limit if deadline is None else min(deadline,start+limit)
    count = len(samples)
    sink = count+1
    arcs = [(0,j) for j in range(1,count+1)]
    arcs += [(i,j) for i in range(1,count+1) for j in range(1,count+1) if i!=j]
    arcs += [(i,sink) for i in range(1,count+1)]
    costs = []
    for i,j in arcs:
        remaining_solve_time(deadline)
        origin = START_PTZ if i==0 else samples[i-1]['point']
        costs.append(return_cost(origin) if j==sink else capture_cost(origin,samples[j-1]['point']))
    cost_s = time.perf_counter()-start
    result,worker_info = run_isolated_worker('milp',{'samples':samples,'requirement_count':requirement_count,
                            'exact_one':exact_one,'limit':limit,'edge_costs':costs,'deadline':deadline},
                            deadline=deadline)
    route,info = result['route'],result['info']
    info.update(worker_info,edge_cost_preparation_s=cost_s,
                worker_transport_and_startup_s=max(0.,worker_info['worker_wall_s']-info['model_build_s']-info['solver_s']))
    if route is not None and not math.isclose(score_path(route)['predicted_execution_s'],info['objective_s'],rel_tol=1e-6,abs_tol=1e-5):
        raise ValueError('独立MILP目标与父进程统一计时模型不一致')
    return route,info


def read_fov_from_camera():
    global VIEW_FOV
    if not READ_CAMERA_FOV:
        return _read_fov_from_camera_local()
    result,worker_info = run_isolated_worker('fov',timeout=WORKER_STARTUP_ALLOWANCE_S)
    VIEW_FOV = {key:float(result['fov'][key]) for key in ('x','y')}
    result.update(worker_info)
    print(f'相机视场角读取完成：{VIEW_FOV}，PTZ={result.get("ptz_after")}',flush=True)
    return result


def replay():
    # 相机SDK在子进程；SciPy统计在相机子进程退出后由父进程执行。
    result,worker_info = run_isolated_worker('replay',timeout=None)
    session = Path(result['session_directory'])
    worker_record = 'worker_info.json'
    if REPLAY_RESUME_SESSION is not None:
        worker_record = f'worker_info_{Path(worker_info["worker_log"]).parent.name}.json'
    save_json(session/worker_record,worker_info)
    summarize_camera(session)
    summary = read_json(session/'camera_replay_summary.json')
    print(f'真实设备测试结束：成功 {summary["successful_jobs"]}/{summary["planned_jobs"]}，'
          f'补测成功 {summary["recovered_jobs"]}，最终失败 {summary["failed_jobs"]}。{session}',flush=True)


def summarize(run_dir,with_statistics=True):
    if not with_statistics:
        return _summarize_local(run_dir,with_statistics=False)
    result,worker_info = run_isolated_worker('statistics',{'run_dir':str(Path(run_dir).resolve())})
    save_json(Path(run_dir)/'statistics_worker.json',worker_info)


def summarize_camera(session_dir):
    result,worker_info = run_isolated_worker('camera_statistics',{'session_dir':str(Path(session_dir).resolve())})
    save_json(Path(session_dir)/'statistics_worker.json',worker_info)


def internal_worker(request_path,response_path):
    try:
        request = read_json(request_path)
        for key,value in request['settings'].items():
            if key in ('PROJECT_ROOT','OUTPUT_ROOT'):
                value = Path(value)
            elif key=='REPLAY_RUN_DIRECTORY' and value is not None:
                value = Path(value)
            globals()[key] = value
        kind = request['kind']
        print('worker kind:',kind,'python:',sys.executable,flush=True)
        if kind=='milp':
            route,info = _solve_discrete_route_local(**request['data'])
            result = {'route':route,'info':info}
        elif kind=='planner_api':
            result = request_planner_api(**request['data'])
        elif kind=='statistics':
            _summarize_local(Path(request['data']['run_dir']),with_statistics=True)
            result = {'run_directory':request['data']['run_dir']}
        elif kind=='camera_statistics':
            _summarize_camera_local(Path(request['data']['session_dir']))
            result = {'session_directory':request['data']['session_dir']}
        elif kind=='fov':
            result = _read_fov_from_camera_local()
        elif kind=='replay':
            result = {'session_directory':_replay_local()}
        else:
            raise ValueError('未知独立进程任务')
        save_json(response_path,{'status':'ok','result':result})
    except Exception:
        error = traceback.format_exc()
        print(error,flush=True)
        save_json(response_path,{'status':'failed','error':error})
        raise


def is_method_result_file(path):
    return '_r' in Path(path).stem and Path(path).stem.rsplit('_r',1)[-1].isdigit()


def recover_coordinate_trace(result):
    path = result.get('execution_path',[])
    existing = result.get('coordinate_trace')
    if existing and len(existing)==len(path):
        return existing,'recorded_raw_indices'
    raw = (result.get('raw_api_response') or {}).get('coords')
    if not raw:
        return None,'原始接口坐标未保存，不能反推量化前值'
    indexed = [{'raw_index':i,'raw_ptz':list(map(float,p)),'normalized_ptz':normalize_ptz(p)} for i,p in enumerate(raw)]
    if API_RETURNS_CLOSED_TOUR and len(indexed)>1 and indexed[0]['normalized_ptz']==indexed[-1]['normalized_ptz']:
        indexed.pop()
    if len(indexed)!=len(path):
        return None,'原始点数和执行点数不同，无法可靠对齐'
    def equivalent(a,b):
        return (abs(((a[0]-b[0]+180)%360)-180)<1e-7 and abs(a[1]-b[1])<1e-7 and abs(a[2]-b[2])<1e-7)
    quantized = [quantize(item['normalized_ptz']) for item in indexed]
    rotations = [offset for offset in range(len(indexed))
                 if all(equivalent(quantized[(j+offset)%len(indexed)],p) for j,p in enumerate(path))]
    if not rotations:
        return None,'执行路径不等于原始路径的量化循环移位，拒绝猜测对应关系'
    if len(rotations)>1:
        return None,'多个循环移位都匹配，原始点对应关系有歧义；原始点另表导出'
    offset = rotations[0]
    trace = indexed[offset:]+indexed[:offset]
    return [dict(item,execution_ptz=list(point)) for item,point in zip(trace,path)],'unique_cyclic_rotation_recovered'


def signed_pan_difference(after,before):
    return ((float(after)-float(before)+180.0)%360.0)-180.0


def export_coordinate_tables(result_path,result,originals=None):
    result_path = Path(result_path)
    trace,alignment = recover_coordinate_trace(result)
    path = result.get('execution_path',[])
    raw = (result.get('raw_api_response') or {}).get('coords',[])
    if raw:
        emit_csv(result_path.with_name(result_path.stem+'_raw_coordinates.csv'),[
            {'原始接口索引_从0开始':i,'原始Pan':p[0],'原始Tilt':p[1],'原始Zoom':p[2]}
            for i,p in enumerate(raw)])
    rows = []
    for i,final in enumerate(path):
        item = trace[i] if trace else None
        before = item['raw_ptz'] if item else None
        norm = item['normalized_ptz'] if item else None
        row = {'场景':result['scene_id'],'方法':result['method'],'重复编号':result['repeat'],
               '执行顺序_从0开始':i,'原始接口索引_从0开始':item['raw_index'] if item else None,
               '对齐依据':alignment,
               '原始Pan':before[0] if before else None,'原始Tilt':before[1] if before else None,
               '原始Zoom':before[2] if before else None,
               '归一化Pan':norm[0] if norm else None,'归一化Tilt':norm[1] if norm else None,
               '归一化Zoom':norm[2] if norm else None,
               '最终执行Pan':final[0],'最终执行Tilt':final[1],'最终执行Zoom':final[2]}
        if before:
            dp = signed_pan_difference(final[0],before[0])
            dt,dz = final[1]-before[1],final[2]-before[2]
            row.update({'Pan变化_最短角度差':dp,'Tilt变化':dt,'Zoom变化':dz,
                        'Pan变化绝对值':abs(dp),'Tilt变化绝对值':abs(dt),'Zoom变化绝对值':abs(dz),
                        '坐标处理变化是否各维不超过0.1':max(abs(dp),abs(dt),abs(dz))<=0.1+1e-9})
        rows.append(row)
    emit_csv(result_path.with_name(result_path.stem+'_coordinate_changes.csv'),rows)
    target_rows = []
    # 每个目标独立比较原始输出和执行坐标。检查只作判定，不投影或移动点。
    raw_route = [normalize_ptz(point) for point in raw]
    for target in originals or []:
        raw_strict = [i for i,point in enumerate(raw_route) if inside_strict(point,target)]
        raw_tolerant = [i for i,point in enumerate(raw_route) if inside(point,target)]
        final_strict = [i for i,point in enumerate(path) if inside_strict(point,target)]
        final_tolerant = [i for i,point in enumerate(path) if inside(point,target)]
        if final_tolerant:
            explanation = '执行坐标严格覆盖' if final_strict else '执行坐标仅在0.1容差下覆盖'
        elif not raw:
            explanation = '执行坐标未覆盖；没有原始输出，无法判断量化影响'
        elif raw_tolerant:
            explanation = '原始输出满足容差，执行坐标不满足：坐标处理后丢失'
        else:
            explanation = '原始输出已不满足客户端容差检查，不能仅归因于本次量化'
        target_rows.append({'场景':result['scene_id'],'方法':result['method'],'重复编号':result['repeat'],
                            '目标编号':target['name'],'原始坐标严格覆盖':bool(raw_strict) if raw else None,
                            '原始坐标容差覆盖':bool(raw_tolerant) if raw else None,
                            '执行坐标严格覆盖':bool(final_strict),'执行坐标容差覆盖':bool(final_tolerant),
                            '原始覆盖点索引_严格':raw_strict,'原始覆盖点索引_容差':raw_tolerant,
                            '执行覆盖点索引_严格':final_strict,'执行覆盖点索引_容差':final_tolerant,
                            '验收容差_P_T_Z':COVERAGE_PTZ_TOLERANCE,'诊断说明':explanation})
    if originals is not None:
        emit_csv(result_path.with_name(result_path.stem+'_target_coverage_before_after.csv'),target_rows)
    summary = {'scene_id':result['scene_id'],'method':result['method'],'repeat':result['repeat'],
               'alignment':alignment,'execution_points':len(path),'raw_points':len(raw),
               'max_abs_pan_coordinate_change':max((row.get('Pan变化绝对值',0.) for row in rows),default=0.) if trace else None,
               'max_abs_tilt_coordinate_change':max((row.get('Tilt变化绝对值',0.) for row in rows),default=0.) if trace else None,
               'max_abs_zoom_coordinate_change':max((row.get('Zoom变化绝对值',0.) for row in rows),default=0.) if trace else None,
               'raw_not_covered_targets':[r['目标编号'] for r in target_rows if r['原始坐标容差覆盖'] is False],
               'final_not_covered_targets':[r['目标编号'] for r in target_rows if not r['执行坐标容差覆盖']],
               'note':'coordinate changes are normalization/rounding differences, not distances to feasible-volume boundary; validation itself never changes coordinates'}
    save_json(result_path.with_name(result_path.stem+'_coordinate_diagnostics.json'),summary)
    return rows,target_rows,summary


def export_existing_coordinate_diagnostics():
    global PTZ_DECIMALS,COVERAGE_PTZ_TOLERANCE,VOLUME_TOLERANCE_DEG,API_RETURNS_CLOSED_TOUR
    run_dir = resolve_saved_run()
    config = read_json(run_dir/'config.json')
    options = config.get('options',{})
    old = PTZ_DECIMALS,COVERAGE_PTZ_TOLERANCE,VOLUME_TOLERANCE_DEG,API_RETURNS_CLOSED_TOUR
    PTZ_DECIMALS = config.get('model',{}).get('ptz_decimals',PTZ_DECIMALS)
    COVERAGE_PTZ_TOLERANCE = options.get('COVERAGE_PTZ_TOLERANCE',COVERAGE_PTZ_TOLERANCE)
    VOLUME_TOLERANCE_DEG = options.get('VOLUME_TOLERANCE_DEG',VOLUME_TOLERANCE_DEG)
    API_RETURNS_CLOSED_TOUR = options.get('API_RETURNS_CLOSED_TOUR',API_RETURNS_CLOSED_TOUR)
    all_rows,all_targets,summaries = [],[],[]
    try:
        for scene_dir in sorted((run_dir/'scenes').glob('*')):
            if DIAGNOSTICS_SCENE_IDS and scene_dir.name not in DIAGNOSTICS_SCENE_IDS:
                continue
            source = scene_dir/'inputs.json'
            originals = read_json(source)['inputs']['singles'] if source.exists() else None
            for result_path in sorted((scene_dir/'methods').glob('*_r*.json')):
                if result_path.stem.rsplit('_r',1)[-1].isdigit() is False:
                    continue
                result = read_json(result_path)
                if result.get('method') not in DIAGNOSTICS_METHODS or not result.get('execution_path'):
                    continue
                rows,targets,summary = export_coordinate_tables(result_path,result,originals)
                all_rows.extend(rows);all_targets.extend(targets);summaries.append(summary)
                print(scene_dir.name,result['method'],result['repeat'],
                      '最大坐标变化(P/T/Z)=',summary['max_abs_pan_coordinate_change'],
                      summary['max_abs_tilt_coordinate_change'],summary['max_abs_zoom_coordinate_change'],
                      '原始未覆盖目标=',summary['raw_not_covered_targets'],
                      '执行未覆盖目标=',summary['final_not_covered_targets'],flush=True)
        emit_csv(run_dir/'坐标变化对照.csv',all_rows)
        emit_csv(run_dir/'目标覆盖前后对照.csv',all_targets)
        save_json(run_dir/'coordinate_diagnostics_summary.json',summaries)
        print('导出完成：',run_dir/'坐标变化对照.csv',flush=True)
        print('目标级检查：',run_dir/'目标覆盖前后对照.csv',flush=True)
    finally:
        PTZ_DECIMALS,COVERAGE_PTZ_TOLERANCE,VOLUME_TOLERANCE_DEG,API_RETURNS_CLOSED_TOUR = old


def failure_codes(result,required_count=None):
    status = result.get('status')
    validation = result.get('validation',{})
    codes = []
    if status=='invalid_coverage':
        if validation.get('missing_targets'):
            codes.append('目标未覆盖')
        if validation.get('missing_required_regions'):
            codes.append('指定可行区域未访问')
        if result.get('method') in ('No-grouping','Original-Greedy'):
            expected = required_count if required_count is not None else result.get('input_region_count',result.get('n'))
            matched = len(validation.get('independent_capture_assignment',{}))
            if expected is not None and matched<expected:
                codes.append('独立采集一对一匹配失败')
            if expected is not None and len(result.get('execution_path',[]))!=expected:
                codes.append('独立采集次数不符')
        if result.get('method')=='CETSP-fixed':
            expected = required_count if required_count is not None else result.get('input_region_count')
            if expected is not None and validation.get('fixed_set_assignment_count',0)<expected:
                codes.append('固定集合匹配失败')
        if not codes:
            codes.append('可行性验收未通过_查看明细')
    elif status=='timeout':
        codes.append('达到方法求解时间上限')
    elif status=='no_feasible_solution':
        solver_status = result.get('planner_info',{}).get('solver_status')
        codes.append('求解器证明无解' if solver_status==2 else '求解限制内未返回可行解')
    elif status=='modeling_failed':
        codes.append('场景建模失败')
    elif status=='interrupted':
        codes.append('运行中断')
    elif status!='ok':
        if result.get('api_diagnostics'):
            codes.append('接口请求或返回格式错误')
        elif result.get('execution_repeat') is not None:
            codes.append('真实设备执行失败')
        else:
            codes.append('运行异常_'+result.get('stage','unknown'))
    return codes


def run_directory_for_record(path):
    path = Path(path).resolve()
    return next((parent for parent in path.parents if (parent/'config.json').exists()),OUTPUT_ROOT/EXPERIMENT_ID)


def append_failure_index(root,entry):
    index = Path(root)/'失败记录索引.jsonl'
    index.parent.mkdir(parents=True,exist_ok=True)
    with index.open('a',encoding='utf-8') as f:
        f.write(json.dumps(plain(entry),ensure_ascii=False,allow_nan=False)+'\n')
    history = []
    for line in index.read_text(encoding='utf-8').splitlines():
        if line.strip():
            try:
                history.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    emit_csv(Path(root)/'失败记录汇总.csv',history)


def archive_failure_record(result_path,result,inputs=None,scene=None):
    """每次失败保留独立快照；重试不覆盖历史。记录失败不得更改原算法判定。"""
    if not AUTO_RECORD_FAILURES or result.get('status') in ('ok','started'):
        return
    try:
        result_path = Path(result_path)
        root = run_directory_for_record(result_path)
        folder = root/'失败记录'/str(result.get('scene_id','unknown'))/(str(result.get('method','unknown'))+
                 '_r'+str(result.get('repeat',result.get('planner_repeat',0))))/(dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:6])
        folder.mkdir(parents=True,exist_ok=True)
        if inputs is None:
            source = result_path.parent.parent/'inputs.json'
            if source.exists():
                inputs = read_json(source).get('inputs')
        grouped = result.get('method') in ('Full','Geometry-cost','Grouped-Greedy','Grouped-Fixed-Greedy','CETSP-fixed')
        required = inputs.get('grouped' if grouped else 'singles',[]) if inputs else []
        originals = inputs.get('singles',[]) if inputs else None
        codes = failure_codes(result,len(required) if required else None)
        result['failure_codes'] = codes
        result['failure_archive'] = str(folder.resolve())
        save_json(result_path,result)
        save_json(folder/'失败结果快照.json',result)
        if result.get('api_payload') is not None:
            save_json(folder/'接口请求.json',{'endpoint':result.get('endpoint',result.get('planner_info',{}).get('endpoint',
                                          result.get('api_diagnostics',{}).get('url'))),'payload':result['api_payload']})
        if result.get('raw_api_response') is not None:
            save_json(folder/'接口原始返回.json',result['raw_api_response'])
        if result.get('api_diagnostics'):
            save_json(folder/'接口错误详情.json',result['api_diagnostics'])
        validation = result.get('validation',{})
        matched = validation.get('independent_capture_assignment',{})
        unmatched = [r['name'] for r in required if r['name'] not in set(matched.values())] if result.get('method') in ('No-grouping','Original-Greedy') else []
        problem_names = set(validation.get('missing_targets',[]))|set(validation.get('missing_required_regions',[]))|set(unmatched)
        save_json(folder/'问题区域与匹配.json',{
            'missing_targets':validation.get('missing_targets'),
            'strict_missing_targets':validation.get('strict_missing_targets'),
            'missing_required_regions':validation.get('missing_required_regions'),
            'independent_capture_assignment':matched,'unassigned_required_regions':unmatched,
            'note':'未分配目标由本次最大匹配给出，不代表该目标单独不可覆盖。',
            'problem_original_regions':[r for r in originals or [] if r['name'] in problem_names],
            'problem_required_regions':[r for r in required if r['name'] in problem_names],
            'required_region_names':[r['name'] for r in required],
            'scene_input_reference':str(result_path.parent.parent/'inputs.json')})
        if scene:
            save_json(folder/'场景.json',scene)
        diagnostic_result = dict(result,repeat=result.get('repeat',result.get('planner_repeat',0)),
                                 execution_path=result.get('execution_path',result.get('path',[])))
        if diagnostic_result.get('execution_path') or result.get('raw_api_response'):
            try:
                export_coordinate_tables(folder/'audit.json',diagnostic_result,originals)
            except Exception:
                save_json(folder/'坐标导出异常.json',{'error':traceback.format_exc()})
        # 即便坐标处理在半途中失败，也逐点保留已知原始值和失败原因。
        if not result.get('execution_path'):
            raw = (result.get('raw_api_response') or {}).get('coords',result.get('prequantized_path',[]))
            points = []
            if isinstance(raw,list):
                for i,point in enumerate(raw):
                    row = {'原始点索引':i,'原始坐标':point}
                    try:
                        row.update(归一化坐标=normalize_ptz(point),执行坐标=quantize(point),处理结果='可量化')
                    except Exception as exc:
                        row.update(处理结果='处理失败',错误=str(exc))
                    points.append(row)
            emit_csv(folder/'坐标处理失败明细.csv',points)
        lines = ['失败核查记录',f'场景：{result.get("scene_id")}',f'方法：{result.get("method")}',
                 f'重复编号：{result.get("repeat",result.get("planner_repeat"))}',f'状态：{result.get("status")}',
                 '失败分类：'+', '.join(codes),f'失败阶段：{result.get("stage","未记录")}',
                 f'错误：{result.get("error","")}',f'容差覆盖率：{validation.get("coverage_rate")}',
                 f'严格覆盖率：{validation.get("strict_coverage_rate")}',
                 f'未覆盖目标：{validation.get("missing_targets",[])}',f'独立匹配未分配区域：{unmatched}',
                 f'执行点数：{len(result.get("execution_path",[]))}；要求区域数：{len(required) if required else "未知"}',
                 f'原始结果文件：{result_path}',
                 'audit_coordinate_changes.csv：原始/归一化/执行坐标与各维差值。',
                 'audit_target_coverage_before_after.csv：逐目标原始输出与执行坐标覆盖判定。',
                 '注意：坐标差值是处理变化，不等于到可行体边界的距离。',
                 '接口/求解器无返回路径时，相应坐标列不存在；错误详情仍完整保留。']
        (folder/'先看这里.txt').write_text('\n'.join(lines),encoding='utf-8')
        append_failure_index(root,{'记录时间':timestamp(),'场景':result.get('scene_id'),'方法':result.get('method'),
                                  '重复编号':result.get('repeat',result.get('planner_repeat')),'状态':result.get('status'),
                                  '失败分类':codes,'失败阶段':result.get('stage'),'容差覆盖率':validation.get('coverage_rate'),
                                  '严格覆盖率':validation.get('strict_coverage_rate'),'未覆盖目标':validation.get('missing_targets'),
                                  '未匹配区域':unmatched,'错误':result.get('error'),'记录目录':str(folder.resolve()),
                                  '结果文件':str(result_path.resolve())})
        print('失败已自动记录：',', '.join(codes),'；目录：',folder,flush=True)
    except Exception:
        # 避免审计写盘错误覆盖真正失败原因；在控制台留下可追踪信息。
        print('失败记录归档异常：',traceback.format_exc(),flush=True)


def finalize_run_record(path,result,inputs,scene):
    save_json(path,result)
    if result.get('status')!='ok':
        archive_failure_record(path,result,inputs,scene)
    elif EXPORT_COORDINATE_DIAGNOSTICS and result.get('execution_path'):
        try:
            export_coordinate_tables(path,result,inputs['singles'])
        except Exception:
            save_json(Path(path).with_name(Path(path).stem+'_diagnostic_error.json'),{'error':traceback.format_exc()})
    return result


def archive_global_failure(error):
    result = {'status':'failed','stage':'startup_or_batch','scene_id':'global','method':MODE,'repeat':0,
              'error':error.splitlines()[-1] if error.splitlines() else error,'traceback':error,
              'created_at':timestamp(),'top_configuration':{'target_counts':TARGET_COUNTS,
              'scenes_per_setting':SCENES_PER_SETTING,'planner_repeats':PLANNER_REPEATS,
              'fov':VIEW_FOV,'read_camera_fov':READ_CAMERA_FOV,'start_ptz':START_PTZ}}
    path = OUTPUT_ROOT/EXPERIMENT_ID/'global_failure.json'
    save_json(path,result)
    archive_failure_record(path,result)


def main():
    if API_SERVER_TIME_UNIT not in ('s','ms'):
        raise ValueError('API_SERVER_TIME_UNIT必须是s或ms')
    if MODE=='selftest':
        save_json(OUTPUT_ROOT/'selftest.json',selftest())
        return
    if MODE in ('pilot','formal','reference'):
        batch(MODE)
    elif MODE=='diagnostics':
        export_existing_coordinate_diagnostics()
    elif MODE=='replay':
        replay()
    elif MODE=='camera_statistics':
        session = resolve_camera_session(resolve_saved_run())
        summarize_camera(session)
        print('实机回放统计已更新，路线用时已扣除截图等待：',session,flush=True)
    elif MODE=='statistics':
        run_dir = resolve_saved_run()
        summarize(run_dir,with_statistics=True)
        for session in sorted((run_dir/'camera').glob('*')):
            if session.is_dir() and (session/'schedule.json').exists():
                summarize_camera(session)
    else:
        raise ValueError('未知MODE')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--internal-ptz-worker':
        internal_worker(sys.argv[2],sys.argv[3])
        sys.exit(0)
    try:
        main()
    except KeyboardInterrupt:
        print('实验中断，已完成结果保留。再次运行可继续。',flush=True)
    except Exception:
        error = traceback.format_exc()
        print(error,flush=True)
        save_json(OUTPUT_ROOT/'last_error.json',{'mode':MODE,'at':timestamp(),'traceback':error,
                  'hint':'仿真需要numpy/scipy及原utils三个模块；启用READ_CAMERA_FOV或replay时需要设备驱动；读取视场角前相机变焦须与SNAPSHOT_ZOOM一致。检查顶部路径与时间函数开销组成。'})
        archive_global_failure(error)
        raise
