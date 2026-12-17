"""历史 PTZ 抓拍方法：本地 Python 建模 + 原 GSOA 服务规划。

接口与 simple_capture.py 的两个阶段一致；本模块不加载检测器或相机 SDK。
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import requests

from ._ptz_geometry import Geometric, scale_box
from web_console.planner import build_planner_payload, build_start_target, quantize_start_ptz
from web_console.route import capture_path_from_cycle as _capture_path_from_cycle

CAMERA_Z_MAX = 23.0
MIN_IMAGING_RATIO = 0.02
BOX_SCALE = 1.0
SECTION_SHRINK = 0.0


def _finite(values, count, label):
    values = [float(v) for v in values]
    if len(values) != count or not all(math.isfinite(v) for v in values):
        raise ValueError(f'{label}必须包含{count}个有限数值')
    return values


def build_planner_json_only(
    dets, view_dict, now_ptz, snapshot_zoom,
    out_path=None, write_file=False, *,
    min_imaging_ratio=None, box_scale=BOX_SCALE, shrink=SECTION_SHRINK,
    z_max=None, pan_offset=0.0, tilt_offset=0.0,
):
    """返回 (models, {'targets': [...]}, timing)，输入检测框为 xyxy 字典。

    历史方法已满足面积比例的框不再生成抓拍体，记录在 satisfied 中。
    保留历史极小框的最大变焦回退，不承诺回退后仍满足面积比例。
    画布固定为 2560×1440，与历史公式和 simple_capture 的输入约束一致。
    """
    t0 = time.perf_counter_ns()
    pos = _finite(now_ptz, 3, 'now_ptz')
    zoom, z_limit, ratio, scale, factor, dp, dt = _finite(
        [snapshot_zoom, CAMERA_Z_MAX if z_max is None else z_max,
         MIN_IMAGING_RATIO if min_imaging_ratio is None else min_imaging_ratio,
         box_scale, shrink, pan_offset, tilt_offset], 7, '建模参数')
    if not 1 <= zoom <= z_limit or not math.isclose(zoom, pos[2], abs_tol=1e-6):
        raise ValueError('snapshot_zoom必须与now_ptz[2]一致且在[1,z_max]内')
    if not 0 < ratio <= 1 or scale < 1 or not 0 <= factor <= 1:
        raise ValueError('面积比例须在(0,1]，box_scale须>=1，shrink须在[0,1]')
    view = dict(zip(('x', 'y'), _finite([view_dict['x'], view_dict['y']], 2, '视场角')))
    if not all(0 < v < 180 for v in view.values()):
        raise ValueError('视场角必须在(0,180)度内')
    # SDK 将负俯仰角编码为接近360度的数值；建模使用有符号角。
    geometry_pos = [pos[0] % 360, (pos[1] + 180) % 360 - 180, pos[2]]
    targets, satisfied, models = [], [], []
    for index, det in enumerate(dets):
        box = _finite(det['xyxy'], 4, f'检测框{index}')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= 2560 and 0 <= y1 < y2 <= 1440):
            raise ValueError(f'检测框{index}须为2560×1440画布内的正面积框')
        box = scale_box(box, scale, 2560, 1440)
        geom = Geometric(index, geometry_pos, box, ratio, 2560, 1440,
                         z_limit, view, dp, dt, factor)
        name = f'target_{index}'
        if geom.geometric_type == 0:
            satisfied.append(name)
            continue
        sections = geom.hierarchical_point_set
        # 历史线段分支没有填入分层数组，接口中显式表示该单层线段。
        if not sections and geom.geometric_type in (4, 5):
            sections = [[geom.centroid[2], [geom.top_vertex1[:2], geom.top_vertex2[:2]]]]
        if not sections:
            raise ValueError(f'{name}未生成有效截面')
        target = {
            'name': name, 'members': [name],
            'centroid': [float(v) for v in geom.centroid],
            'cross_sections': [[float(z), [[float(p), float(t)] for p, t in points]]
                               for z, points in sections],
        }
        _finite(target['centroid'], 3, f'{name}质心')
        for z, points in target['cross_sections']:
            if not math.isfinite(z) or not 1 <= z <= z_limit or not points:
                raise ValueError(f'{name}历史模型生成了越界变焦或空截面')
            for point in points:
                _finite(point, 2, f'{name}截面')
        targets.append(target)
        models.append({'name': name, 'box': box, 'geometric_type': geom.geometric_type,
                       'centroid': target['centroid'], 'cross_sections': target['cross_sections']})
    t1 = time.perf_counter_ns()
    planner = {'targets': [build_start_target(pos), *targets]}
    if write_file:
        if out_path is None:
            raise ValueError('write_file=True时须指定out_path')
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(planner, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    t2 = time.perf_counter_ns()
    return {'targets': models, 'satisfied': satisfied}, planner, {
        'modeling_time_ms': (t1 - t0) / 1e6,
        'json_export_time_ms': (t2 - t1) / 1e6,
        'planner_json_total_time_ms': (t2 - t0) / 1e6,
    }


def planner_url():
    """使用原方法的 /api/gsoa，独立于 Edge 的 /api/gsoa/ptz。"""
    return os.environ.get('PTZ_LEGACY_PLANNER_URL', 'http://127.0.0.1:7777/api/gsoa').rstrip('/')


def request_planner(targets, start):
    """与 Edge 一致返回 (raw, payload)；规划仍由原 C++ GSOA 服务完成。"""
    payload = build_planner_payload(targets, start)
    if len(payload['targets']) == 1:
        return {'coords': [quantize_start_ptz(start)]}, payload
    print(planner_url())
    response = requests.post(planner_url(), json=payload,
                             headers={'Content-Type': 'application/json'}, timeout=(5, 120))
    response.raise_for_status()
    raw = json.loads(response.content.decode('utf-8-sig'))
    if not isinstance(raw, dict) or not isinstance(raw.get('coords'), list) or not raw['coords']:
        raise ValueError('规划接口必须返回含非空coords列表的JSON对象')
    for point in raw['coords']:
        _, _, z = _finite(point, 3, '规划PTZ')
        if not 1 <= z <= CAMERA_Z_MAX:
            raise ValueError('规划变焦超出范围')
    # 保留原始环路和方向，仅验证起点；调用方负责切环和运动。
    capture_path_from_cycle(raw['coords'], start)
    return raw, payload


def capture_path_from_cycle(coords, start):
    """沿用 Edge 切环规则，另支持全部目标在广角图中已满足的空抓拍路线。"""
    if len(coords) == 1:
        point = _finite(coords[0], 3, '规划PTZ')
        from web_console.route import same_ptz
        if same_ptz(point, quantize_start_ptz(start)):
            return []
    return _capture_path_from_cycle(coords, start)
