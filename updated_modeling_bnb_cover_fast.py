import datetime
import os
import json
import math
import itertools
import threading
import time

import numpy as np
import matplotlib.pyplot as plt
import requests
from matplotlib.ticker import MultipleLocator
from ultralytics import YOLO

from device_driver.new_device_instance import *
from camera_contol import get_camera_info, screenshot_sdk
from utils import pixel_to_pt, translate_z
from utils import oth

CANVAS_W = 2560
CANVAS_H = 1440
CAMERA_Z_MIN = 1.0
CAMERA_Z_MAX = 23.0
CAMERA_Z_STEP = 0.1
MIN_IMAGING_RATIO = 0.02

YOLO_MODEL_PATH = f'yolo12x.pt'
YOLO_CLASSES = [39]
YOLO_CONF = 0.1
YOLO_IOU = 0.70
YOLO_IMGSZ = 1280

SNAP_DIR = './img/wide_snapshot'
SNAP_NAME = 'wide_snapshot'
YOLO_JSON_PATH = './s_img/model/yolo_detections.json'
YOLO_TXT_PATH = './s_img/model/yolo_detections.txt'
YOLO_ANNOTATED_PATH = './s_img/yolo_annotated.jpg'
FIG1_PATH = './s_img/model/fig1_pixel_feasible_layers_fov_corrected.png'
FIG2_PATH = './s_img/model/fig2_pixel_overlap_layers_fov_corrected.png'
FIG3_PATH = './s_img/model/fig3_ptz_feasible_layers_fov_corrected.png'
PTZ_TARGETS_JSON_PATH = './s_img/model/ptz_targets_for_planner.json'

# 性能/调试开关
VISUALIZE_ENABLED = False
SAVE_YOLO_ANNOTATED = True
WRITE_PLANNER_JSON_FILE = True
PRINT_MODEL_DETAILS = True
PRINT_OVERLAP_DETAILS = True

MODEL_IF_ALREADY_SATISFIED = True

# =========================
# 低参数版本：相对保持率 + 冗余代价
# =========================
USE_ADAPTIVE_OVERLAP = True

# 目标邻接阈值：目标中心距离相对画面对角线比例
ADJ_CENTER_DIST_RATIO = 0.18

# 候选扩展质量阈值（相对量）
MIN_GROUP_QUALITY = 0.12
MIN_CHILD_PARENT_QUALITY_RATIO = 0.65

# 层次合并参数：不限制组大小，限制搜索复杂度
HIER_MAX_NEIGHBORS = 10
HIER_MIN_MERGE_GAIN = 0.02
HIER_MIN_EDGE_SCORE = 0.08
HIER_SIZE_REWARD_GAMMA = 0.85

# overlap 选择阶段的冗余抑制强度
LAMBDA_REDUNDANCY = 1.2

# PTZ 邻近归一化尺度
PTZ_NEAR_PAN = 0.8
PTZ_NEAR_TILT = 0.25
PTZ_NEAR_ZOOM = 0.8

_model = None
_model_lock = threading.Lock()
_inverse_translate_cache = {}


def get_model():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        _model = YOLO(YOLO_MODEL_PATH)
        print('YOLO 加载成功，model.names:', _model.names)
        dummy = np.zeros((YOLO_IMGSZ, YOLO_IMGSZ, 3), dtype=np.uint8)
        _ = _model.predict(
            source=dummy,
            imgsz=YOLO_IMGSZ,
            conf=YOLO_CONF,
            iou=YOLO_IOU,
            classes=YOLO_CLASSES,
            verbose=False
        )
        print('YOLO 预热完成')
        return _model


def detect_and_save_yolo(img_path: str, timestamp):
    model = get_model()
    results = model.predict(
        source=img_path,
        imgsz=YOLO_IMGSZ,
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        classes=YOLO_CLASSES,
        verbose=False
    )

    if len(results) == 0 or results[0].boxes is None:
        with open(YOLO_JSON_PATH, 'w', encoding='utf-8') as f:
            json.dump({'image': img_path, 'detections': []}, f, ensure_ascii=False, indent=2)
        with open(YOLO_TXT_PATH, 'w', encoding='utf-8') as f:
            f.write('No detections\n')
        return []

    res = results[0]
    boxes = res.boxes.xyxy.cpu().numpy().tolist()
    confs = res.boxes.conf.cpu().numpy().tolist()
    clss = res.boxes.cls.cpu().numpy().tolist()

    dets = []
    for box, conf, cls_id in zip(boxes, confs, clss):
        x1, y1, x2, y2 = [float(v) for v in box]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        dets.append({
            'xyxy': [x1, y1, x2, y2],
            'conf': float(conf),
            'cls': int(cls_id),
            'name': model.names[int(cls_id)],
            'box_center': [cx, cy]
        })

    os.makedirs(os.path.dirname(YOLO_JSON_PATH), exist_ok=True)

    with open(YOLO_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump({'image': img_path, 'detections': dets}, f, ensure_ascii=False, indent=2)

    with open(YOLO_TXT_PATH, 'w', encoding='utf-8') as f:
        for i, d in enumerate(dets):
            f.write(
                f"T{i}\tclass={d['name']}\tconf={d['conf']:.4f}\t"
                f"box={d['xyxy']}\tcenter={d['box_center']}\n"
            )

    if SAVE_YOLO_ANNOTATED:
        try:
            import cv2

            annotated = cv2.imread(img_path)
            if annotated is None:
                raise ValueError(f"无法读取图像: {img_path}")

            print("+++++++打印画框+++++++")
            yolo_annotated_path = f"{SNAP_DIR}/" + f"wide_snapshot-{timestamp}-box.jpg"
            print(yolo_annotated_path)

            for i, d in enumerate(dets):
                x1, y1, x2, y2 = [int(round(v)) for v in d['xyxy']]
                cls_id = int(d['cls'])

                # 标签内容：目标序号 + 类别序号
                label = f"T{i} C{cls_id}"

                # 画框
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 计算文字框
                (tw, th), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )

                text_x = x1
                text_y = max(y1 - 8, th + 4)

                # 文字背景
                cv2.rectangle(
                    annotated,
                    (text_x, text_y - th - baseline - 4),
                    (text_x + tw + 4, text_y + 2),
                    (0, 255, 0),
                    -1
                )

                # 写文字
                cv2.putText(
                    annotated,
                    label,
                    (text_x + 2, text_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA
                )

            cv2.imwrite(yolo_annotated_path, annotated)

        except Exception as e:
            print('保存 YOLO 标注图失败：', e)



    return dets


def clip_z(z):
    return max(CAMERA_Z_MIN, min(CAMERA_Z_MAX, float(z)))


def round_float(x, ndigits=6):
    return round(float(x), ndigits)


def box_geometry(box):
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return x1, y1, x2, y2, w, h, cx, cy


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
        raise RuntimeError('inverse_translate_Z_numeric 端点求值失败')

    if not (z_hi <= z <= z_lo or z_lo <= z <= z_hi):
        if abs(z - z_hi) <= abs(z - z_lo):
            return float(hi), float(hi * aspect)
        return float(lo), float(lo * aspect)

    left, right = lo, hi
    for _ in range(50):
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


def inverse_translate_Z_strict(z: float, viewing_angle_dict, canvas_w=CANVAS_W, canvas_h=CANVAS_H):
    cache_key = (round(float(z), 4), canvas_w, canvas_h, json.dumps(viewing_angle_dict, sort_keys=True, ensure_ascii=False))
    if cache_key in _inverse_translate_cache:
        return _inverse_translate_cache[cache_key]

    if hasattr(translate_z, 'inverse_translate_Z'):
        try:
            ret = translate_z.inverse_translate_Z(float(z), viewing_angle_dict)
            if ret is not None and len(ret) >= 2:
                ans = (float(ret[0]), float(ret[1]))
                _inverse_translate_cache[cache_key] = ans
                return ans
        except Exception:
            pass

    ans = inverse_translate_Z_numeric(z, viewing_angle_dict, canvas_w, canvas_h)
    _inverse_translate_cache[cache_key] = ans
    return ans


def target_zoom_range_from_box(
    box, view_dict, snapshot_zoom,
    canvas_w=CANVAS_W, canvas_h=CANVAS_H, min_ratio=MIN_IMAGING_RATIO
):
    x1, y1, x2, y2, box_w, box_h, _, _ = box_geometry(box)
    box_area = box_w * box_h
    fov_area = float(canvas_w * canvas_h)
    current_ratio = box_area / fov_area

    fov_aspect_ratio = canvas_h / canvas_w
    box_aspect_ratio = box_h / box_w

    if current_ratio >= min_ratio:
        if MODEL_IF_ALREADY_SATISFIED:
            zmin = float(snapshot_zoom)
        else:
            return None, None, current_ratio
    else:
        fov_max_area = box_area / float(min_ratio)
        fov_max_w = math.sqrt(fov_max_area / fov_aspect_ratio)
        fov_max_h = fov_max_w * fov_aspect_ratio
        zmin = translate_z.translate_Z(
            float(fov_max_w), float(fov_max_h), view_dict,
            canvas_w=canvas_w, canvas_h=canvas_h
        )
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

    zmax = translate_z.translate_Z(
        float(fov_min_w), float(fov_min_h), view_dict,
        canvas_w=canvas_w, canvas_h=canvas_h
    )
    zmax = clip_z(zmax)

    if zmin > zmax:
        zmin, zmax = zmax, zmin

    return float(zmin), float(zmax), float(current_ratio)


def z_layers_including_exact_zmax(zmin, zmax, step=CAMERA_Z_STEP):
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


def feasible_pixel_region(box, z, view_dict, canvas_w=CANVAS_W, canvas_h=CANVAS_H):
    Wz, Hz = inverse_translate_Z_strict(z, view_dict, canvas_w, canvas_h)
    _, _, _, _, w, h, cx, cy = box_geometry(box)

    half_range_x = (Wz - w) / 2.0
    half_range_y = (Hz - h) / 2.0

    if half_range_x < 0 or half_range_y < 0:
        return None

    lx = cx - half_range_x
    ux = cx + half_range_x
    ly = cy - half_range_y
    uy = cy + half_range_y
    return (float(lx), float(ux), float(ly), float(uy))


def region_intersection(regions):
    if not regions:
        return None
    lx = max(r[0] for r in regions)
    ux = min(r[1] for r in regions)
    ly = max(r[2] for r in regions)
    uy = min(r[3] for r in regions)
    if lx > ux or ly > uy:
        return None
    return (float(lx), float(ux), float(ly), float(uy))


def region_area(region):
    if region is None:
        return 0.0
    lx, ux, ly, uy = region
    return max(0.0, ux - lx) * max(0.0, uy - ly)


def percentile(values, q):
    if not values:
        return 0.0
    arr = sorted(float(v) for v in values)
    if len(arr) == 1:
        return arr[0]
    pos = (len(arr) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return arr[lo]
    w = pos - lo
    return arr[lo] * (1.0 - w) + arr[hi] * w


def region_points_for_plot(region):
    lx, ux, ly, uy = region
    eps = 1e-8

    if abs(lx - ux) < eps and abs(ly - uy) < eps:
        return 'point', [(lx, ly)]

    if abs(lx - ux) < eps:
        return 'line', [(lx, ly), (lx, uy)]

    if abs(ly - uy) < eps:
        return 'line', [(lx, ly), (ux, ly)]

    return 'rect', [(lx, ly), (ux, ly), (ux, uy), (lx, uy), (lx, ly)]


def region_points_for_pt_mapping(region):
    """
    映射到 PTZ 空间时使用的截面采样点：
    - 点：1点
    - 线：2端点 + 1中点
    - 面：4角点 + 4边中点
    不包含中心点
    """
    lx, ux, ly, uy = region
    eps = 1e-8

    if abs(lx - ux) < eps and abs(ly - uy) < eps:
        return [(lx, ly)]

    if abs(lx - ux) < eps:
        return [
            (lx, ly),
            (lx, (ly + uy) / 2.0),
            (lx, uy)
        ]

    if abs(ly - uy) < eps:
        return [
            (lx, ly),
            ((lx + ux) / 2.0, ly),
            (ux, ly)
        ]

    cx = (lx + ux) / 2.0
    cy = (ly + uy) / 2.0
    return [
        (lx, ly),
        (ux, ly),
        (ux, uy),
        (lx, uy),
        (cx, ly),
        (ux, cy),
        (cx, uy),
        (lx, cy)
    ]


def mean_target_pixel_area(target_model):
    areas = [region_area(r) for r in target_model['pixel_layers'].values()]
    if not areas:
        return 0.0
    return float(sum(areas) / len(areas))


def common_pixel_layers_for_models(model_list):
    """
    输入一组单目标 model，返回它们的公共像素可行层:
    {
        z: region_intersection(...)
    }
    """
    if not model_list:
        return {}

    z_sets = [set(m['pixel_layers'].keys()) for m in model_list]
    common_z = sorted(set.intersection(*z_sets)) if z_sets else []

    pixel_layers = {}
    for z in common_z:
        regs = [m['pixel_layers'][z] for m in model_list]
        inter = region_intersection(regs)
        if inter is not None:
            pixel_layers[float(z)] = inter
    return pixel_layers


def evaluate_group_feasibility(model_list):
    """
    对一组单目标构成的候选组，计算其像素域相对公共可行性。
    返回:
    {
        'pixel_layers': {...},
        'layer_count': int,
        'mean_area': float,
        'layer_keep': float,
        'area_keep': float,
        'quality': float
    }
    """
    pixel_layers = common_pixel_layers_for_models(model_list)
    if not pixel_layers:
        return {
            'pixel_layers': {},
            'layer_count': 0,
            'mean_area': 0.0,
            'layer_keep': 0.0,
            'area_keep': 0.0,
            'quality': 0.0
        }

    areas = [region_area(r) for _, r in sorted(pixel_layers.items())]
    layer_count = len(pixel_layers)
    mean_area = float(sum(areas) / len(areas)) if areas else 0.0

    single_layer_counts = [len(m['pixel_layers']) for m in model_list]
    ref_layer = float(sum(single_layer_counts) / len(single_layer_counts)) if single_layer_counts else 1.0

    single_mean_areas = [mean_target_pixel_area(m) for m in model_list]
    ref_area = float(sum(single_mean_areas) / len(single_mean_areas)) if single_mean_areas else 1.0

    layer_keep = layer_count / max(ref_layer, 1e-9)
    area_keep = mean_area / max(ref_area, 1e-9)

    quality = math.sqrt(max(layer_keep, 0.0) * max(area_keep, 0.0))

    return {
        'pixel_layers': pixel_layers,
        'layer_count': layer_count,
        'mean_area': mean_area,
        'layer_keep': layer_keep,
        'area_keep': area_keep,
        'quality': float(quality)
    }


def is_stable_group(feas):
    return feas['quality'] >= MIN_GROUP_QUALITY


def can_expand_group(parent_feas, child_feas):
    if not is_stable_group(child_feas):
        return False

    parent_quality = max(parent_feas['quality'], 1e-9)
    quality_ratio = child_feas['quality'] / parent_quality

    return quality_ratio >= MIN_CHILD_PARENT_QUALITY_RATIO


def box_center_distance(model_a, model_b):
    ax, ay = model_a['box_center']
    bx, by = model_b['box_center']
    return math.hypot(ax - bx, ay - by)


def zoom_ranges_overlap(model_a, model_b):
    return not (model_a['zmax'] < model_b['zmin'] or model_b['zmax'] < model_a['zmin'])


def pair_intersection_nonempty(model_a, model_b):
    common_z = sorted(set(model_a['pixel_layers'].keys()) & set(model_b['pixel_layers'].keys()))
    for z in common_z:
        inter = region_intersection([model_a['pixel_layers'][z], model_b['pixel_layers'][z]])
        if inter is not None and region_area(inter) > 1e-9:
            return True
    return False


def build_target_adjacency(target_models):
    """
    基于像素层公共交集构建邻接：
    只要两目标在任意同一 z 层上存在非空公共交集，就认为可相邻。
    """
    adjacency = {m['name']: set() for m in target_models}

    for i in range(len(target_models)):
        for j in range(i + 1, len(target_models)):
            a = target_models[i]
            b = target_models[j]
            if pair_intersection_nonempty(a, b):
                adjacency[a['name']].add(b['name'])
                adjacency[b['name']].add(a['name'])

    return adjacency


def bron_kerbosch_pivot(R, P, X, neighbors, out_cliques):
    if not P and not X:
        out_cliques.append(tuple(sorted(R)))
        return

    union_px = P | X
    pivot = None
    if union_px:
        pivot = max(union_px, key=lambda u: len(P & neighbors.get(u, set())))
    pivot_neighbors = neighbors.get(pivot, set()) if pivot is not None else set()

    for v in list(P - pivot_neighbors):
        bron_kerbosch_pivot(
            R | {v},
            P & neighbors.get(v, set()),
            X & neighbors.get(v, set()),
            neighbors,
            out_cliques
        )
        P.remove(v)
        X.add(v)


def maximal_cliques_from_layer(layer_names, layer_regions):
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


def make_overlap_record_from_members(member_names, pixel_layers):
    member_key = tuple(sorted(member_names))
    z_list = sorted(pixel_layers.keys())
    mean_area = float(sum(region_area(pixel_layers[z]) for z in z_list) / len(z_list)) if z_list else 0.0
    best_z = min(z_list) if z_list else None
    return {
        'name': '&'.join(member_key),
        'members': list(member_key),
        'pixel_layers': {float(z): pixel_layers[z] for z in z_list},
        'layer_count': len(z_list),
        'mean_area': mean_area,
        'best_z': best_z,
        'quality': 1.0,
        'layer_keep': 1.0,
        'area_keep': 1.0,
        'group_score': float(len(member_key))
    }


def dedup_candidates_keep_all_layers(candidates):
    """
    相同成员组跨 z 去重：
    - 只按成员集合去重
    - 保留该成员组在所有可行 z 层上的公共交集
    - best_z 仅作为附加信息记录最小可行 z，不再用于压缩成单层
    """
    merged = {}
    for cand in candidates:
        key = tuple(sorted(cand['members']))
        pixel_layers = cand.get('pixel_layers', {})
        if not pixel_layers:
            continue

        if key not in merged:
            merged[key] = {
                'name': '&'.join(key),
                'members': list(key),
                'pixel_layers': {float(z): region for z, region in pixel_layers.items()}
            }
        else:
            for z, region in pixel_layers.items():
                z = float(z)
                # 正常情况下同一成员组在同一 z 的交集应一致；若数值上出现重复，保留面积更大的那个
                if z not in merged[key]['pixel_layers']:
                    merged[key]['pixel_layers'][z] = region
                else:
                    old_region = merged[key]['pixel_layers'][z]
                    if region_area(region) > region_area(old_region):
                        merged[key]['pixel_layers'][z] = region

    out = []
    for key, item in merged.items():
        z_list = sorted(item['pixel_layers'].keys())
        if not z_list:
            continue
        mean_area = float(sum(region_area(item['pixel_layers'][z]) for z in z_list) / len(z_list))
        item.update({
            'layer_count': len(z_list),
            'mean_area': mean_area,
            'best_z': float(min(z_list)),
            'quality': 1.0,
            'layer_keep': 1.0,
            'area_keep': 1.0,
            'group_score': float(len(key))
        })
        out.append(item)
    return out


def prune_subset_candidates(overlap_models):
    """
    删除被严格包含的小组：若 A 是 B 的真子集，则 A 不可能比 B 更优（抓拍点数同为 1）。
    """
    kept = []
    models = sorted(overlap_models, key=lambda m: (-len(m['members']), float(m.get('best_z', CAMERA_Z_MAX)), m['name']))
    member_sets = [set(m['members']) for m in models]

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


def generate_adaptive_overlap_models(target_models):
    """
    候选组合生成（仅看是否有交集）：
    - 对每个 z 层构建交集图
    - 提取 maximal cliques 作为候选组
    - 对同成员组跨 z 去重，但保留全部可行 z 层
    - 删除被严格包含的小组
    """
    if not target_models:
        return []

    z_to_regions = {}
    for m in target_models:
        for z, region in m['pixel_layers'].items():
            z_to_regions.setdefault(float(z), {})[m['name']] = region

    candidates = []
    name_to_model = {m['name']: m for m in target_models}

    for z in sorted(z_to_regions.keys()):
        layer_regions = z_to_regions[z]
        layer_names = sorted(layer_regions.keys())
        if len(layer_names) < 2:
            continue

        cliques = maximal_cliques_from_layer(layer_names, layer_regions)
        for clique in cliques:
            model_list = [name_to_model[n] for n in clique]
            pixel_layers = common_pixel_layers_for_models(model_list)
            if not pixel_layers:
                continue
            # 只保留当前 clique 的真实公共层；后续再跨 z 去重保留最小 z
            candidates.append(make_overlap_record_from_members(clique, pixel_layers))

    candidates = dedup_candidates_keep_all_layers(candidates)
    candidates = prune_subset_candidates(candidates)
    candidates.sort(key=lambda m: (-len(m['members']), float(m.get('best_z', CAMERA_Z_MAX)), m['name']))
    return candidates

def precompute_zoom_windows(target_specs, view_dict, canvas_w=CANVAS_W, canvas_h=CANVAS_H):
    z_values = set()
    for spec in target_specs:
        z_values.update(spec['layers'])
    zoom_windows = {}
    for z in sorted(z_values):
        zoom_windows[float(z)] = inverse_translate_Z_strict(float(z), view_dict, canvas_w, canvas_h)
    return zoom_windows


def feasible_pixel_region_fast(box, z, zoom_windows):
    Wz, Hz = zoom_windows[float(z)]
    _, _, _, _, w, h, cx, cy = box_geometry(box)

    half_range_x = (Wz - w) / 2.0
    half_range_y = (Hz - h) / 2.0
    if half_range_x < 0 or half_range_y < 0:
        return None

    return (
        float(cx - half_range_x),
        float(cx + half_range_x),
        float(cy - half_range_y),
        float(cy + half_range_y)
    )


def build_models(dets, view_dict, now_ptz, snapshot_zoom):
    target_models = []
    global_z_min = CAMERA_Z_MAX
    global_z_max = CAMERA_Z_MIN

    target_specs = []
    for idx, det in enumerate(dets):
        box = det['xyxy']
        zmin, zmax, current_ratio = target_zoom_range_from_box(
            box=box,
            view_dict=view_dict,
            snapshot_zoom=snapshot_zoom,
            canvas_w=CANVAS_W,
            canvas_h=CANVAS_H,
            min_ratio=MIN_IMAGING_RATIO
        )
        if zmin is None or zmax is None:
            continue

        layers = z_layers_including_exact_zmax(zmin, zmax, CAMERA_Z_STEP)
        if not layers:
            continue

        target_specs.append({
            'idx': idx,
            'det': det,
            'box': box,
            'zmin': zmin,
            'zmax': zmax,
            'current_ratio': current_ratio,
            'layers': layers
        })

    zoom_windows = precompute_zoom_windows(target_specs, view_dict, CANVAS_W, CANVAS_H)

    for spec in target_specs:
        det = spec['det']
        box = spec['box']
        pixel_layers = {}

        for z in spec['layers']:
            region = feasible_pixel_region_fast(box, z, zoom_windows)
            if region is not None:
                pixel_layers[float(z)] = region

        if not pixel_layers:
            continue

        z_keys = sorted(pixel_layers.keys())
        global_z_min = min(global_z_min, z_keys[0])
        global_z_max = max(global_z_max, z_keys[-1])

        target_models.append({
            'name': f"T{spec['idx']}",
            'class_name': det['name'],
            'conf': det['conf'],
            'box': box,
            'box_center': det['box_center'],
            'current_ratio': spec['current_ratio'],
            'zmin': spec['zmin'],
            'zmax': spec['zmax'],
            'pixel_layers': pixel_layers
        })

    if USE_ADAPTIVE_OVERLAP:
        overlap_models = generate_adaptive_overlap_models(target_models)
    else:
        overlap_models = []
        for r in range(2, len(target_models) + 1):
            for comb in itertools.combinations(range(len(target_models)), r):
                names = [target_models[i]['name'] for i in comb]
                z_sets = [set(target_models[i]['pixel_layers'].keys()) for i in comb]
                common_z = sorted(set.intersection(*z_sets))
                if not common_z:
                    continue

                pixel_layers = {}
                for z in common_z:
                    regs = [target_models[i]['pixel_layers'][z] for i in comb]
                    inter = region_intersection(regs)
                    if inter is not None:
                        pixel_layers[float(z)] = inter

                if pixel_layers:
                    overlap_models.append({
                        'name': '&'.join(names),
                        'members': names,
                        'pixel_layers': pixel_layers
                    })

    pt_map_cache = {}

    def map_region_to_pt(region, z):
        cache_key = (round(float(z), 4), tuple(round(v, 6) for v in region))
        if cache_key in pt_map_cache:
            return pt_map_cache[cache_key]

        uv_points = region_points_for_pt_mapping(region)
        pt_points = []
        for cx, cy in uv_points:
            pt = pixel_to_pt.re_absoute_coordinate_test_invert(now_ptz, cx, cy, view_dict)
            if pt is None:
                continue
            pan, tilt = float(pt[0]), float(pt[1])
            pt_points.append((pan, tilt, float(z)))

        pt_map_cache[cache_key] = pt_points
        return pt_points

    for m in target_models:
        pt_layers = {}
        for z, region in m['pixel_layers'].items():
            pts = map_region_to_pt(region, z)
            if pts:
                pt_layers[z] = pts
        m['pt_layers'] = pt_layers

    for m in overlap_models:
        pt_layers = {}
        for z, region in m['pixel_layers'].items():
            pts = map_region_to_pt(region, z)
            if pts:
                pt_layers[z] = pts
        m['pt_layers'] = pt_layers

    if global_z_min > global_z_max:
        global_z_min, global_z_max = CAMERA_Z_MIN, CAMERA_Z_MAX

    return {
        'targets': target_models,
        'overlaps': overlap_models,
        'global_z_min': global_z_min,
        'global_z_max': global_z_max
    }

def compute_centroid_from_cross_sections(cross_sections):
    """
    cross_sections:
    [
        [z, [[x1, y1], [x2, y2], ...]],
        ...
    ]
    """
    if not cross_sections:
        return [0.0, 0.0, 0.0]

    section_centers = []
    for z, vertices in cross_sections:
        if not vertices:
            continue

        xs = [float(v[0]) for v in vertices]
        ys = [float(v[1]) for v in vertices]

        section_centers.append((
            sum(xs) / len(xs),
            sum(ys) / len(ys),
            float(z)
        ))

    if not section_centers:
        return [0.0, 0.0, 0.0]

    cx = sum(p[0] for p in section_centers) / len(section_centers)
    cy = sum(p[1] for p in section_centers) / len(section_centers)
    cz = sum(p[2] for p in section_centers) / len(section_centers)

    return [round_float(cx), round_float(cy), round_float(cz)]


def pt_layers_to_cross_sections(pt_layers):
    """
    pt_layers:
    {
        z1: [(pan, tilt, z1), ...],
        z2: [(pan, tilt, z2), ...]
    }

    输出：
    [
        [z1, [[pan, tilt], [pan, tilt], ...]],
        [z2, [[pan, tilt], [pan, tilt], ...]]
    ]
    """
    cross_sections = []
    for z in sorted(pt_layers.keys()):
        pts = pt_layers[z]
        vertices = []
        for p, t, _ in pts:
            vertices.append([
                round_float(p),
                round_float(t)
            ])
        cross_sections.append([
            round_float(z),
            vertices
        ])
    return cross_sections


def model_item_to_planner_target(model_item):
    cross_sections = pt_layers_to_cross_sections(model_item.get('pt_layers', {}))
    centroid = compute_centroid_from_cross_sections(cross_sections)
    return {
        "centroid": centroid,
        "cross_sections": cross_sections
    }


def model_item_centroid(model_item):
    cross_sections = pt_layers_to_cross_sections(model_item.get('pt_layers', {}))
    return compute_centroid_from_cross_sections(cross_sections)


def ptz_distance(c1, c2):
    dp = abs(float(c1[0]) - float(c2[0]))
    dt = abs(float(c1[1]) - float(c2[1]))
    dz = abs(float(c1[2]) - float(c2[2]))
    return math.sqrt(
        (dp / PTZ_NEAR_PAN) ** 2 +
        (dt / PTZ_NEAR_TILT) ** 2 +
        (dz / PTZ_NEAR_ZOOM) ** 2
    )


def member_jaccard(a_members, b_members):
    sa = set(a_members)
    sb = set(b_members)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def build_cover_candidates(models):
    target_models = models.get('targets', [])
    overlap_models = models.get('overlaps', [])
    candidates = []

    for ov in overlap_models:
        if ov.get('pt_layers'):
            candidates.append(ov)

    for t in target_models:
        if t.get('pt_layers'):
            candidates.append({
                'name': t['name'],
                'members': [t['name']],
                'pixel_layers': t['pixel_layers'],
                'pt_layers': t['pt_layers'],
                'is_single': True,
                'best_z': min(t['pixel_layers'].keys()) if t.get('pixel_layers') else CAMERA_Z_MAX
            })

    # 成员集合去重：优先更大的组；若集合相同，保留更小 z
    best = {}
    for c in candidates:
        key = tuple(sorted(c['members']))
        z = float(c.get('best_z', CAMERA_Z_MAX))
        if key not in best:
            best[key] = c
        else:
            old = best[key]
            old_z = float(old.get('best_z', CAMERA_Z_MAX))
            if z < old_z - 1e-9:
                best[key] = c
    candidates = list(best.values())
    candidates.sort(key=lambda m: (-len(m['members']), float(m.get('best_z', CAMERA_Z_MAX)), m['name']))
    return candidates


def choose_branch_target(uncovered, candidates):
    best_t = None
    best_count = None
    for t in sorted(uncovered):
        cnt = 0
        for c in candidates:
            if t in c['members']:
                cnt += 1
        if best_count is None or cnt < best_count:
            best_count = cnt
            best_t = t
    return best_t, best_count if best_count is not None else 0


def greedy_cover_upper_bound(uncovered, candidates):
    uncovered = set(uncovered)
    chosen = []
    pool = list(candidates)
    while uncovered:
        best = None
        best_gain = -1
        best_z = CAMERA_Z_MAX
        for c in pool:
            gain = len(uncovered & set(c['members']))
            if gain > best_gain:
                best = c
                best_gain = gain
                best_z = float(c.get('best_z', CAMERA_Z_MAX))
            elif gain == best_gain and gain > 0:
                z = float(c.get('best_z', CAMERA_Z_MAX))
                if len(c['members']) > len(best['members']):
                    best = c
                    best_z = z
                elif len(c['members']) == len(best['members']) and z < best_z:
                    best = c
                    best_z = z
        if best is None or best_gain <= 0:
            break
        chosen.append(best)
        uncovered -= set(best['members'])
        pool = [c for c in pool if len(uncovered & set(c['members'])) > 0]
    return chosen if not uncovered else None


def lower_bound_cover(uncovered, candidates):
    if not uncovered:
        return 0
    max_cover = 0
    for c in candidates:
        max_cover = max(max_cover, len(uncovered & set(c['members'])))
    if max_cover <= 0:
        return 10 ** 9
    return int(math.ceil(len(uncovered) / float(max_cover)))


def select_forced_groups(uncovered, candidates):
    selected = []
    uncovered = set(uncovered)
    candidates = list(candidates)

    while True:
        forced = []
        for t in sorted(uncovered):
            hit = [c for c in candidates if t in c['members']]
            if len(hit) == 1:
                forced.append(hit[0])

        if not forced:
            break

        unique_forced = []
        seen = set()
        for c in forced:
            key = tuple(sorted(c['members']))
            if key not in seen:
                seen.add(key)
                unique_forced.append(c)

        for c in unique_forced:
            selected.append(c)
            uncovered -= set(c['members'])

        candidates = [c for c in candidates if len(uncovered & set(c['members'])) > 0]

    return selected, uncovered, candidates


def remove_redundant_groups(solution, all_targets):
    solution = list(solution)
    changed = True
    all_targets = set(all_targets)
    while changed:
        changed = False
        for i in range(len(solution)):
            trial = solution[:i] + solution[i + 1:]
            covered = set()
            for c in trial:
                covered.update(c['members'])
            if covered >= all_targets:
                solution = trial
                changed = True
                break
    return solution


def branch_and_bound_min_cover(uncovered, candidates):
    greedy_sol = greedy_cover_upper_bound(uncovered, candidates)
    best_solution = list(greedy_sol) if greedy_sol is not None else None
    best_len = len(best_solution) if best_solution is not None else 10 ** 9

    def dfs(uncovered_set, candidate_pool, partial):
        nonlocal best_solution, best_len
        if not uncovered_set:
            if len(partial) < best_len:
                best_solution = list(partial)
                best_len = len(partial)
            return

        lb = lower_bound_cover(uncovered_set, candidate_pool)
        if len(partial) + lb >= best_len:
            return

        target, target_count = choose_branch_target(uncovered_set, candidate_pool)
        if target is None or target_count == 0:
            return

        branch_candidates = [c for c in candidate_pool if target in c['members']]
        branch_candidates.sort(key=lambda c: (-len(uncovered_set & set(c['members'])), -len(c['members']), float(c.get('best_z', CAMERA_Z_MAX)), c['name']))

        for c in branch_candidates:
            new_uncovered = uncovered_set - set(c['members'])
            new_partial = partial + [c]
            if len(new_partial) >= best_len:
                continue
            new_pool = [x for x in candidate_pool if len(new_uncovered & set(x['members'])) > 0]
            dfs(new_uncovered, new_pool, new_partial)

    dfs(set(uncovered), list(candidates), [])
    return best_solution


def select_min_cover_groups(models):
    target_models = models.get('targets', [])
    all_targets = sorted(t['name'] for t in target_models)
    uncovered = set(all_targets)
    candidates = build_cover_candidates(models)

    forced, uncovered, candidates = select_forced_groups(uncovered, candidates)
    if uncovered:
        core_solution = branch_and_bound_min_cover(uncovered, candidates)
        if core_solution is None:
            # 回退：理论上不会走到这里，因为单目标也加入候选了
            core_solution = greedy_cover_upper_bound(uncovered, candidates) or []
    else:
        core_solution = []

    solution = forced + core_solution
    solution = remove_redundant_groups(solution, all_targets)

    selected_overlaps = []
    selected_targets = []
    target_by_name = {t['name']: t for t in target_models}

    for c in solution:
        if len(c['members']) == 1:
            name = c['members'][0]
            if name in target_by_name:
                selected_targets.append(target_by_name[name])
        else:
            selected_overlaps.append(c)

    return {
        'selected_targets': selected_targets,
        'selected_overlaps': selected_overlaps,
        'solution_size': len(solution)
    }

def build_start_target(now_ptz):
    """
    将广角快照时的 PTZ 值包装成一个普通目标。
    centroid = [pan, tilt, zoom]
    cross_sections 为空数组
    """
    return {
        "centroid": [
            round_float(now_ptz[0]),
            round_float(now_ptz[1]),
            round_float(now_ptz[2])
        ],
        "cross_sections": []
    }


def select_final_models(models, start_ptz):
    """
    最小抓拍点选择：
    - overlap 候选与单目标一起组成 cover 候选
    - 先做 forced selection
    - 用贪心解作为上界
    - 再用分支限界搜索更少抓拍点方案
    - 最后删除冗余组
    """
    return select_min_cover_groups(models)


def export_ptz_targets_for_planner(models, start_ptz, out_path=PTZ_TARGETS_JSON_PATH, write_file=WRITE_PLANNER_JSON_FILE):
    """
    导出格式：
    {
      "targets": [
        {
          "centroid": [start_pan, start_tilt, start_zoom],
          "cross_sections": []
        },
        {
          "centroid": [x, y, z],
          "cross_sections": [
            [z1, [[x1, y1], [x2, y2], ...]],
            [z2, [[x1, y1], [x2, y2], ...]]
          ]
        },
        ...
      ]
    }
    """
    planner_targets = []

    # planner_targets.append(build_start_target(start_ptz))

    selected = select_final_models(models, start_ptz)

    for m in selected["selected_targets"]:
        if m.get('pt_layers'):
            planner_targets.append(model_item_to_planner_target(m))

    for m in selected["selected_overlaps"]:
        if m.get('pt_layers'):
            planner_targets.append(model_item_to_planner_target(m))

    result = {
        "targets": planner_targets
    }

    if write_file:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

    return result


def build_planner_json_only(dets, view_dict, now_ptz, snapshot_zoom, out_path=PTZ_TARGETS_JSON_PATH, write_file=WRITE_PLANNER_JSON_FILE):
    t0 = time.perf_counter_ns()
    models = build_models(
        dets=dets,
        view_dict=view_dict,
        now_ptz=now_ptz,
        snapshot_zoom=snapshot_zoom
    )
    t1 = time.perf_counter_ns()

    planner_json = export_ptz_targets_for_planner(
        models=models,
        start_ptz=now_ptz,
        out_path=out_path,
        write_file=write_file
    )
    t2 = time.perf_counter_ns()

    timing = {
        'modeling_time_ms': (t1 - t0) / 1e6,
        'json_export_time_ms': (t2 - t1) / 1e6,
        'planner_json_total_time_ms': (t2 - t0) / 1e6
    }
    return models, planner_json, timing


TARGET_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
    '#9467bd', '#8c564b', '#e377c2', '#17becf'
]
OVERLAP_COLORS = ['#000000', '#ff1493', '#00ced1', '#8a2be2', '#228b22']


def setup_zoom_axis(ax, zmin, zmax):
    ax.set_zlim(zmin, zmax)
    ax.zaxis.set_major_locator(MultipleLocator(0.1))


def draw_pixel_region(ax, region, z, color, linewidth=1.0, alpha=0.9, label=None):
    kind, pts = region_points_for_plot(region)

    if kind == 'point':
        x, y = pts[0]
        ax.scatter([x], [y], [z], color=color, s=10, alpha=alpha)
        if label:
            ax.text(x, y, z, label, color=color, fontsize=8)
        return

    if kind == 'line':
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, [z] * len(pts), color=color, linewidth=linewidth, alpha=alpha)
        if label:
            ax.text(xs[-1], ys[-1], z, label, color=color, fontsize=8)
        return

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, [z] * len(pts), color=color, linewidth=linewidth, alpha=alpha)
    if label:
        ax.text(xs[2], ys[2], z, label, color=color, fontsize=8)


def draw_pt_region(ax, pt_points, color, linewidth=1.0, alpha=0.9, label=None):
    if len(pt_points) == 1:
        p, t, z = pt_points[0]
        ax.scatter([p], [t], [z], color=color, s=10, alpha=alpha)
        if label:
            ax.text(p, t, z, label, color=color, fontsize=8)
        return

    if len(pt_points) == 3:
        ax.plot(
            [p[0] for p in pt_points],
            [p[1] for p in pt_points],
            [p[2] for p in pt_points],
            color=color, linewidth=linewidth, alpha=alpha
        )
        if label:
            ax.text(
                pt_points[-1][0], pt_points[-1][1], pt_points[-1][2],
                label, color=color, fontsize=8
            )
        return

    corners = pt_points[:4]
    corners_closed = corners + [corners[0]]
    ax.plot(
        [p[0] for p in corners_closed],
        [p[1] for p in corners_closed],
        [p[2] for p in corners_closed],
        color=color, linewidth=linewidth, alpha=alpha
    )

    extras = pt_points[4:]
    if extras:
        ax.scatter(
            [p[0] for p in extras],
            [p[1] for p in extras],
            [p[2] for p in extras],
            color=color, s=8, alpha=min(1.0, alpha + 0.1)
        )

    if label:
        ax.text(
            corners[2][0], corners[2][1], corners[2][2],
            label, color=color, fontsize=8
        )


def visualize_fig1(models, out_path=FIG1_PATH):
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    for i, m in enumerate(models['targets']):
        color = TARGET_COLORS[i % len(TARGET_COLORS)]
        z_list = sorted(m['pixel_layers'].keys())
        for j, z in enumerate(z_list):
            label = m['name'] if j == len(z_list) - 1 else None
            draw_pixel_region(
                ax, m['pixel_layers'][z], z,
                color=color, linewidth=1.1, alpha=0.95, label=label
            )
        cx, cy = m['box_center']
        ax.scatter([cx], [cy], [z_list[0]], color=color, s=35, marker='x', alpha=1.0)

    ax.set_title('Figure 1: Pixel feasible layers (FOV-corrected)')
    ax.set_xlabel('center_x')
    ax.set_ylabel('center_y')
    ax.set_zlabel('zoom')
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)
    setup_zoom_axis(ax, models['global_z_min'], models['global_z_max'])
    ax.view_init(elev=23, azim=-58)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def visualize_fig2(models, out_path=FIG2_PATH):
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    for i, m in enumerate(models['targets']):
        color = TARGET_COLORS[i % len(TARGET_COLORS)]
        for z in sorted(m['pixel_layers'].keys()):
            draw_pixel_region(ax, m['pixel_layers'][z], z, color=color, linewidth=0.8, alpha=0.35)

    for i, m in enumerate(models['overlaps']):
        color = OVERLAP_COLORS[i % len(OVERLAP_COLORS)]
        z_list = sorted(m['pixel_layers'].keys())
        for j, z in enumerate(z_list):
            label = m['name'] if j == len(z_list) - 1 else None
            draw_pixel_region(
                ax, m['pixel_layers'][z], z,
                color=color, linewidth=1.8, alpha=1.0, label=label
            )

    ax.set_title('Figure 2: Pixel overlaps (FOV-corrected)')
    ax.set_xlabel('center_x')
    ax.set_ylabel('center_y')
    ax.set_zlabel('zoom')
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)
    setup_zoom_axis(ax, models['global_z_min'], models['global_z_max'])
    ax.view_init(elev=23, azim=-58)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def visualize_fig3(models, out_path=FIG3_PATH):
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    all_p, all_t = [], []

    for i, m in enumerate(models['targets']):
        color = TARGET_COLORS[i % len(TARGET_COLORS)]
        z_list = sorted(m['pt_layers'].keys())
        for j, z in enumerate(z_list):
            pts = m['pt_layers'][z]
            draw_pt_region(
                ax, pts, color=color, linewidth=1.1, alpha=0.95,
                label=m['name'] if j == len(z_list) - 1 else None
            )
            all_p.extend([p[0] for p in pts])
            all_t.extend([p[1] for p in pts])

    for i, m in enumerate(models['overlaps']):
        color = OVERLAP_COLORS[i % len(OVERLAP_COLORS)]
        z_list = sorted(m['pt_layers'].keys())
        for j, z in enumerate(z_list):
            pts = m['pt_layers'][z]
            draw_pt_region(
                ax, pts, color=color, linewidth=1.8, alpha=1.0,
                label=m['name'] if j == len(z_list) - 1 else None
            )
            all_p.extend([p[0] for p in pts])
            all_t.extend([p[1] for p in pts])

    ax.set_title('Figure 3: PT feasible layers (mapped from pixel intersection)')
    ax.set_xlabel('pan')
    ax.set_ylabel('tilt')
    ax.set_zlabel('zoom')

    if all_p and all_t:
        pad_p = max(1.0, 0.05 * (max(all_p) - min(all_p) + 1e-6))
        pad_t = max(1.0, 0.05 * (max(all_t) - min(all_t) + 1e-6))
        ax.set_xlim(min(all_p) - pad_p, max(all_p) + pad_p)
        ax.set_ylim(min(all_t) - pad_t, max(all_t) + pad_t)

    setup_zoom_axis(ax, models['global_z_min'], models['global_z_max'])
    ax.view_init(elev=23, azim=55)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def call_gsoa_api(targets):
    """
    调用 GSOA API 接口计算 3D 路径

    参数:
        targets: 目标点列表，每个目标点包含 centroid 和 cross_sections

    返回:
        计算出的路径坐标和执行时间
    """
    url = "http://172.31.97.249:8888/api/gsoa"

    payload = {
        "targets": targets
    }

    try:
        response = requests.post(url, json=payload, headers={"Content-Type": "application/json"})

        if response.status_code == 200:
            result = response.json()
            print("API 调用成功!")
            print(f"执行时间: {result['t']:.2f} 毫秒")
            print("计算出的路径坐标:")
            for i, coord in enumerate(result['coords']):
                print(f"  点{i + 1}: ({coord[0]:.2f}, {coord[1]:.2f}, {coord[2]:.2f})")
            return result
        else:
            print(f"API 调用失败: {response.status_code}")
            print(f"错误信息: {response.text}")
            return None
    except Exception as e:
        print(f"发生异常: {str(e)}")
        return None


def generate_new_path(path, pos_now):
    path = np.array(path)
    idx = np.where(np.all(path == pos_now, axis=1))[0]

    if len(idx) == 0:
        raise ValueError("The point pos_now is not in the path!")

    idx = idx[0]
    new_path = np.concatenate((path[idx + 1:], path[:idx]))
    return new_path.tolist()


def generate_new_path_without_start(path, pos_now):
    from utils.ptz_move_cost import travel_time_ptz
    """
    根据当前位置，找到成本最小的点作为起始点，然后重新排序路径

    参数:
    - path: 路径点列表，每个点为 (pan, tilt, zoom)
    - pos_now: 当前位置 (pan, tilt, zoom)

    返回:
    - 排序后的新路径，从成本最小的点开始，然后按原顺序循环
    """
    path = np.array(path)

    if len(path) == 0:
        return []

    # 找到距离pos_now成本最小的点索引
    min_cost = float('inf')
    min_idx = 0

    for i, point in enumerate(path):
        # 使用您的成本函数计算从pos_now到每个点的成本
        cost = travel_time_ptz(pos_now, point)
        if cost < min_cost:
            min_cost = cost
            min_idx = i

    # 从最小成本点开始重新排序路径
    # 将路径从min_idx处切开，使min_idx成为新路径的第一个点
    new_path = np.concatenate((path[min_idx:], path[:min_idx]))

    return new_path.tolist()


def run_modeling():
    os.makedirs(SNAP_DIR, exist_ok=True)
    os.makedirs('./s_img/model', exist_ok=True)

    device = get_device()

    now = datetime.datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    print(f"本次抓拍任务序列号：{timestamp}")

    screenshot_sdk.screenshot(device, SNAP_DIR, f"{SNAP_NAME}-{timestamp}")
    img_path = os.path.join(SNAP_DIR, f"{SNAP_NAME}-{timestamp}.jpg")
    view_dict = get_camera_info.getGisInfo(device)
    now_ptz = get_camera_info.pos_sdk(device)
    snapshot_zoom = float(now_ptz[2])

    print('当前视场参数:', view_dict)
    print('当前 PTZ:', now_ptz)

    dets = detect_and_save_yolo(img_path, timestamp)
    if not dets:
        print('未检测到目标。')
        return

    target_num = len(dets)
    print(f'\n检测到 {target_num} 个目标：')
    for i, d in enumerate(dets):
        print(
            f"T{i}: class={d['name']}, conf={d['conf']:.4f}, "
            f"box={d['xyxy']}, center={d['box_center']}"
        )

    models, planner_json, timing = build_planner_json_only(
        dets=dets,
        view_dict=view_dict,
        now_ptz=now_ptz,
        snapshot_zoom=snapshot_zoom,
        out_path=PTZ_TARGETS_JSON_PATH,
        write_file=WRITE_PLANNER_JSON_FILE
    )

    if PRINT_MODEL_DETAILS:
        print('\n=== 单目标建模 ===')
        for m in models['targets']:
            print(
                f"{m['name']}: class={m['class_name']}, conf={m['conf']:.4f}, "
                f"ratio={m['current_ratio']:.6f}, zmin={m['zmin']:.4f}, "
                f"zmax={m['zmax']:.4f}, 有效层数={len(m['pixel_layers'])}"
            )

    if PRINT_OVERLAP_DETAILS:
        print('\n=== 自适应像素交集建模 ===')
        if models['overlaps']:
            for m in models['overlaps']:
                extra = []
                if 'quality' in m:
                    extra.append(f"quality={m['quality']:.4f}")
                if 'mean_area' in m:
                    extra.append(f"mean_area={m['mean_area']:.2f}")
                if 'layer_keep' in m:
                    extra.append(f"layer_keep={m['layer_keep']:.4f}")
                if 'area_keep' in m:
                    extra.append(f"area_keep={m['area_keep']:.4f}")
                if 'group_score' in m:
                    extra.append(f"group_score={m['group_score']:.4f}")
                if 'best_z' in m and m['best_z'] is not None:
                    extra.append(f"best_z={float(m['best_z']):.1f}")
                extra_str = ', '.join(extra)
                print(
                    f"{m['name']}: 交集层数={len(m['pixel_layers'])}"
                    + (f", {extra_str}" if extra_str else "")
                )
        else:
            print('无像素交集。')

    print('\n=== 建模计时（仅生成传递给规划算法的 JSON）===')
    print(f"建模耗时: {timing['modeling_time_ms']:.3f} ms")
    print(f"JSON导出耗时: {timing['json_export_time_ms']:.3f} ms")
    print(f"总耗时: {timing['planner_json_total_time_ms']:.3f} ms")

    if VISUALIZE_ENABLED:
        visualize_fig1(models, FIG1_PATH)
        visualize_fig2(models, FIG2_PATH)
        visualize_fig3(models, FIG3_PATH)

    res = call_gsoa_api(planner_json["targets"])
    if res is None:
        print("规划器未返回有效结果。")
        return

    planner_time = res['t']
    path = res['coords']
    print(f"path:{path}")
    new_path = generate_new_path_without_start(path, now_ptz)
    final_path = oth.format_coordinates(new_path)
    print(f"final_path:{final_path}")

    print("++++time_nn_gsoa_3d完成++++")

    cap_sart_time = time.perf_counter_ns()
    for i, ptz in enumerate(final_path):
        get_camera_info.gotopos_sdk_sync_e(device, ptz)
        # get_camera_info.new_focus_sdk(device, 8, 6, 3, 10)
        get_camera_info.focus_sdk(device, 8, 5, 2.5)
        img_path = "./img/detail_snapshot"
        screenshot_sdk.screenshot_capture(device, img_path, timestamp, str(i))

    cap_end_time = time.perf_counter_ns()
    get_camera_info.gotopos_sdk_sync_e(device, now_ptz)
    cap_total_time = (cap_end_time - cap_sart_time) / 1e9

    print(
        f'\n本次任务序号 {timestamp}：\n'
        f'1、检测到 {target_num} 个目标；\n'
        f"2、纯建模并导出规划JSON耗时 {timing['planner_json_total_time_ms']:.3f} ms;\n"
        f'3、路径规划 {len(final_path)} 点, 耗时 {planner_time} ms;\n'
        f'4、执行抓拍耗时 {cap_total_time} s'
    )

    print('\n=== 导出给规划算法的 PTZ 几何体数据 ===')
    # print(json.dumps(planner_json, ensure_ascii=False, indent=2))

    print('\n输出文件：')
    print(' -', YOLO_JSON_PATH)
    print(' -', YOLO_TXT_PATH)
    if SAVE_YOLO_ANNOTATED:
        print(' -', YOLO_ANNOTATED_PATH)
    if VISUALIZE_ENABLED:
        print(' -', FIG1_PATH)
        print(' -', FIG2_PATH)
        print(' -', FIG3_PATH)
    if WRITE_PLANNER_JSON_FILE:
        print(' -', PTZ_TARGETS_JSON_PATH)


if __name__ == '__main__':
    run_modeling()