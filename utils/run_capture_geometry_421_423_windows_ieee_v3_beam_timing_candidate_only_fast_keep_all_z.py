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
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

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

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 8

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


METRICS = [
    "valid_target_ratio", "avg_layer_count", "quality_satisfaction_rate",
    "candidate_count", "avg_candidate_size", "max_candidate_size", "candidate_validity_rate",
    "selected_snapshot_count", "greedy_snapshot_count", "exact_over_greedy_gain",
    "snapshot_reduction_ratio", "coverage_rate", "selected_overlap_ratio",
    "single_target_modeling_ms", "candidate_generation_ms", "organization_ms", "total_pipeline_ms",
    "raw_box_overlap_pair_ratio", "avg_zoom_span", "avg_mean_feasible_region_ratio",
]


def aggregate_mean_std(runs_df: pd.DataFrame) -> pd.DataFrame:
    agg_dict = {m: ["mean", "std"] for m in METRICS}
    grouped = runs_df.groupby(["N", "overlap_level"]).agg(agg_dict)
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index().sort_values(["N", "overlap_level"])
    for m in METRICS:
        grouped[f"{m}_std"] = grouped[f"{m}_std"].fillna(0.0)
    return grouped


def fmt_pm(mean_val: float, std_val: float, digits: int = 3) -> str:
    return f"{mean_val:.{digits}f} ± {std_val:.{digits}f}"



def select_paper_rows(summary_stats: pd.DataFrame, paper_counts: List[int]) -> pd.DataFrame:
    if not paper_counts:
        return summary_stats.copy()
    sub = summary_stats[summary_stats["N"].isin(paper_counts)].copy()
    if sub.empty:
        return summary_stats.copy()
    return sub.sort_values(["N", "overlap_level"]).reset_index(drop=True)


def write_paper_tables(summary_stats: pd.DataFrame, out_dir: str, paper_counts: List[int]):
    sub = select_paper_rows(summary_stats, paper_counts)

    rows_I, rows_II = [], []
    for _, r in sub.iterrows():
        rows_I.append({
            "N": int(r["N"]),
            "Overlap": r["overlap_level"],
            "Raw-box overlap ratio": fmt_pm(r["raw_box_overlap_pair_ratio_mean"], r["raw_box_overlap_pair_ratio_std"], 4),
            "Avg. feasible layers": fmt_pm(r["avg_layer_count_mean"], r["avg_layer_count_std"], 2),
            "Avg. zoom span": fmt_pm(r["avg_zoom_span_mean"], r["avg_zoom_span_std"], 2),
            "Modeling time (ms)": fmt_pm(r["single_target_modeling_ms_mean"], r["single_target_modeling_ms_std"], 2),
        })

        rows_II.append({
            "N": int(r["N"]),
            "Overlap": r["overlap_level"],
            "Selected snapshots": fmt_pm(r["selected_snapshot_count_mean"], r["selected_snapshot_count_std"], 2),
            "Reduction ratio": fmt_pm(r["snapshot_reduction_ratio_mean"], r["snapshot_reduction_ratio_std"], 4),
            "Selected-overlap ratio": fmt_pm(r["selected_overlap_ratio_mean"], r["selected_overlap_ratio_std"], 4),
            "Organization time (ms)": fmt_pm(r["organization_ms_mean"], r["organization_ms_std"], 2),
        })

    table_I = pd.DataFrame(rows_I)
    table_II = pd.DataFrame(rows_II)

    table_I.to_csv(os.path.join(out_dir, "table_I_single_target_modeling.csv"), index=False)
    table_II.to_csv(os.path.join(out_dir, "table_II_min_snapshot_organization.csv"), index=False)
    return table_I, table_II


def plot_main_results_part1(summary_stats: pd.DataFrame, out_dir: str):
    order = ["low", "medium", "high"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45))
    metrics = [
        ("candidate_count_mean", "Candidate count"),
        ("avg_candidate_size_mean", "Avg. candidate size"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for ov in order:
            sub = summary_stats[summary_stats["overlap_level"] == ov].sort_values("N")
            ax.plot(sub["N"], sub[col], marker="o", linewidth=1.0, markersize=3, label=ov)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Number of targets", fontsize=8)
        ax.set_ylabel("Mean value", fontsize=8)
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.tick_params(labelsize=7)
    axes[-1].legend(frameon=False, fontsize=7, ncol=1, handlelength=1.4)
    plt.tight_layout(pad=0.5, w_pad=0.8)
    plt.savefig(os.path.join(out_dir, "figure_2a_candidate_results.png"), bbox_inches="tight")
    plt.close(fig)


def plot_main_results_part2(summary_stats: pd.DataFrame, out_dir: str):
    order = ["low", "medium", "high"]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45))
    metrics = [
        ("selected_snapshot_count_mean", "Selected snapshots"),
        ("snapshot_reduction_ratio_mean", "Snapshot reduction ratio"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for ov in order:
            sub = summary_stats[summary_stats["overlap_level"] == ov].sort_values("N")
            ax.plot(sub["N"], sub[col], marker="o", linewidth=1.0, markersize=3, label=ov)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Number of targets", fontsize=8)
        ax.set_ylabel("Mean value", fontsize=8)
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.tick_params(labelsize=7)
    axes[-1].legend(frameon=False, fontsize=7, ncol=1, handlelength=1.4)
    plt.tight_layout(pad=0.5, w_pad=0.8)
    plt.savefig(os.path.join(out_dir, "figure_2b_snapshot_results.png"), bbox_inches="tight")
    plt.close(fig)


def plot_timing_results(summary_stats: pd.DataFrame, out_dir: str):
    order = ["low", "medium", "high"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45))
    metrics = [
        ("single_target_modeling_ms_mean", "Single-target modeling time (ms)"),
        ("candidate_generation_ms_mean", "Overlap solving time (ms)"),
        ("organization_ms_mean", "Capture-set organization time (ms)"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for ov in order:
            sub = summary_stats[summary_stats["overlap_level"] == ov].sort_values("N")
            ax.plot(sub["N"], sub[col], marker="o", linewidth=1.0, markersize=3, label=ov)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Number of targets", fontsize=8)
        ax.set_ylabel("Mean time (ms)", fontsize=8)
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.tick_params(labelsize=7)
    axes[-1].legend(frameon=False, fontsize=7, ncol=1, handlelength=1.4)
    plt.tight_layout(pad=0.5, w_pad=0.8)
    plt.savefig(os.path.join(out_dir, "figure_3_timing_results.png"), bbox_inches="tight")
    plt.close(fig)


def plot_representative_scenes_ieee(seed: int, out_dir: str, view_dict: Dict[str, float], rep_n: int = 100):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35))
    settings = [("low", rep_n), ("medium", rep_n), ("high", rep_n)]
    for ax, (ov, n) in zip(axes, settings):
        dets = generate_virtual_detections(n, ov, seed + hash(ov) % 10000, view_dict)
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = d["xyxy"]
            rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=0.6)
            ax.add_patch(rect)
        ax.set_xlim(0, CANVAS_W)
        ax.set_ylim(CANVAS_H, 0)
        # 修改标题，包含目标框数量
        ax.set_title(f"{ov.capitalize()} overlap (n={len(dets)})", fontsize=8)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    plt.tight_layout(pad=0.4, w_pad=0.5)
    plt.savefig(os.path.join(out_dir, "figure_1_representative_scenes.png"), bbox_inches="tight")
    plt.close(fig)


def write_plaintext_report(summary_stats: pd.DataFrame, table_I: pd.DataFrame, table_II: pd.DataFrame,
                           out_path: str, args):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("Capture Geometry Construction Results (IEEE-oriented export)")
        f.write("=" * 72 + "")
        f.write(f"FoV: ({args.fovx}, {args.fovy}) deg")
        f.write(f"snapshot_zoom: {args.snapshot_zoom}")
        f.write(f"target_counts: {args.target_counts}")
        f.write(f"paper_table_counts: {args.paper_table_counts}")
        f.write(f"scenes_per_setting: {args.scenes_per_setting}")
        f.write(f"beam_width: {args.beam_width}")
        f.write(f"beam_expand: {args.beam_expand}")

        f.write("Main-paper outputs:")
        f.write("- figure_1_representative_scenes.png")
        f.write("- figure_2a_candidate_results.png")
        f.write("- figure_2b_snapshot_results.png")
        f.write("- figure_3_timing_results.png")
        f.write("- table_I_single_target_modeling.csv")
        f.write("- table_II_min_snapshot_organization.csv")

        f.write("Table I: Single-target layered modeling validity")
        f.write(table_I.to_string(index=False))
        f.write("")

        f.write("Table II: Minimal-snapshot organization performance")
        f.write(table_II.to_string(index=False))
        f.write("")


def run_one_scene(n: int, overlap_level: str, seed: int, view_dict: Dict[str, float], snapshot_zoom: float):
    dets = generate_virtual_detections(n, overlap_level, seed, view_dict, snapshot_zoom=snapshot_zoom)
    t0 = time.perf_counter()
    models = build_models(dets, view_dict=view_dict, snapshot_zoom=snapshot_zoom)
    t1 = time.perf_counter()
    target_models = models["targets"]
    overlap_models = models["overlaps"]

    t_single_0 = time.perf_counter()
    for det in dets:
        box = det["xyxy"]
        zmin, zmax, _ = target_zoom_range_from_box(box, view_dict, snapshot_zoom)
        if zmin is None or zmax is None:
            continue
        layers = z_layers_including_exact_zmax(zmin, zmax, CAMERA_Z_STEP)
        z_values = sorted(set(layers))
        zoom_windows = get_zoom_windows_for_values(z_values, view_dict)
        for z in layers:
            _ = feasible_pixel_region_fast(box, z, zoom_windows, view_dict=view_dict)
    t_single_1 = time.perf_counter()

    t_cand_0 = time.perf_counter()
    _ = generate_adaptive_overlap_models([{
        "name": m["name"], "box": m["box"], "box_center": m.get("box_center", [0, 0]),
        "current_ratio": m.get("current_ratio", 0.0), "zmin": m.get("zmin", CAMERA_Z_MIN),
        "zmax": m.get("zmax", CAMERA_Z_MAX), "pixel_layers": m["pixel_layers"],
    } for m in target_models])
    t_cand_1 = time.perf_counter()

    t_org_0 = time.perf_counter()
    selection = select_min_cover_groups(models)
    t_org_1 = time.perf_counter()

    rng = random.Random(seed + 999)
    q_pass, q_total = sample_layer_quality_checks(target_models, rng)
    c_valid, c_total = candidate_validity_sampling(overlap_models, num_samples=20, seed=seed + 333)

    avg_layer_count = float(np.mean([len(m["pixel_layers"]) for m in target_models])) if target_models else 0.0
    avg_candidate_size = float(np.mean([len(c["members"]) for c in overlap_models])) if overlap_models else 0.0
    max_candidate_size = float(max([len(c["members"]) for c in overlap_models], default=0))
    solution = selection["solution"]
    sel_count = len(solution)
    cov = coverage_rate(solution, target_models)
    reduction_ratio = 1.0 - sel_count / max(len(target_models), 1)
    greedy_size = greedy_solution_size(models)

    row = {
        "N": n, "overlap_level": overlap_level, "seed": seed,
        "valid_target_ratio": len(target_models) / max(len(dets), 1),
        "avg_layer_count": avg_layer_count,
        "quality_satisfaction_rate": q_pass / q_total if q_total > 0 else 0.0,
        "candidate_count": float(len(overlap_models)),
        "avg_candidate_size": avg_candidate_size,
        "max_candidate_size": max_candidate_size,
        "candidate_validity_rate": c_valid / c_total if c_total > 0 else 0.0,
        "selected_snapshot_count": float(sel_count),
        "greedy_snapshot_count": float(greedy_size),
        "exact_over_greedy_gain": float(greedy_size - sel_count),
        "snapshot_reduction_ratio": reduction_ratio,
        "coverage_rate": cov,
        "selected_overlap_ratio": selected_overlap_ratio(solution),
        "single_target_modeling_ms": (t_single_1 - t_single_0) * 1000.0,
        "candidate_generation_ms": (t_cand_1 - t_cand_0) * 1000.0,
        "organization_ms": (t_org_1 - t_org_0) * 1000.0,
        "total_pipeline_ms": (t1 - t0) * 1000.0,
        "raw_box_overlap_pair_ratio": raw_box_overlap_pair_ratio(dets),
        "avg_zoom_span": mean_zoom_span(target_models),
        "avg_mean_feasible_region_ratio": mean_feasible_region_ratio(target_models),
    }
    return row, dets


def main():
    global BEAM_WIDTH, BEAM_EXPAND, MIN_IMAGING_RATIO, OVERLAP_LAYER_STRIDE, OVERLAP_COMPONENT_SEEDS, OVERLAP_EDGE_SEEDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot_zoom", type=float, default=1.0)
    parser.add_argument("--fovx", type=float, default=55.0)
    parser.add_argument("--fovy", type=float, default=31.0)
    # parser.add_argument("--target_counts", type=str, default="10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100")
    parser.add_argument("--target_counts", type=str, default="100")
    parser.add_argument("--scenes_per_setting", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260415)
    # parser.add_argument("--paper_table_counts", type=str, default="10,30,50,70,90")
    parser.add_argument("--paper_table_counts", type=str, default="100")
    parser.add_argument("--beam_width", type=int, default=DEFAULT_BEAM_WIDTH)
    parser.add_argument("--beam_expand", type=int, default=DEFAULT_BEAM_EXPAND)
    parser.add_argument("--min_imaging_ratio", type=float, default=MIN_IMAGING_RATIO)
    parser.add_argument("--overlap_layer_stride", type=int, default=DEFAULT_OVERLAP_LAYER_STRIDE)
    parser.add_argument("--overlap_component_seeds", type=int, default=DEFAULT_OVERLAP_COMPONENT_SEEDS)
    parser.add_argument("--overlap_edge_seeds", type=int, default=DEFAULT_OVERLAP_EDGE_SEEDS)
    parser.add_argument("--output_dir", type=str, default="./capture_geometry_exp_ieee_beam_keep")
    args = parser.parse_args()

    BEAM_WIDTH = int(args.beam_width)
    BEAM_EXPAND = int(args.beam_expand)
    MIN_IMAGING_RATIO = float(args.min_imaging_ratio)
    OVERLAP_LAYER_STRIDE = max(1, int(args.overlap_layer_stride))
    OVERLAP_COMPONENT_SEEDS = max(1, int(args.overlap_component_seeds))
    OVERLAP_EDGE_SEEDS = max(0, int(args.overlap_edge_seeds))

    view_dict = {"x": float(args.fovx), "y": float(args.fovy)}
    init_zoom_window_lut(view_dict)
    target_counts = [int(x) for x in args.target_counts.split(",") if x.strip()]
    overlap_levels = DEFAULT_OVERLAP_LEVELS
    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    base_seed = int(args.seed)
    total_jobs = len(target_counts) * len(overlap_levels) * args.scenes_per_setting
    job_idx = 0
    for n in target_counts:
        for ov in overlap_levels:
            for s in range(args.scenes_per_setting):
                seed = base_seed + 100000 * n + 1000 * overlap_levels.index(ov) + s
                job_idx += 1
                print(f"[{job_idx:03d}/{total_jobs:03d}] N={n:2d}, overlap={ov}, seed={seed}")
                row, dets = run_one_scene(n, ov, seed, view_dict, float(args.snapshot_zoom))
                rows.append(row)
                save_generated_boxes(dets, n, ov, s, args.output_dir)

    runs_df = pd.DataFrame(rows)
    summary_stats = aggregate_mean_std(runs_df)
    runs_csv = os.path.join(args.output_dir, "runs.csv")
    summary_csv = os.path.join(args.output_dir, "summary.csv")
    report_txt = os.path.join(args.output_dir, "README_results.txt")
    runs_df.to_csv(runs_csv, index=False)
    summary_stats.to_csv(summary_csv, index=False)

    paper_counts = [int(x) for x in args.paper_table_counts.split(",") if x.strip()]
    table_I, table_II = write_paper_tables(summary_stats, args.output_dir, paper_counts)
    plot_main_results_part1(summary_stats, args.output_dir)
    plot_main_results_part2(summary_stats, args.output_dir)
    plot_timing_results(summary_stats, args.output_dir)
    plot_representative_scenes_ieee(base_seed + 777, args.output_dir, view_dict)
    write_plaintext_report(summary_stats, table_I, table_II, report_txt, args)
    print("\nDone.")
    print(f"Output dir: {os.path.abspath(args.output_dir)}")
    print(f"Summary:    {summary_csv}")
    print(f"Runs:       {runs_csv}")
    print(f"Report:     {report_txt}")


if __name__ == "__main__":
    main()
