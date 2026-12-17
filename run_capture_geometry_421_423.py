
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Synthetic experiments for:
  4.2.1 Single-target layered modeling validity
  4.2.2 Overlap-feasible candidate generation
  4.2.3 Minimal-snapshot organization performance

This script is self-contained and follows the image-domain logic in your static_cap.py:
- target-wise zoom-range estimation
- layered feasible pixel-center region construction
- overlap-feasible candidate generation by layer-wise graph + maximal clique
- minimal-snapshot organization by forced selection + branch-and-bound

Usage examples
--------------
1) Simple fallback mode (no camera coefficients needed):
    python run_capture_geometry_421_423.py --mode simple

2) Camera mode with explicit coefficients:
    python run_capture_geometry_421_423.py --mode camera \
        --kh1 1.0 --kh2 -5.0 --kh3 0.2 \
        --kv1 1.0 --kv2 -5.0 --kv3 0.2

3) Camera mode with a JSON file:
    python run_capture_geometry_421_423.py --mode camera --camera_config camera_config.json

camera_config.json format
-------------------------
{
  "horizontal": {"k1": 1.0, "k2": -5.0, "k3": 0.2},
  "vertical":   {"k1": 1.0, "k2": -5.0, "k3": 0.2}
}

Outputs
-------
A folder containing:
- summary.csv
- runs.csv
- exp_421_single_target_metrics.png
- exp_422_candidate_metrics.png
- exp_423_snapshot_metrics.png
- exp_timing_metrics.png
- representative_virtual_scenes.png
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Tuple, Optional, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Global experiment settings
# -----------------------------
CANVAS_W = 2560
CANVAS_H = 1440

CAMERA_Z_MIN = 1.0
CAMERA_Z_MAX = 23.0
CAMERA_Z_STEP = 0.1
MIN_IMAGING_RATIO = 0.02

# Synthetic scene settings
DEFAULT_TARGET_COUNTS = [10, 20, 30, 40, 50]
DEFAULT_OVERLAP_LEVELS = ["low", "medium", "high"]
DEFAULT_SCENES_PER_SETTING = 20
DEFAULT_RANDOM_SEED = 20260415

# Visualization
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 220
plt.rcParams["font.size"] = 10


# -----------------------------
# Camera config / zoom mapping
# -----------------------------
@dataclass
class CameraConfig:
    kh1: float
    kh2: float
    kh3: float
    kv1: float
    kv2: float
    kv3: float


def load_camera_config(args) -> Optional[CameraConfig]:
    if args.mode == "simple":
        return None

    if args.camera_config:
        with open(args.camera_config, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        return CameraConfig(
            kh1=float(cfg["horizontal"]["k1"]),
            kh2=float(cfg["horizontal"]["k2"]),
            kh3=float(cfg["horizontal"]["k3"]),
            kv1=float(cfg["vertical"]["k1"]),
            kv2=float(cfg["vertical"]["k2"]),
            kv3=float(cfg["vertical"]["k3"]),
        )

    needed = [args.kh1, args.kh2, args.kh3, args.kv1, args.kv2, args.kv3]
    if all(v is not None for v in needed):
        return CameraConfig(
            kh1=float(args.kh1), kh2=float(args.kh2), kh3=float(args.kh3),
            kv1=float(args.kv1), kv2=float(args.kv2), kv3=float(args.kv3),
        )

    raise ValueError(
        "Camera mode requires either --camera_config or all six coefficients "
        "(--kh1 --kh2 --kh3 --kv1 --kv2 --kv3)."
    )


def clip_z(z: float) -> float:
    return max(CAMERA_Z_MIN, min(CAMERA_Z_MAX, float(z)))


def box_geometry(box: List[float]) -> Tuple[float, float, float, float, float, float, float, float]:
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return x1, y1, x2, y2, w, h, cx, cy


def translate_Z_camera(length: float, height: float, viewing_angle_dict: Dict[str, float],
                       cfg: CameraConfig, canvas_w=CANVAS_W, canvas_h=CANVAS_H) -> float:
    """Equivalent to translate_z.translate_Z() + onviftosdk_z()."""
    length = max(float(length), 1.0)
    height = max(float(height), 1.0)

    fovh_need = np.rad2deg(
        2 * np.arctan((length / float(canvas_w)) * np.tan(np.deg2rad(viewing_angle_dict["x"] / 2.0)))
    )
    fovv_need = np.rad2deg(
        2 * np.arctan((height / float(canvas_h)) * np.tan(np.deg2rad(viewing_angle_dict["y"] / 2.0)))
    )

    eps = 1e-6
    fovh_need = max(fovh_need, cfg.kh1 + eps)
    fovv_need = max(fovv_need, cfg.kv1 + eps)

    z1 = (cfg.kh2 / (np.log(fovh_need / cfg.kh1))) - cfg.kh3
    z2 = (cfg.kv2 / (np.log(fovv_need / cfg.kv1))) - cfg.kv3
    z_onvif = min(z1, z2)

    # onvif -> sdk, same as translate_z.py
    z_sdk = 22 * z_onvif + 1
    return clip_z(float(z_sdk))


def zoom_window_simple(z: float, canvas_w=CANVAS_W, canvas_h=CANVAS_H) -> Tuple[float, float]:
    """Fallback mode if no camera coefficients are available."""
    z = max(float(z), 1.0)
    return float(canvas_w / z), float(canvas_h / z)


def zoom_window_camera(z: float, viewing_angle_dict: Dict[str, float], cfg: CameraConfig,
                       canvas_w=CANVAS_W, canvas_h=CANVAS_H) -> Tuple[float, float]:
    """Inverse numeric mapping, following static_cap.inverse_translate_Z_numeric()."""
    aspect = canvas_h / canvas_w
    lo = max(8.0, canvas_w * 0.005)
    hi = float(canvas_w)

    def f(win_w: float) -> float:
        win_h = win_w * aspect
        return translate_Z_camera(win_w, win_h, viewing_angle_dict, cfg, canvas_w, canvas_h)

    z_lo = f(lo)
    z_hi = f(hi)

    if not (z_hi <= z <= z_lo or z_lo <= z <= z_hi):
        if abs(z - z_hi) <= abs(z - z_lo):
            return float(hi), float(hi * aspect)
        return float(lo), float(lo * aspect)

    left, right = lo, hi
    for _ in range(60):
        mid = (left + right) / 2.0
        z_mid = f(mid)
        if z_mid > z:
            left = mid
        else:
            right = mid

    win_w = (left + right) / 2.0
    return float(win_w), float(win_w * aspect)


def translate_Z(length: float, height: float, viewing_angle_dict: Dict[str, float],
                cfg: Optional[CameraConfig], canvas_w=CANVAS_W, canvas_h=CANVAS_H) -> float:
    if cfg is None:
        aspect = canvas_h / canvas_w
        w_by_ratio = math.sqrt((length * height) / max(aspect, 1e-9))
        z = canvas_w / max(w_by_ratio, 1.0)
        return clip_z(z)
    return translate_Z_camera(length, height, viewing_angle_dict, cfg, canvas_w, canvas_h)


def inverse_translate_Z(z: float, viewing_angle_dict: Dict[str, float], cfg: Optional[CameraConfig],
                        canvas_w=CANVAS_W, canvas_h=CANVAS_H) -> Tuple[float, float]:
    if cfg is None:
        return zoom_window_simple(z, canvas_w, canvas_h)
    return zoom_window_camera(z, viewing_angle_dict, cfg, canvas_w, canvas_h)


# -----------------------------
# Core modeling logic
# -----------------------------
def target_zoom_range_from_box(
    box: List[float],
    view_dict: Dict[str, float],
    snapshot_zoom: float,
    cfg: Optional[CameraConfig],
    canvas_w=CANVAS_W,
    canvas_h=CANVAS_H,
    min_ratio=MIN_IMAGING_RATIO,
) -> Tuple[Optional[float], Optional[float], float]:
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
        zmin = translate_Z(fov_max_w, fov_max_h, view_dict, cfg, canvas_w, canvas_h)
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

    zmax = translate_Z(fov_min_w, fov_min_h, view_dict, cfg, canvas_w, canvas_h)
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


def feasible_pixel_region(box: List[float], z: float, zoom_windows: Dict[float, Tuple[float, float]]):
    wz, hz = zoom_windows[float(z)]
    _, _, _, _, w, h, cx, cy = box_geometry(box)

    half_range_x = (wz - w) / 2.0
    half_range_y = (hz - h) / 2.0
    if half_range_x < 0 or half_range_y < 0:
        return None

    return (
        float(cx - half_range_x),
        float(cx + half_range_x),
        float(cy - half_range_y),
        float(cy + half_range_y),
    )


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
        bron_kerbosch_pivot(
            R | {v},
            P & neighbors.get(v, set()),
            X & neighbors.get(v, set()),
            neighbors,
            out_cliques
        )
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
    return {
        "name": "&".join(member_key),
        "members": list(member_key),
        "pixel_layers": {float(z): pixel_layers[z] for z in z_list},
        "layer_count": len(z_list),
        "mean_area": mean_area,
        "best_z": best_z,
        "quality": 1.0,
        "layer_keep": 1.0,
        "area_keep": 1.0,
        "group_score": float(len(member_key)),
    }


def dedup_candidates_keep_all_layers(candidates: List[dict]) -> List[dict]:
    merged = {}
    for cand in candidates:
        key = tuple(sorted(cand["members"]))
        pixel_layers = cand.get("pixel_layers", {})
        if not pixel_layers:
            continue

        if key not in merged:
            merged[key] = {
                "name": "&".join(key),
                "members": list(key),
                "pixel_layers": {float(z): region for z, region in pixel_layers.items()},
            }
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
        item.update({
            "layer_count": len(z_list),
            "mean_area": mean_area,
            "best_z": float(min(z_list)),
            "quality": 1.0,
            "layer_keep": 1.0,
            "area_keep": 1.0,
            "group_score": float(len(key)),
        })
        out.append(item)
    return out


def prune_subset_candidates(overlap_models: List[dict]) -> List[dict]:
    kept = []
    models = sorted(
        overlap_models,
        key=lambda m: (-len(m["members"]), float(m.get("best_z", CAMERA_Z_MAX)), m["name"])
    )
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

    candidates = []
    name_to_model = {m["name"]: m for m in target_models}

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
            candidates.append(make_overlap_record_from_members(clique, pixel_layers))

    candidates = dedup_candidates_keep_all_layers(candidates)
    candidates = prune_subset_candidates(candidates)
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
                "pixel_layers": t["pixel_layers"],
                "is_single": True,
                "best_z": min(t["pixel_layers"].keys()) if t.get("pixel_layers") else CAMERA_Z_MAX
            })

    best = {}
    for c in candidates:
        key = tuple(sorted(c["members"]))
        z = float(c.get("best_z", CAMERA_Z_MAX))
        if key not in best:
            best[key] = c
        else:
            old = best[key]
            old_z = float(old.get("best_z", CAMERA_Z_MAX))
            if z < old_z - 1e-9:
                best[key] = c
    candidates = list(best.values())
    candidates.sort(key=lambda m: (-len(m["members"]), float(m.get("best_z", CAMERA_Z_MAX)), m["name"]))
    return candidates


def choose_branch_target(uncovered: Set[str], candidates: List[dict]):
    best_t = None
    best_count = None
    for t in sorted(uncovered):
        cnt = 0
        for c in candidates:
            if t in c["members"]:
                cnt += 1
        if best_count is None or cnt < best_count:
            best_count = cnt
            best_t = t
    return best_t, best_count if best_count is not None else 0


def greedy_cover_upper_bound(uncovered: Set[str], candidates: List[dict]):
    uncovered = set(uncovered)
    chosen = []
    pool = list(candidates)
    while uncovered:
        best = None
        best_gain = -1
        best_z = CAMERA_Z_MAX
        for c in pool:
            gain = len(uncovered & set(c["members"]))
            if gain > best_gain:
                best = c
                best_gain = gain
                best_z = float(c.get("best_z", CAMERA_Z_MAX))
            elif gain == best_gain and gain > 0:
                z = float(c.get("best_z", CAMERA_Z_MAX))
                if len(c["members"]) > len(best["members"]):
                    best = c
                    best_z = z
                elif len(c["members"]) == len(best["members"]) and z < best_z:
                    best = c
                    best_z = z
        if best is None or best_gain <= 0:
            break
        chosen.append(best)
        uncovered -= set(best["members"])
        pool = [c for c in pool if len(uncovered & set(c["members"])) > 0]
    return chosen if not uncovered else None


def lower_bound_cover(uncovered: Set[str], candidates: List[dict]) -> int:
    if not uncovered:
        return 0
    max_cover = 0
    for c in candidates:
        max_cover = max(max_cover, len(uncovered & set(c["members"])))
    if max_cover <= 0:
        return 10 ** 9
    return int(math.ceil(len(uncovered) / float(max_cover)))


def select_forced_groups(uncovered: Set[str], candidates: List[dict]):
    selected = []
    uncovered = set(uncovered)
    candidates = list(candidates)

    while True:
        forced = []
        for t in sorted(uncovered):
            hit = [c for c in candidates if t in c["members"]]
            if len(hit) == 1:
                forced.append(hit[0])

        if not forced:
            break

        unique_forced = []
        seen = set()
        for c in forced:
            key = tuple(sorted(c["members"]))
            if key not in seen:
                seen.add(key)
                unique_forced.append(c)

        for c in unique_forced:
            selected.append(c)
            uncovered -= set(c["members"])

        candidates = [c for c in candidates if len(uncovered & set(c["members"])) > 0]

    return selected, uncovered, candidates


def remove_redundant_groups(solution: List[dict], all_targets: List[str]) -> List[dict]:
    solution = list(solution)
    changed = True
    all_targets = set(all_targets)
    while changed:
        changed = False
        for i in range(len(solution)):
            trial = solution[:i] + solution[i + 1:]
            covered = set()
            for c in trial:
                covered.update(c["members"])
            if covered >= all_targets:
                solution = trial
                changed = True
                break
    return solution


def branch_and_bound_min_cover(uncovered: Set[str], candidates: List[dict]):
    greedy_sol = greedy_cover_upper_bound(uncovered, candidates)
    best_solution = list(greedy_sol) if greedy_sol is not None else None
    best_len = len(best_solution) if best_solution is not None else 10 ** 9

    def dfs(uncovered_set: Set[str], candidate_pool: List[dict], partial: List[dict]):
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

        branch_candidates = [c for c in candidate_pool if target in c["members"]]
        branch_candidates.sort(
            key=lambda c: (
                -len(uncovered_set & set(c["members"])),
                -len(c["members"]),
                float(c.get("best_z", CAMERA_Z_MAX)),
                c["name"],
            )
        )

        for c in branch_candidates:
            new_uncovered = uncovered_set - set(c["members"])
            new_partial = partial + [c]
            if len(new_partial) >= best_len:
                continue
            new_pool = [x for x in candidate_pool if len(new_uncovered & set(x["members"])) > 0]
            dfs(new_uncovered, new_pool, new_partial)

    dfs(set(uncovered), list(candidates), [])
    return best_solution


def select_min_cover_groups(models: dict) -> dict:
    target_models = models.get("targets", [])
    all_targets = sorted(t["name"] for t in target_models)
    uncovered = set(all_targets)
    candidates = build_cover_candidates(models)

    forced, uncovered, candidates = select_forced_groups(uncovered, candidates)
    if uncovered:
        core_solution = branch_and_bound_min_cover(uncovered, candidates)
        if core_solution is None:
            core_solution = greedy_cover_upper_bound(uncovered, candidates) or []
    else:
        core_solution = []

    solution = forced + core_solution
    solution = remove_redundant_groups(solution, all_targets)

    selected_overlaps = []
    selected_targets = []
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


def build_models(dets: List[dict], view_dict: Dict[str, float], snapshot_zoom: float, cfg: Optional[CameraConfig]) -> dict:
    target_models = []
    global_z_min = CAMERA_Z_MAX
    global_z_max = CAMERA_Z_MIN

    target_specs = []
    for idx, det in enumerate(dets):
        box = det["xyxy"]
        zmin, zmax, current_ratio = target_zoom_range_from_box(
            box=box,
            view_dict=view_dict,
            snapshot_zoom=snapshot_zoom,
            cfg=cfg,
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
    zoom_windows = {float(z): inverse_translate_Z(float(z), view_dict, cfg, CANVAS_W, CANVAS_H) for z in z_values}

    for spec in target_specs:
        det = spec["det"]
        box = spec["box"]
        pixel_layers = {}
        for z in spec["layers"]:
            region = feasible_pixel_region(box, z, zoom_windows)
            if region is not None:
                pixel_layers[float(z)] = region

        if not pixel_layers:
            continue

        z_keys = sorted(pixel_layers.keys())
        global_z_min = min(global_z_min, z_keys[0])
        global_z_max = max(global_z_max, z_keys[-1])

        target_models.append({
            "name": f"T{spec['idx']}",
            "box": box,
            "box_center": det["box_center"],
            "current_ratio": spec["current_ratio"],
            "zmin": spec["zmin"],
            "zmax": spec["zmax"],
            "pixel_layers": pixel_layers,
        })

    overlap_models = generate_adaptive_overlap_models(target_models)

    if global_z_min > global_z_max:
        global_z_min, global_z_max = CAMERA_Z_MIN, CAMERA_Z_MAX

    return {
        "targets": target_models,
        "overlaps": overlap_models,
        "global_z_min": global_z_min,
        "global_z_max": global_z_max,
    }


# -----------------------------
# Synthetic virtual detections
# -----------------------------
def sample_box_size(rng: random.Random) -> Tuple[float, float]:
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


def generate_virtual_detections(n: int, overlap_level: str, seed: int) -> List[dict]:
    rng = random.Random(seed)
    dets = []

    if overlap_level == "low":
        cluster_count = max(3, min(6, n // 6 + 2))
        sigma_x, sigma_y = 120, 90
    elif overlap_level == "medium":
        cluster_count = max(2, min(4, n // 10 + 1))
        sigma_x, sigma_y = 85, 65
    else:
        cluster_count = max(2, min(3, n // 18 + 1))
        sigma_x, sigma_y = 55, 45

    margin_x, margin_y = 180, 150
    centers = []
    for _ in range(cluster_count):
        centers.append((
            rng.uniform(margin_x, CANVAS_W - margin_x),
            rng.uniform(margin_y, CANVAS_H - margin_y),
        ))

    attempts = 0
    while len(dets) < n and attempts < 50000:
        attempts += 1
        ccx, ccy = centers[rng.randrange(len(centers))]
        cx = rng.gauss(ccx, sigma_x)
        cy = rng.gauss(ccy, sigma_y)
        w, h = sample_box_size(rng)
        box = make_box(cx, cy, w, h)
        if box is None:
            continue

        x1, y1, x2, y2 = box
        dets.append({
            "xyxy": [x1, y1, x2, y2],
            "conf": 1.0,
            "cls": 0,
            "name": "synthetic",
            "box_center": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
        })

    if len(dets) < n:
        raise RuntimeError(f"Only generated {len(dets)} / {n} boxes for overlap={overlap_level}")
    return dets


# -----------------------------
# Metrics
# -----------------------------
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
    target_names = sorted(t["name"] for t in models["targets"])
    candidates = build_cover_candidates(models)
    sol = greedy_cover_upper_bound(set(target_names), candidates)
    return len(sol) if sol is not None else len(target_names)


def candidate_validity_sampling(overlap_models: List[dict], num_samples: int, seed: int) -> Tuple[int, int]:
    """
    Internal consistency check for candidates:
    randomly sample candidate groups and verify they have at least one non-empty common layer.
    """
    rng = random.Random(seed)
    if not overlap_models:
        return 0, 0
    chosen = rng.sample(overlap_models, k=min(num_samples, len(overlap_models)))
    valid = sum(1 for c in chosen if len(c.get("pixel_layers", {})) > 0)
    return valid, len(chosen)


# -----------------------------
# Plots
# -----------------------------
def plot_metric_lines(summary: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    order = ["low", "medium", "high"]

    # 4.2.1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metrics = [
        ("valid_target_ratio", "Valid target ratio"),
        ("avg_layer_count", "Avg. feasible layer count"),
        ("quality_satisfaction_rate", "Quality satisfaction rate"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for ov in order:
            sub = summary[summary["overlap_level"] == ov].sort_values("N")
            ax.plot(sub["N"], sub[col], marker="o", label=ov)
        ax.set_title(title)
        ax.set_xlabel("Number of targets")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Value")
    axes[-1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp_421_single_target_metrics.png"))
    plt.close(fig)

    # 4.2.2
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metrics = [
        ("candidate_count", "Candidate count"),
        ("avg_candidate_size", "Avg. candidate size"),
        ("candidate_validity_rate", "Candidate validity rate"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for ov in order:
            sub = summary[summary["overlap_level"] == ov].sort_values("N")
            ax.plot(sub["N"], sub[col], marker="o", label=ov)
        ax.set_title(title)
        ax.set_xlabel("Number of targets")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Value")
    axes[-1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp_422_candidate_metrics.png"))
    plt.close(fig)

    # 4.2.3
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metrics = [
        ("selected_snapshot_count", "Selected snapshots"),
        ("snapshot_reduction_ratio", "Snapshot reduction ratio"),
        ("coverage_rate", "Coverage rate"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for ov in order:
            sub = summary[summary["overlap_level"] == ov].sort_values("N")
            ax.plot(sub["N"], sub[col], marker="o", label=ov)
        ax.set_title(title)
        ax.set_xlabel("Number of targets")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Value")
    axes[-1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp_423_snapshot_metrics.png"))
    plt.close(fig)

    # timing
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metrics = [
        ("single_target_modeling_ms", "Single-target modeling time (ms)"),
        ("candidate_generation_ms", "Candidate generation time (ms)"),
        ("organization_ms", "Organization time (ms)"),
    ]
    for ax, (col, title) in zip(axes, metrics):
        for ov in order:
            sub = summary[summary["overlap_level"] == ov].sort_values("N")
            ax.plot(sub["N"], sub[col], marker="o", label=ov)
        ax.set_title(title)
        ax.set_xlabel("Number of targets")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Time (ms)")
    axes[-1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp_timing_metrics.png"))
    plt.close(fig)


def plot_representative_scenes(seed: int, out_dir: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    settings = [("low", 30), ("medium", 30), ("high", 30)]
    for ax, (ov, n) in zip(axes, settings):
        dets = generate_virtual_detections(n, ov, seed + hash(ov) % 10000)
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = d["xyxy"]
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=0.9)
            ax.add_patch(rect)
        ax.set_xlim(0, CANVAS_W)
        ax.set_ylim(CANVAS_H, 0)
        ax.set_title(f"{ov.capitalize()} overlap, N={n}")
        ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "representative_virtual_scenes.png"))
    plt.close(fig)


# -----------------------------
# Main experiment routine
# -----------------------------
def run_one_scene(
    n: int,
    overlap_level: str,
    seed: int,
    view_dict: Dict[str, float],
    snapshot_zoom: float,
    cfg: Optional[CameraConfig],
) -> dict:
    dets = generate_virtual_detections(n, overlap_level, seed)

    t0 = time.perf_counter()
    models = build_models(dets, view_dict=view_dict, snapshot_zoom=snapshot_zoom, cfg=cfg)
    t1 = time.perf_counter()

    target_models = models["targets"]
    overlap_models = models["overlaps"]

    # Approximate split timing by rerunning isolated portions for reporting
    # 1) target-wise layered modeling only
    t_single_0 = time.perf_counter()
    tmp_target_models = []
    for idx, det in enumerate(dets):
        box = det["xyxy"]
        zmin, zmax, current_ratio = target_zoom_range_from_box(box, view_dict, snapshot_zoom, cfg)
        if zmin is None or zmax is None:
            continue
        layers = z_layers_including_exact_zmax(zmin, zmax, CAMERA_Z_STEP)
        z_values = sorted(set(layers))
        zoom_windows = {float(z): inverse_translate_Z(float(z), view_dict, cfg, CANVAS_W, CANVAS_H) for z in z_values}
        pixel_layers = {}
        for z in layers:
            region = feasible_pixel_region(box, z, zoom_windows)
            if region is not None:
                pixel_layers[float(z)] = region
        if pixel_layers:
            tmp_target_models.append({"name": f"T{idx}", "box": box, "pixel_layers": pixel_layers})
    t_single_1 = time.perf_counter()

    # 2) candidate generation only
    t_cand_0 = time.perf_counter()
    cand_models = generate_adaptive_overlap_models([
        {
            "name": m["name"],
            "box": m["box"],
            "box_center": m.get("box_center", [0, 0]),
            "current_ratio": m.get("current_ratio", 0.0),
            "zmin": m.get("zmin", CAMERA_Z_MIN),
            "zmax": m.get("zmax", CAMERA_Z_MAX),
            "pixel_layers": m["pixel_layers"],
        }
        for m in target_models
    ])
    t_cand_1 = time.perf_counter()

    # 3) organization only
    t_org_0 = time.perf_counter()
    selection = select_min_cover_groups(models)
    t_org_1 = time.perf_counter()

    rng = random.Random(seed + 999)
    q_pass, q_total = sample_layer_quality_checks(target_models, rng)
    c_valid, c_total = candidate_validity_sampling(overlap_models, num_samples=20, seed=seed + 333)

    avg_layer_count = float(np.mean([len(m["pixel_layers"]) for m in target_models])) if target_models else 0.0
    avg_candidate_size = float(np.mean([len(c["members"]) for c in overlap_models])) if overlap_models else 0.0
    max_candidate_size = int(max([len(c["members"]) for c in overlap_models], default=0))

    solution = selection["solution"]
    sel_count = len(solution)
    cov = coverage_rate(solution, target_models)
    reduction_ratio = 1.0 - sel_count / max(len(target_models), 1)
    greedy_size = greedy_solution_size(models)

    return {
        "N": n,
        "overlap_level": overlap_level,
        "seed": seed,
        "valid_target_ratio": len(target_models) / max(len(dets), 1),
        "avg_layer_count": avg_layer_count,
        "quality_satisfaction_rate": q_pass / q_total if q_total > 0 else 0.0,
        "candidate_count": len(overlap_models),
        "avg_candidate_size": avg_candidate_size,
        "max_candidate_size": max_candidate_size,
        "candidate_validity_rate": c_valid / c_total if c_total > 0 else 0.0,
        "selected_snapshot_count": sel_count,
        "greedy_snapshot_count": greedy_size,
        "snapshot_reduction_ratio": reduction_ratio,
        "coverage_rate": cov,
        "selected_overlap_ratio": selected_overlap_ratio(solution),
        "single_target_modeling_ms": (t_single_1 - t_single_0) * 1000.0,
        "candidate_generation_ms": (t_cand_1 - t_cand_0) * 1000.0,
        "organization_ms": (t_org_1 - t_org_0) * 1000.0,
        "total_pipeline_ms": (t1 - t0) * 1000.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simple", "camera"], default="simple",
                        help="simple: no camera coefficients required; camera: use calibrated FoV-zoom mapping")
    parser.add_argument("--camera_config", type=str, default=None,
                        help="Path to camera_config.json")
    parser.add_argument("--kh1", type=float, default=None)
    parser.add_argument("--kh2", type=float, default=None)
    parser.add_argument("--kh3", type=float, default=None)
    parser.add_argument("--kv1", type=float, default=None)
    parser.add_argument("--kv2", type=float, default=None)
    parser.add_argument("--kv3", type=float, default=None)

    parser.add_argument("--snapshot_zoom", type=float, default=1.0)
    parser.add_argument("--fovx", type=float, default=55.0, help="Wide-view horizontal FoV in degrees")
    parser.add_argument("--fovy", type=float, default=31.0, help="Wide-view vertical FoV in degrees")

    parser.add_argument("--target_counts", type=str, default="10,20,30,40,50")
    parser.add_argument("--scenes_per_setting", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--output_dir", type=str, default="./capture_geometry_exp")

    args = parser.parse_args()
    cfg = load_camera_config(args)

    view_dict = {"x": float(args.fovx), "y": float(args.fovy)}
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
                row = run_one_scene(
                    n=n,
                    overlap_level=ov,
                    seed=seed,
                    view_dict=view_dict,
                    snapshot_zoom=float(args.snapshot_zoom),
                    cfg=cfg,
                )
                rows.append(row)

    runs_df = pd.DataFrame(rows)
    summary = (
        runs_df
        .groupby(["N", "overlap_level"], as_index=False)
        .agg({
            "valid_target_ratio": "mean",
            "avg_layer_count": "mean",
            "quality_satisfaction_rate": "mean",
            "candidate_count": "mean",
            "avg_candidate_size": "mean",
            "max_candidate_size": "mean",
            "candidate_validity_rate": "mean",
            "selected_snapshot_count": "mean",
            "greedy_snapshot_count": "mean",
            "snapshot_reduction_ratio": "mean",
            "coverage_rate": "mean",
            "selected_overlap_ratio": "mean",
            "single_target_modeling_ms": "mean",
            "candidate_generation_ms": "mean",
            "organization_ms": "mean",
            "total_pipeline_ms": "mean",
        })
        .sort_values(["N", "overlap_level"])
    )

    runs_csv = os.path.join(args.output_dir, "runs.csv")
    summary_csv = os.path.join(args.output_dir, "summary.csv")
    runs_df.to_csv(runs_csv, index=False)
    summary.to_csv(summary_csv, index=False)

    plot_metric_lines(summary, args.output_dir)
    plot_representative_scenes(base_seed + 777, args.output_dir)

    # markdown report
    report_path = os.path.join(args.output_dir, "README_results.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Capture Geometry Construction Synthetic Experiment Results\n\n")
        f.write(f"- mode: `{args.mode}`\n")
        f.write(f"- FoV: ({args.fovx}, {args.fovy}) deg\n")
        f.write(f"- snapshot_zoom: {args.snapshot_zoom}\n")
        f.write(f"- target_counts: {target_counts}\n")
        f.write(f"- scenes_per_setting: {args.scenes_per_setting}\n\n")
        f.write("## Files\n")
        f.write("- summary.csv\n")
        f.write("- runs.csv\n")
        f.write("- exp_421_single_target_metrics.png\n")
        f.write("- exp_422_candidate_metrics.png\n")
        f.write("- exp_423_snapshot_metrics.png\n")
        f.write("- exp_timing_metrics.png\n")
        f.write("- representative_virtual_scenes.png\n\n")
        f.write("## Summary table\n\n")
        f.write(summary.to_markdown(index=False))

    print("\nDone.")
    print(f"Output dir: {os.path.abspath(args.output_dir)}")
    print(f"Summary:    {summary_csv}")
    print(f"Runs:       {runs_csv}")
    print(f"Report:     {report_path}")


if __name__ == "__main__":
    main()
