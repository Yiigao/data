# -*- coding: utf-8 -*-
"""第 4.3 节实验日志后处理。修改顶部路径与绘图参数后，可在 PyCharm 直接运行。

依赖: python -m pip install numpy scipy matplotlib
示例: python ptz43_analysis.py --input-dir ./N10-100_S5_R5_20261105_160309
输入目录应包含 config.json、run_results.csv 和 camera/，也兼容旧版平铺导出。
各相机批次读取 schedule.json 和 measurements.csv；重复任务优先保留成功，
成功状态相同则保留较新的批次。取舍记录见 data/camera_dedup.csv。
曲线先对同一场景的重复运行取均值，再按场景汇总；建模按方法统计，每方法每场景仅计一次。
默认输出三张绝对时间图及建模、视点和配对统计表。
规划时间只读取规划器/求解器时间。三张图统一圆点标记，以颜色和线型辨认方法。
每条绝对值曲线汇总该方法的完整场景记录，样本数与原始数值见 data/plot_points.csv。
配对效应另按相同场景统计，见 data/paired_effects.csv 和 data/scene_pairs.csv。
"""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path, PureWindowsPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, MultipleLocator, NullFormatter
import numpy as np
from scipy.stats import binomtest


# ==================== 用户设置 ====================
SCRIPT_DIR = Path(__file__).resolve().parent
# 可设为正式实验根目录，或用 --input-dir 传入。None 时从脚本和工作目录查找。
INPUT_DIR = "ptz_review_experiments/review_v1/formal/N10-100_S5_R5_20261105_160309"  # 例如 Path(r"D:\ptz_review_experiments\review_v1\formal\N10-100_S5_R5_20261105_160309")
OUTPUT_DIR = SCRIPT_DIR / "ptz43_output"

# 仅用于兼容旧版把两批文件平铺导出的目录。
FLAT_INPUT_FILES = {
    "config": "config(3).json",
    "planning": "run_results(3).csv",
    "first_camera": "measurements(1).csv",
    "first_schedule": "schedule(1).json",
    "second_camera": "measurements.csv",
    "second_schedule": "schedule.json",
}
REPLAY_PLANNER_REPEAT = 0
REPLAY_REPEATS = (0, 1)
BOOTSTRAP_REPEATS = None       # None 使用实验 config 的重采样次数
TARGET_COUNTS = None           # None 从日志读取；也可设为 (10, 20, 30, ...)
OVERLAPS = ("low", "medium", "high")

FIGURE_SIZE = (7.25, 2.65)     # 英寸；低、中、高重叠并排
FORMATS = ("pdf", "svg", "png")
PNG_DPI = 600
FONT_FAMILY = "DejaVu Sans"    # 如有 Times New Roman，也可直接改为该字体
FONT_SIZE = 8.5
TICK_FONT_SIZE = 7.2
LEGEND_FONT_SIZE = 7.1
LINE_WIDTH = .95
MARKER_SIZE = 2.8
# 只控制线条的不透明度；标记颜色保持实色，误差棒独立绘制。
TREND_LINE_OPACITY = 0.9
# 场景均值曲线的波动口径。规划时间跨度大且采用对数轴，使用场景最小–最大值。
VARIABILITY = {
    "modeling_time": "sd",
    "path_point_count": "sd",
    "planning_time": "range",
    "predicted_execution_time": "sd",
    "measured_execution_time": "sd",
}
Y_LIMITS = {}                 # 例 {"planning_time": (0.001, 120)}
SHOW_SCENE_COUNTS = False
EXPORT_ABSOLUTE_TRENDS = False
MAX_X_TICKS = 4
# 线性时间图的主、次刻度间隔，单位为秒。
EXECUTION_MAJOR_TICK_S = {"predicted_execution_time": 10, "measured_execution_time": 20}
EXECUTION_MINOR_TICK_S = 5
EXPORT_GAIN_FIGURES = False
TABLE_DECIMALS = {
    "viewpoint_count": 2,
    "planning_s": 3,
    "predicted_execution_s": 2,
    "measured_execution_s": 2,
}
# =================================================

NAMES = {
    "Full": "PTZ-NOVA",
    "No-grouping": "PTZ-NOVA (ungrouped)",
    "Geometry-cost": "PTZ-NOVA (Euclidean cost)",
    "OGSOA-GRO": "OGSOA-GRO",
    "Original-Greedy": "Target-wise Greedy",
    "CETSP-fixed": "CETSP-MILP (fixed cover)",
    "CETSP-joint": "CETSP-MILP (joint cover)",
}
REFERENCES = list(NAMES)[5:]
PLAN_METRICS = ("modeling_s", "viewpoint_count", "predicted_execution_s")


BASELINES = ("OGSOA-GRO", "Original-Greedy", "No-grouping", "Geometry-cost",
             "CETSP-fixed", "CETSP-joint")
METHODS = ("Full", *BASELINES)
MAIN_METHODS = METHODS[:3]
JOINT = "CETSP-joint"
PLOT_BASELINES = ("No-grouping", "Geometry-cost", "OGSOA-GRO", "Original-Greedy",
                  "CETSP-fixed", JOINT)
STYLES = {
    "Full": ("#174B79", "-"),
    "OGSOA-GRO": ("#2E755C", (0, (5, 2))),
    "Original-Greedy": ("#6D528C", ":"),
    "No-grouping": ("#AA541D", "-."),
    "Geometry-cost": ("#38859A", "--"),
    "CETSP-fixed": ("#8A741A", (0, (4, 1.5, 1, 1.5))),
    JOINT: ("#A4466C", "None"),
}
LEGEND_NAMES = NAMES
INK = "#172431"
MUTED = "#4B5661"
GRID = "#E1E6EA"
SPINE = "#84909A"
PLANNING_REPEAT_METRICS = ("viewpoint_count", "planning_s", "predicted_execution_s")
FIGURES = (
    ("planning", "modeling_s", "modeling_time", "Modeling time (s)", True),
    ("planning", "viewpoint_count", "path_point_count", "Capture viewpoints", True),
    ("planning", "planning_s", "planning_time", "Planning computation time (s)", True),
    ("planning", "predicted_execution_s", "predicted_execution_time",
     "Model-predicted\nexecution time (s)", False),
    ("replay", "measured_execution_s", "measured_execution_time",
     "Camera-measured\nexecution time (s)", False),
)
PAIR_FIELDS = (
    ("planning", "viewpoint_count", "Viewpoints"),
    ("planning", "planning_s", "Planning solve (s)"),
    ("planning", "predicted_execution_s", "Model execution (s)"),
    ("replay", "measured_execution_s", "Camera execution (s)"),
)
PAIRED_TIME_FIGURES = (
    ("planning", "planning_s", "planning_time_difference", "Planning time saved (s)", .1),
    ("planning", "predicted_execution_s", "predicted_time_difference",
     "Model-predicted\nexecution time saved (s)", 1.0),
    ("replay", "measured_execution_s", "measured_time_difference",
     "Camera-measured\nexecution time saved (s)", 1.0),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sample_sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else None


def save_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(rows, key):
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate identifiers in an input file")
    return indexed


def planning_key(r):
    return r["scene_id"], r["method"], int(r["repeat"])


def schedule_key(r):
    return r["scene"], r["method"], int(r["execution_repeat"])


def route_path(value):
    parts = tuple(s.lower() for s in PureWindowsPath(value).parts)
    if "scenes" not in parts:
        raise ValueError(f"路线记录路径缺少 scenes 目录：{value}")
    return parts[parts.index("scenes"):]


def solver_time(row):
    method = row["method"]
    if method in REFERENCES:
        return float(row["solver_s"])
    if method == "Original-Greedy":
        return float(row["planning_wall_s"])
    return float(row["server_planning_s"])


def is_run_root(path):
    return (path / "config.json").is_file() and (path / "camera").is_dir()


def resolve_input_dir(requested):
    if requested is not None:
        return requested.expanduser().resolve()
    candidates = set()
    for base in {Path.cwd(), SCRIPT_DIR}:
        if is_run_root(base):
            return base
        formal = base / "ptz_review_experiments" / "review_v1" / "formal"
        candidates.update(path.resolve() for path in formal.glob("*") if is_run_root(path))
    if len(candidates) == 1:
        return candidates.pop()
    if candidates:
        choices = "\n".join(str(path) for path in sorted(candidates))
        raise ValueError("找到多个正式实验，请用 --input-dir 指定其中一个：\n" + choices)
    raise ValueError("请将 INPUT_DIR 或 --input-dir 指向含 config.json 和 camera/ 的正式实验根目录。")


def experiment_files(src):
    camera = src / "camera"
    if camera.is_dir():
        sessions = []
        for folder in sorted(camera.iterdir()):
            if folder.is_dir() and re.fullmatch(r"\d{8}_\d{6}(?:_\d+)?", folder.name):
                schedule = folder / "schedule.json"
                measured = folder / "measurements.csv"
                if schedule.is_file():
                    sessions.append((folder.name, schedule, measured))
                elif measured.is_file():
                    raise ValueError(f"相机批次缺少用于核对路线的 schedule.json：{folder}")
        if not sessions:
            raise ValueError(f"没有找到带 schedule.json 的相机批次：{camera}")
        return src / "config.json", src / "run_results.csv", sessions

    paths = {key: src / Path(name) for key, name in FLAT_INPUT_FILES.items()}
    if all(path.is_file() for path in paths.values()):
        return paths["config"], paths["planning"], [
            ("first", paths["first_schedule"], paths["first_camera"]),
            ("second", paths["second_schedule"], paths["second_camera"]),
        ]
    raise ValueError(f"实验目录缺少 camera/ 或完整的旧版平铺输入：{src}")


def measured_route_time(row, route, schedule, task):
    predicted = float(route["predicted_execution_s"])
    if not math.isclose(predicted, float(row["predicted_execution_s"]), abs_tol=1e-9):
        raise ValueError(f"回放预测用时与规划路线记录不一致：{task}")
    if row.get("saved_image_count") not in (None, ""):
        images = int(row["saved_image_count"])
    else:
        images = len(json.loads(row["saved_images"]))
    if images != int(route["viewpoint_count"]):
        raise ValueError(f"回放抓拍张数与规划视点数不一致：{task}")

    measured = float(row["measured_execution_s"])
    target = float(row.get("capture_cooldown_target_s") or schedule.get("capture_cooldown_target_s") or 0)
    cooldown = row.get("measured_capture_cooldown_s")
    if target > 0 and cooldown in (None, ""):
        raise ValueError(f"回放缺少实际截图等待时长：{task}")
    wait_s = float(cooldown or 0)
    wall = row.get("measured_execution_wall_s")
    if wall not in (None, ""):
        net = float(wall) - wait_s
        if not math.isclose(measured, net, abs_tol=1e-9):
            raise ValueError(f"回放净时间与墙钟时间减截图等待不一致：{task}")
    else:
        net = measured - wait_s
    if not math.isfinite(net) or net < 0 or not math.isfinite(wait_s) or wait_s < 0:
        raise ValueError(f"无效的相机回放时间：{task}")
    return net


def merge_camera_sessions(sessions, plans):
    routes = {route_path(r["result_file"]): key for key, r in plans.items() if r.get("result_file")}
    expected, candidates = set(), defaultdict(list)
    for batch, schedule_path, measurement_path in sessions:
        schedule = read_json(schedule_path)
        local_tasks = {}
        for job in schedule["jobs"]:
            scene, method, repeat = schedule_key(job)
            path = route_path(job["result_path"])
            plan_key = routes.get(path)
            if plan_key is None or plan_key[:2] != (scene, method):
                raise ValueError(f"批次 {batch} 的回放计划无法匹配规划路线：{job['result_path']}")
            if plan_key[2] != REPLAY_PLANNER_REPEAT or repeat not in REPLAY_REPEATS:
                continue
            task = (*plan_key, repeat)
            if task in local_tasks:
                raise ValueError(f"批次 {batch} 的回放计划重复：{task}")
            local_tasks[task] = path
        expected.update(local_tasks)

        measurements = read_csv(measurement_path) if measurement_path.is_file() else []
        for row in measurements:
            scene, method = row["scene_id"], row["method"]
            planner_repeat = int(row.get("planner_repeat") or REPLAY_PLANNER_REPEAT)
            repeat = int(row["execution_repeat"])
            if planner_repeat != REPLAY_PLANNER_REPEAT or repeat not in REPLAY_REPEATS:
                continue
            task = (scene, method, planner_repeat, repeat)
            if task not in local_tasks:
                raise ValueError(f"批次 {batch} 的实测记录不在该批次计划内：{task}")
            route = plans[task[:3]]
            if row.get("source_result") and route_path(row["source_result"]) != local_tasks[task]:
                raise ValueError(f"批次 {batch} 的实测记录与计划路线不一致：{task}")
            status = row["status"]
            measured = None
            if status == "ok":
                if route["status"] != "ok":
                    raise ValueError(f"批次 {batch} 回放了未通过规划覆盖检查的路线：{task}")
                measured = measured_route_time(row, route, schedule, task)
            candidates[task].append({
                "batch": batch, "status": status, "measured_execution_s": measured,
                "attempt": int(row.get("attempt") or 1),
            })

    jobs, duplicates, success = {}, [], defaultdict(dict)
    for task in sorted(expected):
        options = candidates.get(task, [])
        if not options:
            jobs[task] = {"status": "missing"}
            continue
        # 先保留成功，成功状态相同则保留更新批次；同批次以尝试编号排序。
        chosen = max(options, key=lambda r: (r["status"] == "ok", r["batch"], r["attempt"]))
        jobs[task] = chosen
        if chosen["status"] == "ok":
            success[task[:2]][task[3]] = chosen
        if len(options) > 1:
            for option in options:
                duplicates.append({
                    "scene_id": task[0], "method": task[1], "planner_repeat": task[2],
                    "execution_repeat": task[3], **option, "kept": option is chosen,
                    "kept_batch": chosen["batch"], "kept_status": chosen["status"],
                })
    return jobs, duplicates, success, candidates


def load_experiments(src):
    config_path, planning_path, sessions = experiment_files(src)
    config = read_json(config_path)
    plans = index(read_csv(planning_path), planning_key)
    if not plans:
        raise ValueError("规划日志中没有实验记录。")
    raw_plan = defaultdict(list)
    for row in plans.values():
        raw_plan[row["scene_id"], row["method"]].append(row)
    scene_plan = {}
    for key, runs in raw_plan.items():
        required = 1 if key[1] == "Original-Greedy" else config["options"]["PLANNER_REPEATS"]
        if (len(runs) != required
                or {int(r["repeat"]) for r in runs if r["status"] == "ok"} != set(range(required))):
            continue
        scene_plan[key] = {
            **{name: float(np.mean([float(r[name]) for r in runs])) for name in PLAN_METRICS},
            "planning_s": float(np.mean([solver_time(r) for r in runs])),
            "n": int(runs[0]["n"]), "overlap": runs[0]["overlap"],
            "solve_repeats": required,
            **{f"{name}_within_scene_sd": sample_sd([
                solver_time(r) if name == "planning_s" else float(r[name]) for r in runs
            ]) for name in PLANNING_REPEAT_METRICS},
        }

    jobs, duplicates, success, candidates = merge_camera_sessions(sessions, plans)
    scene_replay = {}
    for key, runs in success.items():
        if not set(REPLAY_REPEATS).issubset(runs):
            continue
        selected = [runs[i] for i in REPLAY_REPEATS]
        batches = tuple(r["batch"] for r in selected)
        route = plans[(*key, REPLAY_PLANNER_REPEAT)]
        durations = [r["measured_execution_s"] for r in selected]
        scene_replay[key] = {
            "predicted_execution_s": float(route["predicted_execution_s"]),
            "measured_execution_s": float(np.mean(durations)),
            "replay_repeats": len(durations),
            "measured_execution_s_within_scene_sd": sample_sd(durations),
            "replay_batch": batches[0] if len(set(batches)) == 1 else " + ".join(batches),
            "n": int(route["n"]), "overlap": route["overlap"],
        }
    audit = {
        "planning_scenes": len({scene for scene, _, _ in plans}),
        "planning_runs": len(plans),
        "replay_scenes": len({task[0] for task in jobs}),
        "scheduled_replays": len(jobs),
        "observed_replays": len(candidates),
        "successful_replays": sum(r["status"] == "ok" for r in jobs.values()),
        "missing_replays": sum(r["status"] == "missing" for r in jobs.values()),
        "duplicate_replay_keys": sum(len(rows) > 1 for rows in candidates.values()),
        "discarded_duplicate_records": sum(len(rows) - 1 for rows in candidates.values()),
        "completed_scene_method_replays": len(scene_replay),
        "mixed_batch_scene_methods": sum(" + " in r["replay_batch"] for r in scene_replay.values()),
        "comparison_excluded_batch_mismatch": {
            m: sum(method == m and (scene, "Full") in scene_replay
                   and r["replay_batch"] != scene_replay[scene, "Full"]["replay_batch"]
                   for (scene, method), r in scene_replay.items())
            for m in BASELINES
        },
        "input_files": {
            "config": str(config_path), "planning": str(planning_path),
            "camera_batches": [{"batch": name, "schedule": str(schedule),
                                "measurements": str(measured) if measured.is_file() else None}
                               for name, schedule, measured in sessions],
        },
    }
    return config, plans, jobs, scene_plan, scene_replay, audit, duplicates


def matched_scenes(data, method):
    # 实机按重复编号对齐批次，避免同场景的两种方法使用不同批次组合。
    return {scene for (scene, key), row in data.items()
            if key == method and (scene, "Full") in data
            and row.get("replay_batch") == data[scene, "Full"].get("replay_batch")}


def pair_rows(data, method, field, dataset):
    ids = sorted(matched_scenes(data, method))
    rows = []
    for scene in ids:
        baseline = data[scene, method]
        full = data[scene, "Full"]
        rows.append({
            "dataset": dataset, "metric": field, "baseline_id": method,
            "baseline": NAMES[method], "scene_id": scene, "n": baseline["n"],
            "overlap": baseline["overlap"], "replay_batch": baseline.get("replay_batch"),
            "baseline_value": baseline[field],
            "ptz_nova_value": full[field], "saving": baseline[field] - full[field],
        })
    return rows


def bootstrap(values, strata, seed, reps):
    groups = defaultdict(list)
    for i, stratum in enumerate(strata):
        groups[stratum].append(i)
    if not values.size or any(len(ix) < 2 for ix in groups.values()):
        return None, None
    rng = np.random.default_rng(seed)
    draws = np.zeros(reps)
    for ix in groups.values():
        v = values[ix]
        draws += v[rng.integers(0, len(v), size=(reps, len(v)))].sum(axis=1)
    return tuple(np.quantile(draws / len(values), [.025, .975]))


def summarize_pairs(rows, seed, reps, descriptive=False, stratify_planning=True):
    first = rows[0]
    d = np.array([r["saving"] for r in rows])
    base = np.array([r["baseline_value"] for r in rows])
    proposed = np.array([r["ptz_nova_value"] for r in rows])
    if first["dataset"] == "planning":
        strata = [(r["n"], r["overlap"]) for r in rows] if stratify_planning else [0] * len(rows)
    else:
        strata = [r["replay_batch"] for r in rows]
    lo, hi = (None, None) if descriptive else bootstrap(d, strata, seed, reps)
    wins, losses = int(np.sum(d > 1e-9)), int(np.sum(d < -1e-9))
    return {
        **{k: first[k] for k in ("dataset", "metric", "baseline_id", "baseline")},
        "paired_scenes": len(d), "baseline_mean": base.mean(),
        "ptz_nova_mean": proposed.mean(), "mean_saving": d.mean(),
        "ci95_low": lo, "ci95_high": hi, "wins": wins, "losses": losses,
        "ties": len(d) - wins - losses,
        "saving_percent_ratio_of_means": 100 * d.mean() / base.mean() if base.mean() else None,
        "sign_test_p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        "holm_p": None,
    }


def holm(rows):
    running = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["sign_test_p"])):
        running = max(running, min(1.0, (len(rows) - i) * row["sign_test_p"]))
        row["holm_p"] = running


def diagnostics(plans, jobs, scene_plan):
    out = []
    for key, name in NAMES.items():
        planning = [r for (_, m, _), r in plans.items() if m == key]
        counts = Counter(r["status"] for r in planning)
        valid = [r for r in planning if r["status"] == "ok"]
        records = [r for (_, m), r in scene_plan.items() if m == key]
        replay = [r for (_, m, _, _), r in jobs.items() if m == key]
        coverage_by_scene = defaultdict(list)
        for r in planning:
            value = r.get("coverage_rate")
            if value not in ("", None):
                coverage_by_scene[r["scene_id"]].append(float(value))
        coverage = [np.mean(runs) for runs in coverage_by_scene.values()]
        row = {
            "method_id": key, "method": name, "valid_plans": counts["ok"],
            "scheduled_plans": len(planning), "timed_out": counts["timeout"],
            "other_nonvalid_plans": len(planning) - counts["ok"] - counts["timeout"],
            "certified_optimal": sum(r["proven_optimal"].lower() == "true" for r in valid) if key in REFERENCES else None,
            "complete_planning_scenes": len(records),
            "successful_replays": sum(r["status"] == "ok" for r in replay),
            "scheduled_replays": len(replay),
            "tolerance_coverage_scenes": len(coverage),
            "tolerance_coverage_rate_mean": np.mean(coverage) if coverage else None,
        }
        if key in REFERENCES and valid:
            matched = [plans.get((r["scene_id"], "Full", int(r["repeat"]))) for r in valid]
            matched = [r for r in matched if r is not None and r["status"] == "ok"]
            row["mean_successful_solver_s"] = np.mean([solver_time(r) for r in valid])
            row["ptz_nova_mean_planner_s_on_same_runs"] = (
                np.mean([solver_time(r) for r in matched]) if matched else None
            )
        else:
            row["mean_successful_solver_s"] = None
            row["ptz_nova_mean_planner_s_on_same_runs"] = None
        for field in (*PLAN_METRICS, "planning_s"):
            v = np.array([r[field] for r in records])
            row[field + "_mean"] = v.mean() if len(v) else None
            row[field + "_sd"] = v.std(ddof=1) if len(v) > 1 else None
        out.append(row)
    return out


def write_table(out, stem, label, caption, columns, headings, rows, note=None, row_spacing=None,
                single_column=False):
    row_end = r" \\" + (f"[{row_spacing}]" if row_spacing else "")
    environment = "table" if single_column else "table*"
    placement = "!htbp" if single_column else "t"
    width = r"\columnwidth" if single_column else r"\textwidth"
    lines = [
        rf"\begin{{{environment}}}[{placement}]", r"\centering",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular" + ("x}{" + width + "}{" if "X" in columns else "}{") + columns + "}",
        r"\toprule", " & ".join(headings) + r" \\", r"\midrule",
        *[" & ".join(row) + row_end for row in rows], r"\bottomrule",
        r"\end{tabularx}" if "X" in columns else r"\end{tabular}",
    ]
    if note:
        lines.append(r"\par\smallskip\parbox{" + width + r"}{\footnotesize " + note + "}")
    lines.append(rf"\end{{{environment}}}")
    (out / f"{stem}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def common_scenes(data):
    return set.intersection(*(matched_scenes(data, method) for method in MAIN_METHODS))


def describe(values):
    return {
        "scenes": len(values),
        "mean": float(np.mean(values)) if values else None,
        "sample_sd": sample_sd(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def modeling_scene_records(plans):
    by_method = defaultdict(dict)
    for row in plans.values():
        if not row.get("modeling_s"):
            continue
        method, scene = row["method"], row["scene_id"]
        n, overlap = int(row["n"]), row["overlap"]
        value = float(row["modeling_s"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"无效建模时间：{scene}, {method}")
        previous = by_method[method].setdefault(scene, (n, overlap, value))
        if previous[:2] != (n, overlap) or not math.isclose(previous[2], value, rel_tol=1e-9):
            raise ValueError(f"同一方法与场景的建模记录不一致：{scene}, {method}")
    return by_method


def modeling_trend_rows(by_method, target_counts):
    for method in METHODS:
        for overlap in OVERLAPS:
            for n in target_counts:
                values = [t for n0, overlap0, t in by_method[method].values()
                          if (n0, overlap0) == (n, overlap)]
                yield {"dataset": "modeling", "metric": "modeling_s", "method_id": method,
                       "method": NAMES[method], "overlap": overlap, "targets": n, **describe(values),
                       "cohort": "logged_geometry", "method_members": method}


def trend_rows(data, dataset, field, target_counts):
    for method in METHODS:
        cohort = {scene for scene, key in data if key == method}
        for overlap in OVERLAPS:
            for n in target_counts:
                values = [data[s, method][field] for s in sorted(cohort)
                          if data[s, method]["n"] == n and data[s, method]["overlap"] == overlap]
                yield {"dataset": dataset, "metric": field, "method_id": method, "method": NAMES[method],
                       "overlap": overlap, "targets": n, **describe(values),
                       "cohort": "method_complete_scenes",
                       "method_members": method}


def draw_trend_series(ax, series, method, target_counts, variation, log_scale, label,
                      marker_offset, coincidence=None):
    color, line = STYLES[method]
    if coincidence is not None:
        phase, count = coincidence
        # 同一坐标上交替显示颜色，周期和线宽在重合的方法间一致。
        line = (phase * 3, (3, (count - 1) * 3))
    x = np.asarray(target_counts)
    y = np.array([row["mean"] for row in series], dtype=float)
    finite = np.isfinite(y)
    if log_scale and np.any(y[finite] <= 0):
        raise ValueError(f"{method} 存在非正均值，无法使用对数轴。")
    if variation == "sd":
        sd = np.array([row["sample_sd"] for row in series], dtype=float)
        lower, upper = y - sd, y + sd
    else:
        lower = np.array([row["min"] for row in series], dtype=float)
        upper = np.array([row["max"] for row in series], dtype=float)
    show_bars = np.array([row["scenes"] > 1 for row in series]) & (upper > lower)
    if log_scale and np.any(lower[show_bars] <= 0):
        raise ValueError(f"{method} 的波动下界非正，请将 VARIABILITY 对应项目设为 range。")

    centers = y[show_bars]
    if centers.size and (coincidence is None or phase == 0):
        yerr = np.maximum(0, np.vstack((centers - lower[show_bars], upper[show_bars] - centers)))
        ax.errorbar(x[show_bars], centers, yerr=yerr, fmt="none",
                    ecolor=SPINE if coincidence else color, elinewidth=.65,
                    capsize=1.5, capthick=.65, alpha=.68, zorder=2)
    if line != "None" and x.size > 3:
        isolated = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
        single_scene = np.array([row["scenes"] == 1 for row in series])
        marker_locations = np.flatnonzero(
            (np.arange(x.size) % 3 == marker_offset) | isolated | single_scene
            | (np.arange(x.size) == x.size - 1)
        ).tolist()
    else:
        marker_locations = None
    opacity = TREND_LINE_OPACITY
    ax.plot(x, y, color=to_rgba(color, opacity), marker="o", linestyle=line,
            markersize=MARKER_SIZE, markevery=None,
            markerfacecolor=color, markeredgecolor=color, markeredgewidth=.82,
            linewidth=LINE_WIDTH, zorder=3, label=label)


def format_trend_axis(ax, ticks, limits, log_scale=False):
    if log_scale:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.tick_params(axis="both", which="major", length=2.4, pad=3,
                   labelsize=TICK_FONT_SIZE, color=SPINE)
    ax.tick_params(axis="y", which="minor", length=1.5, color=SPINE)
    ax.grid(axis="y", color=GRID, linewidth=.56)


def plot_trends(rows, out, stem, ylabel, log_scale, target_counts, formats, dpi):
    lookup = {(r["overlap"], r["method_id"], r["targets"]): r for r in rows}
    modeling = stem == "modeling_time"
    series_ids = ("Full", *PLOT_BASELINES)
    marker_offsets = dict(zip(series_ids, (0, 1, 2, 0, 2, 1, 0)))
    counts = {method: sum(r["scenes"] for r in rows if r["method_id"] == method)
              for method in series_ids}
    variation = VARIABILITY[stem]
    if variation not in {"sd", "range"}:
        raise ValueError(f"{stem}: VARIABILITY 必须为 sd 或 range。")
    fig, axes = plt.subplots(1, len(OVERLAPS), figsize=FIGURE_SIZE, sharey=True)
    fig.subplots_adjust(left=.09, right=.987, top=.73, bottom=.20, wspace=.16)
    tick_indices = np.linspace(0, len(target_counts) - 1, min(len(target_counts), MAX_X_TICKS))
    ticks = [target_counts[round(i)] for i in tick_indices]
    pad = max(1, (target_counts[-1] - target_counts[0]) * .036)
    limits = (target_counts[0] - pad, target_counts[-1] + pad)
    for i, (ax, overlap) in enumerate(zip(axes, OVERLAPS)):
        ax.set_title(f"({chr(97 + i)})  {overlap.capitalize()} overlap", loc="left",
                     fontsize=FONT_SIZE, fontweight="semibold", pad=6)
        series_by_method = {method: [lookup[overlap, method, n] for n in target_counts]
                            for method in series_ids}
        coincident = {}
        if modeling:
            profiles = defaultdict(list)
            for method, series in series_by_method.items():
                profile = tuple((r["scenes"], r["mean"], r["sample_sd"], r["min"], r["max"])
                                for r in series)
                if any(p[0] for p in profile):
                    profiles[profile].append(method)
            coincident = {method: (j, len(methods)) for methods in profiles.values() if len(methods) > 1
                          for j, method in enumerate(methods)}
        for method, series in series_by_method.items():
            label = NAMES[method]
            if SHOW_SCENE_COUNTS:
                label += f" (n={counts[method]})"
            coincidence = coincident.get(method)
            offset = coincidence[0] % 3 if coincidence else marker_offsets[method]
            draw_trend_series(ax, series, method, target_counts, variation, log_scale, label,
                              offset, coincidence)
        format_trend_axis(ax, ticks, limits, log_scale)
        if not log_scale and stem in {"predicted_execution_time", "measured_execution_time"}:
            ax.yaxis.set_major_locator(MultipleLocator(EXECUTION_MAJOR_TICK_S[stem]))
            ax.yaxis.set_minor_locator(MultipleLocator(EXECUTION_MINOR_TICK_S))
            ax.grid(axis="y", which="minor", color=GRID, linewidth=.3, alpha=.5)
    if stem in Y_LIMITS:
        axes[0].set_ylim(*Y_LIMITS[stem])
    elif not log_scale:
        axes[0].set_ylim(bottom=0)
    elif stem == "planning_time":
        axes[0].set_ylim(bottom=1e-4, top=130)
    axes[0].set_ylabel(ylabel)
    fig.supxlabel("Number of targets", x=.538, y=.025, fontsize=FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    legend_rows = ((slice(0, 3), .987), (slice(3, 7), .898))
    for selection, y in legend_rows:
        fig.legend(handles[selection], labels[selection], loc="upper center",
                   bbox_to_anchor=(.538, y), ncol=len(handles[selection]), frameon=False,
                   fontsize=LEGEND_FONT_SIZE, columnspacing=1.6, handletextpad=.52,
                   handlelength=2.2, borderaxespad=0)
    save_figure(fig, out, stem, formats, dpi)


def save_figure(fig, out, stem, formats, dpi):
    for extension in formats:
        fig.savefig(out / f"{stem}.{extension}", dpi=dpi, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def plot_paired_effects(effects, out, formats, dpi):
    panels = (
        ("planning", "viewpoint_count", "(a) Capture viewpoints", "Viewpoints saved"),
        ("replay", "measured_execution_s", "(b) Measured execution", "Time saved (s)"),
    )
    methods = PLOT_BASELINES
    fig = plt.figure(figsize=(FIGURE_SIZE[0], 2.35))
    grid = fig.add_gridspec(1, 4, left=.245, right=.99, top=.82, bottom=.23,
                            width_ratios=(1, 1.42, 1, 1.42), wspace=.14)
    for i, (dataset, metric, title, xlabel) in enumerate(panels):
        ax = fig.add_subplot(grid[0, 2 * i])
        values_ax = fig.add_subplot(grid[0, 2 * i + 1], sharey=ax)
        rows = [effects[dataset, metric, method] for method in methods]
        bounds = [value for row in rows for value in
                  (row["mean_saving"], row["ci95_low"], row["ci95_high"]) if value is not None]
        left, right = min([0, *bounds]), max([0, *bounds])
        span = max(right - left, 1)
        ax.set_xlim(left - .07 * span, right + .11 * span)
        ax.set_ylim(len(rows) - .47, -.53)
        ax.set_title(title, loc="left", fontsize=FONT_SIZE, fontweight="semibold", pad=12)
        ax.set_xlabel(xlabel, fontsize=TICK_FONT_SIZE)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=SPINE, linestyle="--", linewidth=.8, zorder=1)
        ax.grid(axis="x", color=GRID, linewidth=.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(axis="x", labelsize=TICK_FONT_SIZE, color=SPINE, length=2.2)
        ax.tick_params(axis="y", labelsize=TICK_FONT_SIZE, length=0, labelleft=i == 0)
        values_ax.set_xlim(0, 1)
        values_ax.set_axis_off()
        values_ax.text(.02, 1.02, "Mean [95% CI]", transform=values_ax.transAxes,
                       va="bottom", fontsize=TICK_FONT_SIZE, fontweight="semibold")
        values_ax.text(.97, 1.02, "n", transform=values_ax.transAxes,
                       va="bottom", ha="right", fontsize=TICK_FONT_SIZE, fontweight="semibold")
        for section_break in (1.5, 3.5):
            ax.axhline(section_break, color=GRID, linewidth=.5, zorder=0)
            values_ax.axhline(section_break, color=GRID, linewidth=.5, zorder=0)
        for y, (method, row) in enumerate(zip(methods, rows)):
            color, _ = STYLES[method]
            mean, lo, hi = (row[key] for key in ("mean_saving", "ci95_low", "ci95_high"))
            if mean is not None:
                ax.plot(mean, y, marker="o", markersize=4.2, markeredgecolor=color,
                        markerfacecolor=color if lo is not None else "white", zorder=3)
            if lo is not None:
                ax.hlines(y, lo, hi, color=color, linewidth=1.15, zorder=2)
                ax.vlines([lo, hi], y - .08, y + .08, color=color, linewidth=.8, zorder=2)
            estimate = "—" if mean is None else fmt_value(mean, 2)
            if lo is not None:
                estimate += f" [{fmt_value(lo, 2)}, {fmt_value(hi, 2)}]"
            values_ax.text(.02, y, estimate.replace("-", "−"), va="center",
                           fontsize=TICK_FONT_SIZE - .15)
            values_ax.text(.97, y, str(row["paired_scenes"]), va="center", ha="right",
                           fontsize=TICK_FONT_SIZE, color=MUTED)
        ax.set_yticks(range(len(methods)), [LEGEND_NAMES.get(m, NAMES[m]) for m in methods])
    save_figure(fig, out, "paired_effects", formats, dpi)


def paired_time_cells(details, target_counts):
    by_cell = defaultdict(list)
    for r in details:
        by_cell[r["dataset"], r["metric"], r["overlap"], r["baseline_id"], r["n"]].append(r)
    for dataset, field, *_ in PAIRED_TIME_FIGURES:
        for overlap in OVERLAPS:
            for method in PLOT_BASELINES:
                for n in target_counts:
                    pairs = by_cell[dataset, field, overlap, method, n]
                    yield {
                        "dataset": dataset, "metric": field, "overlap": overlap, "targets": n,
                        "method_id": method, "method": NAMES[method], "paired_scenes": len(pairs),
                        "method_mean_s": np.mean([r["baseline_value"] for r in pairs]) if pairs else None,
                        "ptz_nova_mean_s": np.mean([r["ptz_nova_value"] for r in pairs]) if pairs else None,
                        "mean_saved_s": np.mean([r["saving"] for r in pairs]) if pairs else None,
                    }


def plot_paired_time_gains(rows, target_counts, out, stem, label, linthresh, formats, dpi):
    lookup = {(r["overlap"], r["method_id"], r["targets"]): r for r in rows}
    fig, axes = plt.subplots(1, len(OVERLAPS), figsize=(FIGURE_SIZE[0], 2.75), sharey=True)
    fig.subplots_adjust(left=.092, right=.985, top=.735, bottom=.19, wspace=.15)
    tick_indices = np.linspace(0, len(target_counts) - 1, min(len(target_counts), MAX_X_TICKS))
    ticks = [target_counts[round(i)] for i in tick_indices]
    pad = max(1, (target_counts[-1] - target_counts[0]) * .036)
    limits = (target_counts[0] - pad, target_counts[-1] + pad)

    for panel, (ax, overlap) in enumerate(zip(axes, OVERLAPS)):
        format_trend_axis(ax, ticks, limits)
        ax.set_yscale("symlog", linthresh=linthresh, linscale=.85)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace("-", "−")))
        ax.set_title(f"({chr(97 + panel)})  {overlap.capitalize()} overlap",
                     loc="left", fontsize=FONT_SIZE, fontweight="semibold", pad=6)
        ax.axhline(0, color=MUTED, linestyle=(0, (4, 2)), linewidth=.85,
                   label="PTZ-NOVA (zero gain)", zorder=2)
        for method, marker in zip(PLOT_BASELINES, ("o", "^", "s", "D", "v", "P")):
            color, style = STYLES[method]
            values = [lookup[overlap, method, n]["mean_saved_s"] for n in target_counts]
            # NaN leaves a gap at missing settings and retains isolated markers.
            y = np.array(values, dtype=float)
            ax.plot(target_counts, y, color=color, linestyle=":" if method == JOINT else style,
                    marker=marker, markersize=3.4, markerfacecolor="white",
                    markeredgewidth=.85, linewidth=1.1, zorder=4, label=NAMES[method])
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(min(lo, -1.04 * linthresh), max(hi, 1.04 * linthresh))
    axes[0].set_ylabel(label)
    fig.supxlabel("Number of targets", x=.538, y=.03, fontsize=FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    for selection, y in ((slice(0, 3), .99), (slice(3, 7), .9)):
        fig.legend(handles[selection], labels[selection], loc="upper center",
                   bbox_to_anchor=(.538, y), ncol=len(handles[selection]), frameon=False,
                   fontsize=LEGEND_FONT_SIZE, columnspacing=1.35, handletextpad=.52,
                   handlelength=2.35, borderaxespad=0)
    save_figure(fig, out, stem, formats, dpi)


def collect_pairs(plan, replay, seed, reps):
    effects, details = {}, []
    for dataset, field, _ in (*PAIR_FIELDS, ("replay", "predicted_execution_s", "Same-route model (s)")):
        records = plan if dataset == "planning" else replay
        group = []
        for method in BASELINES:
            rows = pair_rows(records, method, field, dataset)
            details.extend(rows)
            if not rows:
                effects[dataset, field, method] = dict(
                    dataset=dataset, metric=field, baseline_id=method, baseline=NAMES[method],
                    paired_scenes=0, baseline_mean=None, ptz_nova_mean=None, mean_saving=None,
                    ci95_low=None, ci95_high=None, wins=0, losses=0, ties=0,
                    saving_percent_ratio_of_means=None, sign_test_p=None, holm_p=None,
                )
                continue
            summary = summarize_pairs(rows, seed, reps, descriptive=method == JOINT,
                                      stratify_planning=False)
            if method == JOINT:
                summary["sign_test_p"] = None
            else:
                group.append(summary)
            effects[dataset, field, method] = summary
        holm(group)
    return effects, details


def fmt_value(value, digits):
    return f"{value:.{digits}f}" if abs(value) >= .5 * 10 ** -digits else f"{0:.{digits}f}"


def effect_cell(row, digits):
    mean, lo, hi = (row[k] for k in ("mean_saving", "ci95_low", "ci95_high"))
    n = row["paired_scenes"]
    if not n:
        return r"\textemdash{} (\(n=0\))"
    estimate = fmt_value(mean, digits)
    if lo is not None:
        estimate += rf"\ [{fmt_value(lo, digits)}, {fmt_value(hi, digits)}]"
    detail = f"n={n}"
    p = row["holm_p"]
    if p is not None:
        relation = "<0.001" if p < .001 else f"={p:.3f}"
        detail += rf",\ p_{{\mathrm{{H}}}}{relation}"
    elif row["baseline_id"] == JOINT:
        detail += r"\ \text{(descriptive)}"
    return rf"\shortstack{{\({estimate}\)\\ \({detail}\)}}"


def paired_table(effects, diag, out):
    by_method = {r["method_id"]: r for r in diag}
    rows = []
    for method in PLOT_BASELINES:
        cells = [effect_cell(effects[dataset, field, method], TABLE_DECIMALS[field])
                 for dataset, field, _ in PAIR_FIELDS]
        record = by_method[method]
        coverage = record["tolerance_coverage_rate_mean"]
        n = record["tolerance_coverage_scenes"]
        coverage_cell = (rf"\shortstack{{{100 * coverage:.2f}\\ \(n={n}\)}}"
                         if coverage is not None else r"\textemdash")
        rows.append([NAMES[method], *cells, coverage_cell])
    ref = by_method["Full"]
    ref_rate = ref["tolerance_coverage_rate_mean"]
    ref_note = (rf" PTZ-NOVA achieves {100 * ref_rate:.2f}\% on "
                rf"{ref['tolerance_coverage_scenes']} scenes." if ref_rate is not None else "")
    write_table(out, "paired_comparison", "tab:ptz43_paired_comparison",
                "Scene-paired outcomes and modeled target coverage.",
                "@{}Xccccc@{}", ["Method", "Viewpoints", "Planning (s)", "Predicted exec. (s)", "Camera exec. (s)",
                               r"\shortstack{Coverage\\(\%)}"], rows,
                r"Paired results report the mean difference (method minus PTZ-NOVA), "
                r"[95\% bootstrap CI], paired scenes \(n\), and Holm-adjusted sign-test "
                r"\(p_{\mathrm{H}}\). Coverage is the absolute tolerance-based mean across "
                r"scenes with evaluated routes, including routes that fail acceptance. "
                r"Its \(n\) counts those scenes." + ref_note,
                row_spacing="3pt")


def modeling_comparison_table(records, target_counts, data_out, table_out):
    summary, table = [], []
    for method in ("Full", *PLOT_BASELINES):
        cells = [NAMES[method]]
        for overlap in OVERLAPS:
            values = [time * 1000 for n, level, time in records[method].values()
                      if n in target_counts and level == overlap]
            stats = describe(values)
            summary.append({"method_id": method, "method": NAMES[method], "overlap": overlap,
                            "scenes": stats["scenes"], "mean_ms": stats["mean"],
                            "sample_sd_ms": stats["sample_sd"]})
            cells.append(f"{stats['mean']:.1f}" if values else r"\textemdash")
        table.append(cells)
    save_csv(data_out / "modeling_by_overlap.csv", summary)
    write_table(table_out, "modeling_comparison", "tab:ptz43_modeling_comparison",
                "Mean modeling time (ms) by overlap.",
                "@{}Xccc@{}", ["Method", *[o.capitalize() for o in OVERLAPS]], table,
                r"Each mean pools the logged scene times across target counts. Methods sharing "
                r"the same geometry can have identical timings.", single_column=True)


def export_viewpoint_pairs(details, target_counts, data_out):
    by_group = defaultdict(list)
    for r in details:
        if r["metric"] == "viewpoint_count" and r["n"] in target_counts:
            by_group[r["baseline_id"], r["overlap"]].append(r)
    summary = []
    for method in PLOT_BASELINES:
        for overlap in OVERLAPS:
            pairs = by_group[method, overlap]
            n = len(pairs)
            row = {"method_id": method, "method": NAMES[method], "overlap": overlap,
                   "paired_scenes": n, "ptz_nova_mean": None, "method_mean": None,
                   "viewpoints_saved": None, "tied_scenes": None}
            if pairs:
                row.update(ptz_nova_mean=np.mean([r["ptz_nova_value"] for r in pairs]),
                           method_mean=np.mean([r["baseline_value"] for r in pairs]),
                           viewpoints_saved=np.mean([r["saving"] for r in pairs]),
                           tied_scenes=sum(abs(r["saving"]) <= 1e-9 for r in pairs))
            summary.append(row)
    save_csv(data_out / "viewpoint_comparison.csv", summary)


def viewpoint_comparison_table(plan, target_counts, data_out, table_out):
    summary, table = [], []
    for method in ("Full", *PLOT_BASELINES):
        cells = [NAMES[method]]
        for overlap in OVERLAPS:
            values = [r["viewpoint_count"] for (_, m), r in plan.items()
                      if m == method and r["overlap"] == overlap and r["n"] in target_counts]
            stats = describe(values)
            summary.append({"method_id": method, "method": NAMES[method], "overlap": overlap,
                            "scenes": stats["scenes"], "mean_viewpoints": stats["mean"],
                            "sample_sd_viewpoints": stats["sample_sd"]})
            cells.append(f"{stats['mean']:.2f} ({len(values)})" if values else r"\textemdash")
        table.append(cells)
    save_csv(data_out / "viewpoint_counts_by_overlap.csv", summary)
    write_table(table_out, "viewpoint_comparison", "tab:ptz43_viewpoint_comparison",
                "Mean capture viewpoint counts by overlap.",
                "@{}Xccc@{}", ["Method", *[o.capitalize() for o in OVERLAPS]], table,
                r"Entries give the mean (number of scenes) over complete planning records. "
                r"An em dash indicates no complete scene.", single_column=True)


def p_text(row):
    p = row["holm_p"]
    if p is None:
        return r"\textemdash"
    return "$<0.001$" if p < .001 else f"${p:.3f}$"


def supporting_tables(diag, effects, out, reference_camera_scenes):
    rows = [[r["method"], f'{r["valid_plans"]}/{r["scheduled_plans"]}',
             str(r["complete_planning_scenes"]),
             f'{r["successful_replays"]}/{r["scheduled_replays"]}',
             str(effects["replay", "measured_execution_s", r["method_id"]]["paired_scenes"])
             if r["method_id"] != "Full" else str(reference_camera_scenes)] for r in diag]
    certified = {r["method_id"]: r["certified_optimal"] for r in diag}
    write_table(out, "ptz43_diagnostics", "tab:ptz43_diagnostics",
                "Availability of planning results and camera replays.",
                "@{}Xrrrr@{}", ["Method", "Valid plans", "Complete plan scenes", "Successful replays",
                                 "Camera scenes"], rows,
                r"Valid plans satisfy the implemented coverage check. A scene is complete when all "
                r"prescribed planning runs or camera replays succeed, respectively. The two CETSP-MILP "
                f"variants certified {certified['CETSP-fixed']} and {certified[JOINT]} solutions, "
                r"respectively, over the sampled candidate points.")
    rows = [[NAMES[m], *[p_text(effects[d, f, m]) for d, f, _ in PAIR_FIELDS]] for m in BASELINES]
    write_table(out, "ptz43_sign_tests", "tab:ptz43_sign_tests",
                "Holm-adjusted paired sign tests against PTZ-NOVA.",
                "@{}Xrrrr@{}", ["Method", *[name for _, _, name in PAIR_FIELDS]], rows,
                r"Two-sided exact sign tests use nonzero scene differences, with adjustment "
                r"within each outcome. All-tie comparisons are reported as $p=1$. "
                f"The {NAMES[JOINT]} comparisons are descriptive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="含 config.json 和 camera/ 的实验根目录")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="图表输出目录")
    parser.add_argument("--dpi", type=int, default=PNG_DPI, help="PNG 分辨率")
    parser.add_argument("--formats", nargs="+", default=FORMATS, choices=("pdf", "svg", "png"))
    parser.add_argument("--absolute-trends", action="store_true", default=EXPORT_ABSOLUTE_TRENDS,
                        help="额外输出建模时间和视点数量图")
    parser.add_argument("--gain-figures", action="store_true", default=EXPORT_GAIN_FIGURES,
                        help="额外输出配对增益图，默认只输出三张绝对时间图")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi 必须为正整数")

    try:
        src = resolve_input_dir(args.input_dir)
        cfg, plans, jobs, plan, replay, audit, duplicates = load_experiments(src)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"读取实验日志失败：{exc}\n")
    target_counts = (tuple(sorted(set(TARGET_COUNTS))) if TARGET_COUNTS is not None
                     else tuple(sorted({int(row["n"]) for row in plans.values()})))
    if not target_counts:
        parser.error("没有可绘图的目标数量")
    reps = cfg["options"]["BOOTSTRAP_REPEATS"] if BOOTSTRAP_REPEATS is None else BOOTSTRAP_REPEATS
    if reps <= 0:
        parser.error("BOOTSTRAP_REPEATS 必须为正整数")

    out = args.output_dir
    data_dir, table_dir, figure_dir = (out / name for name in ("data", "tables43", "figures43"))
    for path in (data_dir, table_dir, figure_dir):
        path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": FONT_FAMILY, "font.size": FONT_SIZE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SPINE,
        "xtick.labelcolor": MUTED, "ytick.labelcolor": MUTED,
        "axes.linewidth": .6, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.unicode_minus": True,
    })

    modeling = modeling_scene_records(plans)
    trends = []
    for dataset, field, stem, ylabel, log_scale in FIGURES:
        if stem == "modeling_time":
            rows = list(modeling_trend_rows(modeling, target_counts))
            save_csv(data_dir / "modeling_time.csv", rows)
        else:
            rows = list(trend_rows(plan if dataset == "planning" else replay, dataset, field, target_counts))
        if stem in {"planning_time", "predicted_execution_time", "measured_execution_time"} or args.absolute_trends:
            plot_trends(rows, figure_dir, stem, ylabel, log_scale, target_counts, args.formats, args.dpi)
        trends.extend(rows)
    save_csv(data_dir / "plot_points.csv", trends)

    effects, details = collect_pairs(plan, replay, cfg["model"]["seed"], reps)
    if args.gain_figures:
        plot_paired_effects(effects, figure_dir, args.formats, args.dpi)
    time_cells = list(paired_time_cells(details, target_counts))
    for dataset, metric, stem, label, linthresh in PAIRED_TIME_FIGURES:
        rows = [r for r in time_cells if (r["dataset"], r["metric"]) == (dataset, metric)]
        if args.gain_figures:
            plot_paired_time_gains(rows, target_counts, figure_dir, stem, label, linthresh,
                                   args.formats, args.dpi)
    save_csv(data_dir / "paired_time_cells.csv", time_cells)
    modeling_comparison_table(modeling, target_counts, data_dir, table_dir)
    export_viewpoint_pairs(details, target_counts, data_dir)
    viewpoint_comparison_table(plan, target_counts, data_dir, table_dir)
    save_csv(data_dir / "paired_effects.csv", list(effects.values()))
    save_csv(data_dir / "scene_pairs.csv", details,
             ["dataset", "metric", "baseline_id", "baseline", "scene_id", "n", "overlap",
              "replay_batch", "baseline_value", "ptz_nova_value", "saving"])
    save_csv(data_dir / "camera_dedup.csv", duplicates,
             ["scene_id", "method", "planner_repeat", "execution_repeat", "batch", "status",
              "measured_execution_s", "attempt", "kept", "kept_batch", "kept_status"])
    diag = diagnostics(plans, jobs, plan)
    save_csv(data_dir / "method_diagnostics.csv", diag)
    paired_table(effects, diag, table_dir)
    supporting_tables(diag, effects, table_dir, sum(m == "Full" for _, m in replay))
    for dataset, records, metrics in (
        ("planning", plan, (*PLAN_METRICS, "planning_s", "solve_repeats",
                            *(f"{name}_within_scene_sd" for name in PLANNING_REPEAT_METRICS))),
        ("replay", replay, ("predicted_execution_s", "measured_execution_s", "replay_batch",
                           "replay_repeats", "measured_execution_s_within_scene_sd")),
    ):
        fields = ["scene_id", "method_id", "method", "n", "overlap", *metrics]
        rows = [{"scene_id": scene, "method_id": method, "method": NAMES[method], **values}
                for (scene, method), values in sorted(records.items())]
        save_csv(data_dir / f"{dataset}_scene_means.csv", rows, fields)

    audit.update(
        common_main_planning=len(common_scenes(plan)), common_main_replays=len(common_scenes(replay)),
        bootstrap_repeats=reps, bootstrap_seed=cfg["model"]["seed"],
        experiment_root=str(src),
        absolute_plot_cohort="complete records for each method",
        planning_time_fields={"api": "server_planning_s", "milp": "solver_s",
                              "greedy": "planning_wall_s minus direct modeling (already recorded)"},
        default_time_figures=["planning_time", "predicted_execution_time", "measured_execution_time"],
    )
    (data_dir / "run_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"输出目录：{out.resolve()}")
    print(f"相机回放：{len(audit['input_files']['camera_batches'])} 批，"
          f"{audit['duplicate_replay_keys']} 个重复任务，"
          f"去重后成功 {audit['successful_replays']}/{audit['scheduled_replays']} 条。")
    print("时间图：planning_time、predicted_execution_time、measured_execution_time；逐点样本数见 data/plot_points.csv。")


if __name__ == "__main__":
    main()
