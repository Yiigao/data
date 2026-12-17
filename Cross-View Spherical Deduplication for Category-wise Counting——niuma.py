# -*- coding: utf-8 -*-
"""历史抓拍逐图 CSV 参数匹配、球面计数和可选裁剪保存。
放在原项目根目录，PyCharm 直接运行。使用修复后的 utils/spherical_count_geodesic.py。
count: 批量处理；check: 只检查图片和CSV匹配，不导入模型/设备；
save_crops_only: 从历史分组生成裁剪图，不重新检测。
CSV 的 fov_w/fov_h 是水平/垂直视场角（度），不是图片像素宽高。
普通图片按任务名+文件名匹配；2-二次抓拍按同任务内时间序列一对一匹配。
相同日志文件名多条记录选择最后一条；显式行号覆盖优先。原图片不改名。
"""
import csv
import io
import json
import math
import re
import traceback
import time
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

RUN_MODE = "count"  # "check" / "count" / "save_crops_only"
# 二次抓拍图相对日志文件名时间的允许延迟（秒）。不读取文件修改时间。
# 前提：二次抓拍与对应日志之间相机视点保持不变。
SECOND_CAPTURE_MIN_DELAY_S = 0
SECOND_CAPTURE_MAX_DELAY_S = 2
TASKS_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\save"
METADATA_CSV_PATH = r"D:\pyprogramfile\static_capture\计数数据\ptz_log_niumaren.csv"
SAVE_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\stats_images"
PREVIOUS_RUN_DIR = ""
SAVE_CROPS = False
CLASSES_VALUE = [17, 19]  # COCO: 马17、牛19、鸟14、人物0
# CLASSES_VALUE = [14]  # COCO: 马17、牛19、鸟14、人物0
CONF_VALUE = 0.25
OVERLAP_THRESHOLD = 0.1 # 重叠比例，无角度单位
EXCLUDE_NAME_PARTS = ()
# 默认排除旧 image_cache 目录内的初始广角图，仅统计放大抓拍图。
EXCLUDE_OLD_PATH_PARTS = ("image_cache",)
# 只有人工核查后才能指定冲突条目的CSV行号（表头为第1行）。
# 格式：("任务编号", "当前图片文件名.jpg"): CSV行号
CSV_ROW_OVERRIDES = {}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PARAM_COLUMNS = ("pan_deg", "tilt_deg", "zoom_ratio", "fov_w", "fov_h")
SUMMARY_FIELDS = ["task_name", "status", "image_count", "before_count", "after_count",
                  "removed_records", "dedup_time_ms", "timing_status", "detection_mapping_ms",
                  "before_per_class", "after_per_class", "error"]
CLASS_FIELDS = ["task_name", "class_id", "before_count", "after_count", "removed_records"]
AUDIT_FIELDS = ["task_name", "image_name", "local_path", "status", "selected_csv_row",
                "candidate_csv_rows", "details", "matched_log_image", "time_delta_s"]

def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if hasattr(value, "tolist"):
        return json_ready(value.tolist())
    if hasattr(value, "item"):
        return json_ready(value.item())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path.write_text(json.dumps(json_ready(value), ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows, fields):
    # UTF-8 BOM 保证 Windows Excel 正确显示中文；先写临时文件再替换。
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def collect_images(folder):
    return [p for p in sorted(folder.iterdir()) if p.is_file()
            and p.suffix.lower() in IMAGE_SUFFIXES
            and not any(s.lower() in p.name.lower() for s in EXCLUDE_NAME_PARTS)]


def save_crops(groups, destination):
    from PIL import Image
    saved, failed = 0, 0
    for class_id, clusters in groups.items():
        for key, detections in clusters.items():
            folder = destination / str(class_id) / str(key)
            folder.mkdir(parents=True, exist_ok=True)
            for index, det in enumerate(detections, 1):
                try:
                    with Image.open(str(det[6])) as source:
                        image = source.convert("RGB")
                    w, h = image.size
                    x1, y1, x2, y2 = [int(round(float(v))) for v in det[:4]]
                    x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
                    y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
                    if x2 <= x1 or y2 <= y1:
                        raise ValueError("空裁剪框")
                    image.crop((x1, y1, x2, y2)).save(folder / f"{index:05d}_{Path(str(det[6])).stem}.jpg", quality=95)
                    image.close()
                    saved += 1
                except Exception as exc:
                    failed += 1
                    print(f"裁剪失败: {exc}")
    return {"saved": saved, "failed": failed}


def file_basename(value):
    """兼容CSV中的Windows旧路径，不依赖当前系统的Path解析规则。"""
    return str(value).strip().strip('"').replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def normalize_match_name(value):
    """仅匹配键去掉日期任务名之前的2-；不修改原始文件或读取路径。"""
    name = file_basename(value)
    return re.sub(r"^2-(?=\d{8}_\d{6}(?:-|$))", "", name).casefold()


def read_parameter_index(path):
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            content = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("CSV编码无法识别，请另存为UTF-8 CSV。")
    reader = csv.DictReader(io.StringIO(content))
    required = {"task_name", "img_name", *PARAM_COLUMNS}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"CSV缺少列: {required - set(reader.fieldnames or [])}")
    index = defaultdict(list)
    for line_no, row in enumerate(reader, 2):
        key = (normalize_match_name(row["task_name"]), normalize_match_name(row["img_name"]))
        record = {"csv_row": line_no, "ts": row.get("ts", ""),
                  "old_path": row["img_name"], "error": ""}
        try:
            values = tuple(float(row[k]) for k in PARAM_COLUMNS)
            if not all(math.isfinite(v) for v in values):
                raise ValueError("拍摄参数存在NaN或无穷值")
            if values[2] <= 0 or not all(0 < v < 180 for v in values[3:]):
                raise ValueError("倍率应大于0，视场角应在0至180度之间")
            record.update(values=values, ptz=list(values[:3]),
                          viewing_angle_dict={"x": values[3], "y": values[4]})
        except (ValueError, TypeError) as exc:
            record["error"] = str(exc)
        index[key].append(record)
    return index


def match_image(task_name, image_path, index):
    candidates = index.get((normalize_match_name(task_name), normalize_match_name(image_path.name)), [])
    audit = {"task_name": task_name, "image_name": image_path.name,
             "local_path": str(image_path.resolve()), "status": "", "selected_csv_row": "",
             "candidate_csv_rows": ";".join(str(c["csv_row"]) for c in candidates),
             "details": json.dumps(json_ready(candidates), ensure_ascii=False)}
    if not candidates:
        audit["status"] = "missing"
        return None, audit
    override = CSV_ROW_OVERRIDES.get((task_name, image_path.name))
    if override is not None:
        selected = [c for c in candidates if c["csv_row"] == override]
        if len(selected) != 1 or selected[0]["error"]:
            audit["status"] = "invalid_override"
            return None, audit
        chosen = selected[0]
        audit["status"] = "manual_override"
    else:
        # candidates 按CSV读取顺序保存；取最后一条匹配记录，非按ts排序。
        chosen = candidates[-1]
        if chosen["error"]:
            audit["selected_csv_row"] = chosen["csv_row"]
            audit["status"] = "invalid_parameters"
            return None, audit
        audit["status"] = "matched" if len(candidates) == 1 else "last_match_selected"
    audit["selected_csv_row"] = chosen["csv_row"]
    # 按最终选中的记录判断来源，不再让较早记录的不同来源阻止处理。
    source_parts = chosen["old_path"].replace("\\", "/").casefold().split("/")
    if any(part.casefold() in source_parts for part in EXCLUDE_OLD_PATH_PARTS):
        audit["status"] = "excluded_source"
        return None, audit
    return {"image_path": str(image_path.resolve()), "ptz": chosen["ptz"],
            "viewing_angle_dict": chosen["viewing_angle_dict"], "csv_row": chosen["csv_row"],
            "old_path": chosen["old_path"]}, audit


def process_task(task_name, matched, output, solve, dedup):
    all_targets, images = [], []
    for item in matched:
        start = time.perf_counter_ns()
        targets = list(solve(list(item["ptz"]), dict(item["viewing_angle_dict"]),
                             item["image_path"], CLASSES_VALUE, CONF_VALUE))
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
        all_targets.extend(targets)
        images.append({**item, "detection_count": len(targets), "detection_mapping_ms": elapsed})
    before = len(all_targets)
    # 当前工具函数det[4]为类别编号；在去重函数可能修改输入前统计、保存。
    before_class = Counter(int(d[4]) for d in all_targets)
    write_json(output / "detections_before.json", all_targets)
    if before:
        start = time.perf_counter_ns()
        labels, groups, stats = dedup(all_targets, tau=OVERLAP_THRESHOLD, verbose=False)
        dedup_ms = (time.perf_counter_ns() - start) / 1_000_000
        timing_status = "measured"
    else:
        labels, groups, stats = [], {}, {"N": 0, "C": 0, "per_class_count": {}}
        dedup_ms, timing_status = "", "not_run_empty_input"
    after = int(stats["C"])
    after_class = {int(k): int(v) for k, v in stats["per_class_count"].items()}
    if not 0 <= after <= before or sum(after_class.values()) != after:
        raise ValueError("去重输出计数不一致")
    classes = set(before_class) | set(after_class) | set(CLASSES_VALUE or [])
    class_rows = []
    for category in sorted(classes):
        b, a = before_class.get(category, 0), after_class.get(category, 0)
        if not 0 <= a <= b:
            raise ValueError(f"类别{category}的去重数量异常")
        class_rows.append({"task_name": task_name, "class_id": category,
                           "before_count": b, "after_count": a, "removed_records": b-a})
    row = {"task_name": task_name, "status": "success", "image_count": len(matched),
           "before_count": before, "after_count": after, "removed_records": before-after,
           "dedup_time_ms": dedup_ms, "timing_status": timing_status,
           "detection_mapping_ms": sum(i["detection_mapping_ms"] for i in images),
           "before_per_class": json.dumps(dict(before_class)),
           "after_per_class": json.dumps(after_class), "error": ""}
    detail = {"summary": row, "images": images, "stats": stats, "groups": groups, "labels": labels}
    write_json(output / "summary.json", detail)
    if SAVE_CROPS and before:
        try:
            detail["crops"] = save_crops(groups, output / "crops")
        except Exception as exc:
            detail["crop_error"] = str(exc)
        write_json(output / "summary.json", detail)
    return row, class_rows


def save_previous_crops():
    if not PREVIOUS_RUN_DIR.strip():
        raise ValueError("请设置PREVIOUS_RUN_DIR为已有batch结果目录")
    previous = Path(PREVIOUS_RUN_DIR)
    summaries = sorted(previous.glob("*/summary.json"))
    if not summaries:
        raise FileNotFoundError("指定目录中未找到任务summary.json")
    for path in summaries:
        try:
            detail = json.loads(path.read_text(encoding="utf-8"))
            if detail["summary"]["status"] != "success":
                continue
            detail["crops"] = save_crops(detail["groups"], path.parent / "crops")
            write_json(path, detail)
            print(path.parent.name, detail["crops"])
        except Exception as exc:
            print(f"裁剪失败 {path.parent.name}: {exc}")


def capture_name_time(name):
    name = normalize_match_name(name)
    parsed = re.fullmatch(r"\d{8}_\d{6}-(\d{8}_\d{6})\.[^.]+", name)
    if not parsed:
        raise ValueError(f"无法解析抓拍时间: {name}")
    return datetime.strptime(parsed.group(1), "%Y%m%d_%H%M%S")


def align_second_captures(task_name, paths, index):
    """整组有序一对一匹配，最小化总时间差；最优解不唯一时不自动选。"""
    if not paths:
        return [], []
    log_records = []
    for (task, _), records in index.items():
        if task != normalize_match_name(task_name):
            continue
        chosen = records[-1]  # 相同日志文件名多条参数仍采用最后一条
        parts = chosen["old_path"].replace("\\", "/").casefold().split("/")
        if any(part.casefold() in parts for part in EXCLUDE_OLD_PATH_PARTS):
            continue
        log_records.append(chosen)
    audit_rows = [{"task_name": task_name, "image_name": p.name,
                   "local_path": str(p.resolve()), "status": "", "selected_csv_row": "",
                   "candidate_csv_rows": "", "details": "", "matched_log_image": "",
                   "time_delta_s": ""} for p in paths]
    try:
        ordered = sorted(zip(paths, audit_rows), key=lambda pair: (capture_name_time(pair[0].name), pair[0].name))
        logs = sorted(log_records, key=lambda r: (capture_name_time(r["old_path"]), r["csv_row"]))
        img_times = [capture_name_time(p.name) for p, _ in ordered]
        log_times = [capture_name_time(r["old_path"]) for r in logs]
    except ValueError as exc:
        for audit in audit_rows:
            audit.update(status="invalid_time_format", details=str(exc))
        return [], audit_rows
    n, m = len(paths), len(logs)
    # 候选必须来自同一任务，时间差在允许窗口内；记录完整候选方便人工复核。
    costs = [[None] * m for _ in range(n)]
    for i, (path, audit) in enumerate(ordered):
        override = CSV_ROW_OVERRIDES.get((task_name, path.name))
        candidates = []
        for j, record in enumerate(logs):
            delta = (img_times[i] - log_times[j]).total_seconds()
            allowed = (record["csv_row"] == override) if override is not None else (
                SECOND_CAPTURE_MIN_DELAY_S <= delta <= SECOND_CAPTURE_MAX_DELAY_S)
            if not allowed:
                continue
            candidates.append({**record, "time_delta_s": delta})
            if not record["error"]:
                costs[i][j] = abs(delta)
        audit["candidate_csv_rows"] = ";".join(str(r["csv_row"]) for r in candidates)
        audit["details"] = json.dumps(json_ready(candidates), ensure_ascii=False)
    # dp[i][j]：前i张图片匹配前j条日志，可跳过日志，不可跳过图片。
    infinity = float("inf")
    dp = [[infinity] * (m+1) for _ in range(n+1)]
    ways = [[0] * (m+1) for _ in range(n+1)]
    action = [[None] * (m+1) for _ in range(n+1)]
    for j in range(m+1):
        dp[0][j], ways[0][j] = 0, 1
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j], ways[i][j], action[i][j] = dp[i][j-1], ways[i][j-1], "skip"
            c = costs[i-1][j-1]
            if c is None or not ways[i-1][j-1]:
                continue
            value = dp[i-1][j-1] + c
            if value < dp[i][j]:
                dp[i][j], ways[i][j], action[i][j] = value, ways[i-1][j-1], "take"
            elif value == dp[i][j]:
                ways[i][j] = min(2, ways[i][j] + ways[i-1][j-1])
    if ways[n][m] != 1:
        status = "second_capture_no_alignment" if not ways[n][m] else "second_capture_ambiguous"
        for audit in audit_rows:
            audit["status"] = status
        return [], audit_rows
    pairs = []
    i, j = n, m
    while i:
        if action[i][j] == "take":
            pairs.append((i-1, j-1))
            i -= 1
        j -= 1
    matched = []
    for i, j in reversed(pairs):
        path, audit = ordered[i]
        record = logs[j]
        delta = (img_times[i]-log_times[j]).total_seconds()
        manual = (task_name, path.name) in CSV_ROW_OVERRIDES
        audit.update(status="second_capture_manual" if manual else "second_capture_time_aligned",
                     selected_csv_row=record["csv_row"], matched_log_image=file_basename(record["old_path"]),
                     time_delta_s=delta)
        matched.append({"image_path": str(path.resolve()), "ptz": record["ptz"],
                        "viewing_angle_dict": record["viewing_angle_dict"], "csv_row": record["csv_row"],
                        "old_path": record["old_path"], "time_delta_s": delta,
                        "matching_method": audit["status"]})
    return matched, audit_rows


def main():
    if RUN_MODE == "save_crops_only":
        return save_previous_crops()
    if RUN_MODE not in {"count", "check"}:
        raise ValueError("RUN_MODE配置错误")
    root = Path(TASKS_ROOT_DIR).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    # 在创建输出目录前扫描输入，避免将输出作为新任务。
    tasks = [(p, collect_images(p)) for p in sorted(root.iterdir()) if p.is_dir()]
    tasks = [(p, images) for p, images in tasks if images]
    if not tasks:
        raise ValueError("未找到任务图片，根目录应为包含任务子文件夹的save目录")
    index = read_parameter_index(METADATA_CSV_PATH)
    run_dir = Path(SAVE_ROOT_DIR).resolve() / datetime.now().strftime("batch_csv_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "run_config.json", {"input_root": root, "metadata_csv": METADATA_CSV_PATH,
        "classes": CLASSES_VALUE, "confidence": CONF_VALUE, "overlap_threshold": OVERLAP_THRESHOLD,
        "mode": RUN_MODE, "save_crops": SAVE_CROPS,
        "duplicate_policy": "last_csv_match_with_manual_override_priority", "excluded_old_path_parts": EXCLUDE_OLD_PATH_PARTS,
        "second_capture_delay_range_s": [SECOND_CAPTURE_MIN_DELAY_S, SECOND_CAPTURE_MAX_DELAY_S],
        "row_overrides": [{"task_name": k[0], "image_name": k[1], "csv_row": v}
                          for k,v in CSV_ROW_OVERRIDES.items()]})
    prepared, audit_rows = [], []
    for folder, images in tasks:
        matched, errors = [], []
        secondary = [p for p in images if re.match(r"^2-\d{8}_\d{6}-", p.name)]
        ordinary = [p for p in images if p not in secondary]
        for path in ordinary:
            item, audit = match_image(folder.name, path, index)
            audit_rows.append(audit)
            if item is not None:
                matched.append(item)
            elif audit["status"] != "excluded_source":
                errors.append(f"{path.name}: {audit['status']}")
        second_matches, second_audits = align_second_captures(folder.name, secondary, index)
        matched.extend(second_matches)
        audit_rows.extend(second_audits)
        for audit in second_audits:
            if audit["status"] not in {"second_capture_time_aligned", "second_capture_manual"}:
                errors.append(f"{audit['image_name']}: {audit['status']}")
        prepared.append((folder, matched, errors))
    write_csv(run_dir / "metadata_match_audit.csv", audit_rows, AUDIT_FIELDS)
    print("匹配检查：", dict(Counter(a["status"] for a in audit_rows)))
    print("匹配检查表：", run_dir / "metadata_match_audit.csv")
    if RUN_MODE == "check":
        return
    solve = dedup = None
    # 仅在确实存在可计算任务时加载原项目；此脚本不查询或控制相机。
    if any(m and not e for _, m, e in prepared):
        from utils.spherical_count_geodesic_new import solve_pt_for_image_new, dedup_spherical_mutual_best_by_image
        solve, dedup = solve_pt_for_image_new, dedup_spherical_mutual_best_by_image
    rows, class_rows = [], []
    for folder, matched, errors in prepared:
        output = run_dir / folder.name
        output.mkdir()
        row = dict.fromkeys(SUMMARY_FIELDS, "")
        row.update(task_name=folder.name, image_count=len(matched))
        if errors:
            row.update(status="metadata_error", error="; ".join(errors))
            write_json(output / "metadata_errors.json", errors)
            print(f"暂停任务 {folder.name}: 拍摄参数缺失、无效或手动行号错误，参见匹配检查表")
        elif not matched:
            row.update(status="no_capture_images", error="没有可计数的抓拍图")
        else:
            try:
                row, category_result = process_task(folder.name, matched, output, solve, dedup)
                class_rows.extend(category_result)
                print(f"{folder.name}: {row['before_count']} -> {row['after_count']}, {row['dedup_time_ms']} ms")
            except Exception as exc:
                row.update(status="failed", error=str(exc))
                (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"任务失败 {folder.name}: {exc}")
        rows.append(row)
        write_csv(run_dir / "task_counting_summary.csv", rows, SUMMARY_FIELDS)
        write_csv(run_dir / "category_counting_summary.csv", class_rows, CLASS_FIELDS)
    print(f"完成，成功任务 {sum(r['status']=='success' for r in rows)}/{len(rows)}。输出：{run_dir}")
    return rows


if __name__ == "__main__":
    main()
