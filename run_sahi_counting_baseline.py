# -*- coding: utf-8 -*-
"""SAHI检测置信度扫描及四方法比较：Windows PyCharm直接运行，无命令行参数。

扫描0.05--0.10，牛马与水鸟分别选一个组级阈值，不逐任务挑选。
完整保存所有档位；选择指标使用两份参考下的平均MAE，不平均人工真值。
阈值选择与最终统计使用同一批任务：输出明确标为探索性拟合结果。
每个阈值重新调用官方SAHI推理，不通过事后过滤近似替代。

WV-YOLO直接使用Excel“检测”列，不单独重跑；只新增SAHI推理。
SAHI自身仍保留整图融合分支，这是该基线的一部分，不作为新的WV-YOLO结果。
Zoom-in sum及Proposed复用先前导出的per_task_counting_errors.csv中的预测数量；
重新相对当前Excel的R1/R2计算误差，输出四种方法的统一比较，不重跑抓拍或去重。

原文对应：Akyon et al., ICIP 2022, DOI 10.1109/ICIP46576.2022.9897990。
默认复现第3节切片推理，采用第4节/Table 1的 SAHI+FI+PO（无SF）配置：
640x640切片、25%重叠、整图融合、IoU-NMS阈值0.5。
调用作者官方sahi库，而非自写滑窗替代。与原文结果复刻的区别：
骨干改用本文的官方YOLOv8n；网络imgsz沿用本文原实验，不照搬FCOS/VFNet/TOOD
的800--1333像素resize；不进行切片微调，不复刻VisDrone/xView上的AP表。
因此应报告为“SAHI推理在YOLOv8n上的适配比较”，不能声称复现原论文全部结果。

依赖：在原YOLO环境安装 sahi pillow openpyxl；不要盲目升级原torch/ultralytics。
只读原图与人工参考，不改动标注、不运行摄像头、不训练、不加入人工框。
直接读取 原始数据/类别/box/任务号 目录，选文件名不含box且非副本的广角原图。
判断只检查文件名，不检查整个路径（父目录本身名为box）。不移动/删除原文件。
文件名应含任务号，例如20260127_102230.jpg；也支持2-任务号-拍摄时间.jpg。
全部参数在下方集中修改。先设置MAX_TASKS_PER_GROUP=1检查，再改None跑全部。
"""

from pathlib import Path

# ==================== 配置区 ====================
DATA_ROOT = Path(r"D:\pyprogramfile\static_capture\计数数据")
MODEL_PATH = Path(r"D:\pyprogramfile\static_capture\yolov8n.pt")
OUTPUT_PARENT = DATA_ROOT / "sahi_counting_results"
EXISTING_COUNTING_RECORDS = DATA_ROOT / "counting_revision_results2\\analysis_20261203_145108_055653/per_task_counting_errors.csv"
PROPOSED_TAU_C = 0.1             # 必须与论文报告的Proposed设置一致
WATERBIRD_CONFIDENCE = 0.1     # 仅初始化；扫描以CONFIDENCE_GRID为准
GRAZING_CONFIDENCE = 0.1        # 仅初始化；扫描以CONFIDENCE_GRID为准
DEVICE = "cpu"                  # SAHI运行设备；旧WV-YOLO没有耗时记录，不作耗时比较
IMAGE_SIZE = 640                 # 网络imgsz，必须核对原实验；不是保存图像的分辨率
DETECTOR_NMS_IOU = 0.7           # YOLO内部NMS
MAX_DETECTIONS = 300             # YOLO默认；与原实验保持一致
RECT = True                     # YOLO矩形填充，与原调用保持一致
SLICE_HEIGHT = 640
SLICE_WIDTH = 640
OVERLAP_HEIGHT = 0.25
OVERLAP_WIDTH = 0.25
PERFORM_STANDARD_PRED = True     # SAHI融合整图分支
POSTPROCESS_TYPE = "NMS"         # 与原论文的抑制式后处理一致
POSTPROCESS_METRIC = "IOU"
POSTPROCESS_MATCH_THRESHOLD = 0.5  # 原文第4节Tm=0.5；与YOLO内部NMS不是同一参数
SAHI_METHOD_NAME = "SAHI" + ("+FI" if PERFORM_STANDARD_PRED else "") + (
    "+PO" if OVERLAP_HEIGHT > 0 or OVERLAP_WIDTH > 0 else "")
COMPARISON_METHODS = ("WV-YOLO", SAHI_METHOD_NAME, "Zoom-in sum", "Proposed")
MAX_TASKS_PER_GROUP = None       # 首次试运行可设1；正式全量设None
SAVE_VISUALS = True
WARMUP = True
CONFIDENCE_GRID = [0.1]
SAVE_SCAN_VISUALS = False  # 默认只保存最终选中阈值的图，所有档位均保存检测框JSON
# 每类选一个阈值：最小化(MAE_R1+MAE_R2)/2；同分取平均RMSE较小者，再取较低阈值。
# 在同一批任务上选择并报告，属于探索性结果，不能当作独立测试性能。

GROUPS = [
    {
        "name": "Waterbirds",
        "image_dir": DATA_ROOT / "原始数据" / "水鸟" / "box",
        "image_layout": "task_folders", # box/任务号/原图；也支持flat：每类目录一任务一张
        "reference_xlsx": DATA_ROOT / "水鸟数据标注_广角+细节.xlsx",
        "classes": [14],        # COCO bird
        "confidence": WATERBIRD_CONFIDENCE,
        "expected_tasks": 25,
    },
    {
        "name": "Grazing animals",
        "image_dir": DATA_ROOT / "原始数据" / "牛马" / "box",
        "image_layout": "task_folders",
        "reference_xlsx": DATA_ROOT / "牛马数据标注_广角+细节.xlsx",
        "classes": [17,18,19], # COCO horse/sheep/cow；如原实验不同则修改
        "confidence": GRAZING_CONFIDENCE,
        "expected_tasks": 13,
    },
]
# 原实验若逐任务置信度不同，在此填写，优先于每类统一confidence。
# 例：("Waterbirds", "20260127_102230"): 0.05,
TASK_CONFIDENCE_OVERRIDES = {}
REFERENCE_SHEET = None           # None自动查找唯一匹配的工作表
REFERENCE_COLUMNS = {"task": "任务号", "R1": "真实数量1", "R2": "真实数量2", "wv": "检测"}
# =================================================

import csv
import hashlib
import importlib.metadata
import inspect
import json
import math
import platform
import re
import sys
import time
from datetime import datetime

TASK_RE = re.compile(r"\d{8}_\d{6}")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def is_original_wide_image(path, task):
    """按用户目录规则判断：允许父目录叫box；排除boxs、box、Windows副本。"""
    if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
        return False
    name = path.stem.casefold()
    if "box" in name or "副本" in name or "copy" in name:
        return False
    if re.search(r"[（(]\s*\d+\s*[）)]$", name):
        return False
    ids = TASK_RE.findall(path.stem)
    # 不强制第二个时间戳与任务时间相同：初始截图也可能晚于任务开始。
    return bool(ids) and ids[0] == task


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def count_value(value, label):
    require(not isinstance(value, bool) and value is not None, label + "为空或不是整数")
    n = float(value)
    require(math.isfinite(n) and n >= 0 and n.is_integer(), label + "必须为非负整数")
    return int(n)


def load_references(path):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=False)
    matches = []
    try:
        for sheet in book:
            if REFERENCE_SHEET and sheet.title != REFERENCE_SHEET:
                continue
            iterator = iter(sheet.iter_rows(values_only=True))
            header = next(iterator, ())
            names = [str(v).strip() if v is not None else "" for v in header]
            if not all(v in names for v in REFERENCE_COLUMNS.values()):
                continue
            require(all(names.count(v) == 1 for v in REFERENCE_COLUMNS.values()), "参考列名重复")
            indices = {k: names.index(v) for k, v in REFERENCE_COLUMNS.items()}
            records = {}
            for rowno, row in enumerate(iterator, 2):
                task = row[indices["task"]]
                if task is None or not str(task).strip():
                    continue
                task = str(task).strip()
                require(TASK_RE.fullmatch(task), "参考任务号格式不正确：" + task)
                require(task not in records, "参考任务重复：" + task)
                record = {}
                for k in ("R1", "R2", "wv"):
                    v = row[indices[k]]
                    require(not (isinstance(v, str) and v.startswith("=")),
                            "参考表存在公式，请先另存数值副本：行{} {}".format(rowno, k))
                    record[k] = count_value(v, task + " " + k)
                records[task] = record
            matches.append(records)
    finally:
        book.close()
    require(len(matches) == 1, "参考表须有唯一工作表包含：" + str(REFERENCE_COLUMNS))
    require(matches[0], "参考计数为空")
    return matches[0]


def collect_tasks(groups):
    tasks = []
    for group in groups:
        folder = Path(group["image_dir"])
        require(folder.is_dir(), "不存在广角原图目录：" + str(folder))
        refs = load_references(group["reference_xlsx"])
        require(len(refs) == group["expected_tasks"], "参考任务数与expected_tasks不符：" + group["name"])
        images = {}
        layout = group.get("image_layout", "task_folders")
        require(layout in ("task_folders", "flat"), "image_layout须为task_folders或flat")
        for task in sorted(refs):
            source = folder / task if layout == "task_folders" else folder
            require(source.is_dir(), "缺少任务图像目录：" + str(source))
            candidates = [p for p in sorted(source.iterdir()) if is_original_wide_image(p, task)]
            require(len(candidates) == 1,
                    "任务{}需要唯一的不含box且非副本的广角原图；找到{}张：{}；目录={}".format(
                        task, len(candidates), [p.name for p in candidates], source))
            images[task] = candidates[0]
            print("[读图] {} -> {}".format(task, candidates[0]))
        chosen = sorted(images)
        if MAX_TASKS_PER_GROUP is not None:
            require(isinstance(MAX_TASKS_PER_GROUP, int) and MAX_TASKS_PER_GROUP > 0,
                    "MAX_TASKS_PER_GROUP须为正整数或None")
            chosen = chosen[:MAX_TASKS_PER_GROUP]
        for task in chosen:
            conf = TASK_CONFIDENCE_OVERRIDES.get((group["name"], task), group["confidence"])
            require(conf is not None, "请填写原实验置信度：{} / {}".format(group["name"], task))
            conf = float(conf)
            require(0 < conf < 1, "confidence必须在0到1之间")
            tasks.append(dict(domain=group["name"], task_id=task, image=images[task],
                              confidence=conf, classes=list(group["classes"]), **refs[task]))
    require(tasks, "没有任务")
    return tasks


def compute_metrics(rows):
    output = []
    domains = sorted({r["domain"] for r in rows})
    for domain in domains:
        for method in COMPARISON_METHODS:
            items = [r for r in rows if r["domain"] == domain and r["method"] == method]
            require(items, "缺少比较方法结果：{} {}".format(domain, method))
            for ref in ("R1", "R2"):
                errors = [r["estimated_count"] - r[ref] for r in items]
                n = len(errors)
                total_ref = sum(r[ref] for r in items)
                output.append(dict(domain=domain, method=method, reference=ref, task_count=n,
                    tau_c=PROPOSED_TAU_C if method == "Proposed" else None,
                    full_run=MAX_TASKS_PER_GROUP is None, reference_total=total_ref,
                    predicted_total=sum(r["estimated_count"] for r in items),
                    mean_signed_error=sum(errors) / n,
                    MAE=sum(abs(e) for e in errors) / n,
                    RMSE=math.sqrt(sum(e * e for e in errors) / n),
                    NAE_pct=100 * sum(abs(e) for e in errors) / total_ref if total_ref else None))
    return output


def load_existing_counts(path, tasks):
    """只复用原始预测数量，不把旧误差或旧人工计数作为本次参考。"""
    require(Path(path).is_file(), "请设置已有逐任务统计文件路径：" + str(path))
    selected = {(t["domain"], t["task_id"]) for t in tasks}
    counts, seen = {}, set()
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"domain", "method", "tau_c", "reference", "task_id", "estimated_count"}
        require(required.issubset(reader.fieldnames or []), "已有统计CSV缺列：" + str(required))
        for r in reader:
            domain, task, method = r["domain"].strip(), r["task_id"].strip(), r["method"].strip()
            if (domain, task) not in selected or method not in ("Zoom-in sum", "Proposed"):
                continue
            if method == "Proposed":
                require(r["tau_c"].strip(), "Proposed行缺少tau_c：" + task)
                if not math.isclose(float(r["tau_c"]), PROPOSED_TAU_C, rel_tol=0, abs_tol=1e-9):
                    continue
            ref = r["reference"].strip()
            require(ref in ("R1", "R2"), "已有记录的reference须为R1/R2：" + task)
            key = (domain, task, method)
            row_key = key + (ref,)
            require(row_key not in seen, "已有计数文件存在重复方法/任务/参考行：" + str(row_key))
            seen.add(row_key)
            value = count_value(r["estimated_count"], "已有预测数量 " + task)
            require(key not in counts or counts[key] == value,
                    "相同任务方法在两份参考下的预测数量不一致：" + str(key))
            counts[key] = value
    for domain, task in sorted(selected):
        for method in ("Zoom-in sum", "Proposed"):
            key = (domain, task, method)
            require(key in counts, "缺少已有计数：{}；Proposed需tau={}".format(key, PROPOSED_TAU_C))
    return counts


def filter_predictions(result, class_ids):
    return [p for p in result.object_prediction_list if int(p.category.id) in class_ids]


def serialize_predictions(predictions):
    return [dict(class_id=int(p.category.id), class_name=p.category.name,
                 confidence=float(p.score.value), xyxy=[float(v) for v in p.bbox.to_xyxy()])
            for p in predictions]


def save_visual(image, predictions, path):
    from PIL import ImageDraw
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for index, p in enumerate(predictions, 1):
        box = tuple(p.bbox.to_xyxy())
        draw.rectangle(box, outline=(255, 30, 30), width=2)
        draw.text((box[0], max(0, box[1] - 12)), "{} {} {:.2f}".format(
            index, p.category.name, p.score.value), fill=(255, 30, 30))
    canvas.save(path)


def check_predictor(model, task):
    # 检查下层YOLO实际接收了配置，防止看似设置成功但未生效。
    args = model.model.predictor.args
    expected = dict(iou=DETECTOR_NMS_IOU, max_det=MAX_DETECTIONS,
                    rect=RECT, agnostic_nms=False, conf=task["confidence"])
    for k, value in expected.items():
        actual = getattr(args, k)
        require(actual == value, "实际YOLO参数{}={}，预期{}；请检查版本/配置".format(k, actual, value))
    actual_size = getattr(args, "imgsz")
    require(actual_size == IMAGE_SIZE or actual_size == [IMAGE_SIZE, IMAGE_SIZE]
            or actual_size == [IMAGE_SIZE], "实际imgsz与IMAGE_SIZE不一致：" + str(actual_size))


def summarize_scan(scan_rows, grid):
    """每一档均评价同一组任务；返回双参考明细及组级选择分数。"""
    detailed, scores = [], []
    for domain in sorted({r['domain'] for r in scan_rows}):
        expected_tasks = None
        for confidence in grid:
            items = [r for r in scan_rows if r['domain'] == domain and r['confidence'] == confidence]
            require(items, '扫描结果缺少档位：{} {}'.format(domain, confidence))
            ids = [r['task_id'] for r in items]
            require(len(set(ids)) == len(ids), '同一档位存在重复任务')
            if expected_tasks is None:
                expected_tasks = set(ids)
            require(set(ids) == expected_tasks, '各档位任务集合不同，不能选择阈值')
            per_ref, total_abs = {}, 0
            for ref in ('R1', 'R2'):
                errors = [r['estimated_count'] - r[ref] for r in items]
                n, total = len(items), sum(r[ref] for r in items)
                absolute = sum(abs(e) for e in errors)
                total_abs += absolute
                row = dict(domain=domain, confidence=confidence, reference=ref, task_count=n,
                    mean_signed_error=sum(errors) / n, MAE=absolute / n,
                    RMSE=math.sqrt(sum(e * e for e in errors) / n),
                    NAE_pct=100 * absolute / total if total else None,
                    evaluation_type='exploratory_selection_and_evaluation_on_same_tasks')
                per_ref[ref] = row
                detailed.append(row)
            scores.append(dict(domain=domain, confidence=confidence, task_count=len(items),
                MAE_R1=per_ref['R1']['MAE'], MAE_R2=per_ref['R2']['MAE'],
                selection_mean_MAE=(per_ref['R1']['MAE'] + per_ref['R2']['MAE']) / 2,
                RMSE_R1=per_ref['R1']['RMSE'], RMSE_R2=per_ref['R2']['RMSE'],
                tie_break_mean_RMSE=(per_ref['R1']['RMSE'] + per_ref['R2']['RMSE']) / 2,
                ME_R1=per_ref['R1']['mean_signed_error'], ME_R2=per_ref['R2']['mean_signed_error'],
                NAE_pct_R1=per_ref['R1']['NAE_pct'], NAE_pct_R2=per_ref['R2']['NAE_pct'],
                total_absolute_error_both_references=total_abs,
                evaluation_type='exploratory_selection_and_evaluation_on_same_tasks'))
    return detailed, scores


def select_group_confidences(scores):
    chosen = {}
    for domain in sorted({r['domain'] for r in scores}):
        candidates = [r for r in scores if r['domain'] == domain]
        # 同一组各档任务数相同，用整数绝对误差和比较，避免浮点数造成假并列。
        minimum = min(r['total_absolute_error_both_references'] for r in candidates)
        tied = [r for r in candidates if r['total_absolute_error_both_references'] == minimum]
        selected = min(tied, key=lambda r: (r['tie_break_mean_RMSE'], r['confidence']))
        chosen[domain] = dict(selected, primary_MAE_tied_confidences=[r['confidence'] for r in tied])
    return chosen


def make_comparison_rows(tasks, scan_rows, chosen, existing):
    results = []
    index = {(r['domain'], r['task_id'], r['confidence']): r for r in scan_rows}
    for task in tasks:
        conf = chosen[task['domain']]['confidence']
        selected = index[(task['domain'], task['task_id'], conf)]
        for method in COMPARISON_METHODS:
            if method == SAHI_METHOD_NAME:
                row = dict(selected)
                row['selection_note'] = 'group_threshold_selected_on_same_tasks; exploratory'
            else:
                value = task['wv'] if method == 'WV-YOLO' else existing[(task['domain'], task['task_id'], method)]
                row = dict(domain=task['domain'], task_id=task['task_id'], method=method,
                    image_path=str(task['image']), width=selected['width'], height=selected['height'],
                    confidence=None, classes='|'.join(map(str, task['classes'])), estimated_count=value,
                    R1=task['R1'], R2=task['R2'], original_wv_count=task['wv'],
                    inference_wall_time_s=None,
                    count_source='Excel:检测' if method == 'WV-YOLO' else 'existing recorded estimated_count',
                    tau_c=PROPOSED_TAU_C if method == 'Proposed' else None,
                    selection_note='reused count; original detector confidence not inferred from SAHI scan')
            results.append(row)
    return results


def draw_serialized(image, records, path):
    from PIL import ImageDraw
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(records, 1):
        box = tuple(r['xyxy'])
        draw.rectangle(box, outline=(255, 30, 30), width=2)
        draw.text((box[0], max(0, box[1] - 12)), '{} {} {:.2f}'.format(
            i, r['class_name'], r['confidence']), fill=(255, 30, 30))
    canvas.save(path)


def run():
    grid = [float(v) for v in CONFIDENCE_GRID]
    require(grid and len(grid) == len(set(grid)), '置信度列表为空或重复')
    require(all(0.05 <= v <= 0.2 for v in grid), '本实验置信度须在0.05到0.10之间')
    grid = sorted(grid)
    require(not TASK_CONFIDENCE_OVERRIDES, '扫描模式不使用逐任务阈值，请将TASK_CONFIDENCE_OVERRIDES设为{}')
    require(MODEL_PATH.is_file(), '模型权重不存在：' + str(MODEL_PATH))
    tasks = collect_tasks(GROUPS)
    existing = load_existing_counts(EXISTING_COUNTING_RECORDS, tasks)
    from PIL import Image
    import torch
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    require('perform_standard_pred' in inspect.signature(get_sliced_prediction).parameters,
            '当前SAHI接口缺少perform_standard_pred')
    out = OUTPUT_PARENT / datetime.now().strftime('scan_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in ('sahi', 'ultralytics', 'torch', 'torchvision', 'numpy', 'Pillow', 'openpyxl'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'not installed'
    rule = '(MAE_R1+MAE_R2)/2 minimum per domain; ties: mean RMSE minimum, then confidence minimum'
    config = dict(model_path=str(MODEL_PATH), model_filename=MODEL_PATH.name, model_sha256=sha256(MODEL_PATH),
        versions=versions, python=sys.version, platform=platform.platform(), device=DEVICE,
        confidence_grid=grid, selection_rule=rule, selection_unit='one threshold per scene category, not per task',
        selection_and_evaluation_on_same_tasks=True,
        evaluation_type='exploratory; not independent held-out test performance',
        inference_strategy='rerun official SAHI at every confidence; no post-hoc score filtering approximation',
        image_size=IMAGE_SIZE, detector_nms_iou=DETECTOR_NMS_IOU, max_det=MAX_DETECTIONS,
        rect=RECT, slice_height=SLICE_HEIGHT, slice_width=SLICE_WIDTH,
        overlap_height_ratio=OVERLAP_HEIGHT, overlap_width_ratio=OVERLAP_WIDTH,
        perform_standard_pred=PERFORM_STANDARD_PRED, postprocess_type=POSTPROCESS_TYPE,
        postprocess_match_metric=POSTPROCESS_METRIC, postprocess_match_threshold=POSTPROCESS_MATCH_THRESHOLD,
        postprocess_class_agnostic=False, max_tasks_per_group=MAX_TASKS_PER_GROUP,
        reference_files=[dict(path=str(g['reference_xlsx']), sha256=sha256(g['reference_xlsx'])) for g in GROUPS],
        existing_counting_records=dict(path=str(EXISTING_COUNTING_RECORDS), sha256=sha256(EXISTING_COUNTING_RECORDS),
                                       proposed_tau_c=PROPOSED_TAU_C),
        tasks=[dict(t, image=str(t['image']), image_sha256=sha256(t['image'])) for t in tasks],
        paper_reference=dict(doi='10.1109/ICIP46576.2022.9897990', method_variant=SAHI_METHOD_NAME,
            implementation='authors official sahi package; installed version recorded', slicing_aided_fine_tuning=False,
            adaptations=['detector checkpoint and imgsz explicitly recorded above',
                         'confidence selected on current counting tasks, not fixed to original benchmark 0.01',
                         'evaluated with counting errors, not reproduction of original benchmark AP']),
        timing_note='SAHI inference/tiling/postprocessing wall time only; excludes image IO and exports; no baseline runtime comparison')
    dump_json(out / 'experiment_config.json', config)
    dump_json(out / 'run_status.json', dict(status='running', planned_tasks=len(tasks), confidence_grid=grid))
    print('结果目录：', out)
    print('扫描置信度：', grid)
    print('选择规则：', rule)
    print('注意：使用当前任务选阈值并报告，输出为探索性结果，不是独立测试。')
    scan_rows = []
    try:
        model = AutoDetectionModel.from_pretrained(model_type='ultralytics', model_path=str(MODEL_PATH),
            confidence_threshold=grid[0], device=DEVICE, image_size=IMAGE_SIZE)
        model.model.overrides.update(dict(iou=DETECTOR_NMS_IOU, max_det=MAX_DETECTIONS,
            rect=RECT, agnostic_nms=False, half=False, augment=False, classes=None))

        def sync():
            if str(DEVICE).startswith('cuda'):
                torch.cuda.synchronize()

        def infer(image):
            return get_sliced_prediction(image=image, detection_model=model,
                slice_height=SLICE_HEIGHT, slice_width=SLICE_WIDTH,
                overlap_height_ratio=OVERLAP_HEIGHT, overlap_width_ratio=OVERLAP_WIDTH,
                perform_standard_pred=PERFORM_STANDARD_PRED,
                postprocess_type=POSTPROCESS_TYPE, postprocess_match_metric=POSTPROCESS_METRIC,
                postprocess_match_threshold=POSTPROCESS_MATCH_THRESHOLD,
                postprocess_class_agnostic=False, verbose=0)

        for i, task in enumerate(tasks):
            with Image.open(task['image']) as opened:
                image = opened.convert('RGB')
            for j, conf in enumerate(grid):
                model.confidence_threshold = conf
                if i == 0 and j == 0 and WARMUP:
                    infer(image)
                    sync()
                print('任务{}/{} {} {} conf={:.2f}'.format(i + 1, len(tasks), task['domain'], task['task_id'], conf))
                sync()
                start = time.perf_counter()
                result = infer(image)
                sync()
                elapsed = time.perf_counter() - start
                check_predictor(model, dict(task, confidence=conf))
                preds = filter_predictions(result, task['classes'])
                dest = out / 'scan' / task['domain'].replace(' ', '_') / ('conf_{:.2f}'.format(conf)) / task['task_id']
                dest.mkdir(parents=True, exist_ok=False)
                dump_json(dest / 'detections.json', serialize_predictions(preds))
                if SAVE_SCAN_VISUALS:
                    save_visual(image, preds, dest / 'detections.png')
                scan_rows.append(dict(domain=task['domain'], task_id=task['task_id'], method=SAHI_METHOD_NAME,
                    image_path=str(task['image']), width=image.width, height=image.height, confidence=conf,
                    classes='|'.join(map(str, task['classes'])), estimated_count=len(preds), R1=task['R1'], R2=task['R2'],
                    original_wv_count=task['wv'], inference_wall_time_s=elapsed, count_source='official SAHI inference', tau_c=None))
                write_csv(out / 'confidence_scan_per_task.csv', scan_rows)
                print('  count={} time={:.3f}s'.format(len(preds), elapsed))
        detailed, scores = summarize_scan(scan_rows, grid)
        chosen = select_group_confidences(scores)
        for r in scores:
            r['selected_for_domain'] = r['confidence'] == chosen[r['domain']]['confidence']
        write_csv(out / 'confidence_scan_metrics_by_reference.csv', detailed)
        write_csv(out / 'confidence_scan_summary.csv', scores)
        dump_json(out / 'selected_confidences.json', dict(selection_rule=rule, selected=chosen,
            selection_and_evaluation_on_same_tasks=True, interpretation='exploratory fit; not independent test'))
        final_rows = make_comparison_rows(tasks, scan_rows, chosen, existing)
        write_csv(out / 'per_task_counts.csv', final_rows)
        metrics = compute_metrics(final_rows)
        for r in metrics:
            r['confidence'] = chosen[r['domain']]['confidence'] if r['method'] == SAHI_METHOD_NAME else None
            r['evaluation_type'] = 'selected_on_same_tasks_exploratory' if r['method'] == SAHI_METHOD_NAME else 'fixed_recorded_configuration'
        write_csv(out / 'counting_metrics.csv', metrics)
        if SAVE_VISUALS:
            for task in tasks:
                conf = chosen[task['domain']]['confidence']
                source = out / 'scan' / task['domain'].replace(' ', '_') / ('conf_{:.2f}'.format(conf)) / task['task_id'] / 'detections.json'
                dest = out / 'selected' / task['domain'].replace(' ', '_') / task['task_id']
                dest.mkdir(parents=True, exist_ok=False)
                with Image.open(task['image']) as opened:
                    draw_serialized(opened.convert('RGB'), json.loads(source.read_text(encoding='utf-8')), dest / 'SAHI.png')
        config['selected_confidences'] = {k: v['confidence'] for k, v in chosen.items()}
        dump_json(out / 'experiment_config.json', config)
        dump_json(out / 'run_status.json', dict(status='complete', tasks=len(tasks), scan_rows=len(scan_rows),
            full_run=MAX_TASKS_PER_GROUP is None, selection_and_evaluation_on_same_tasks=True))
        for domain, r in chosen.items():
            print('{}：组级阈值={:.2f}；MAE_R1={:.3f}；MAE_R2={:.3f}；平均MAE={:.3f}'.format(
                domain, r['confidence'], r['MAE_R1'], r['MAE_R2'], r['selection_mean_MAE']))
        print('完成。提供confidence_scan_summary.csv、counting_metrics.csv、selected_confidences.json和experiment_config.json。')
    except Exception as exc:
        dump_json(out / 'run_status.json', dict(status='failed', error=repr(exc), saved_scan_rows=len(scan_rows)))
        raise


if __name__ == '__main__':
    run()


