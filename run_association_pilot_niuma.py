# -*- coding: utf-8 -*-
"""复用固定检测和人工身份，导出、评价或扫描球面去重阈值；无需命令行参数。"""
import copy
import csv
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import time
import posixpath
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

# ===================== 在这里配置；无需命令行参数 =====================
MODE = "batch_sensitivity"  # refresh_csv_and_sensitivity / repair_metadata_and_sensitivity / repair_precision / print_errors / batch_sensitivity / batch_evaluate / batch_export / export / evaluate / sensitivity
TASKS_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\save"
METADATA_CSV_PATH = r"D:\pyprogramfile\static_capture\计数数据\ptz_log_niumaren.csv"
OUTPUT_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\association_pilot"
TAU_C = 0.1
CONFIDENCE = 0.05  # 保留此次牛马实验的检测置信度
CLASSES = [17, 18, 19]    # COCO：马17、羊18、牛19；保留你提供的类别配置
PROJECT_ROOT = ""  # 留空：向上寻找含 utils 的项目目录；也可填写项目根目录
SOURCE_SCRIPT = str(Path(__file__).with_name("association_support.py"))
# 仅单场景evaluate/sensitivity使用：填写含run_config.json的实际pilot目录。
# batch_export不使用此配置；首次牛马导出时留空。
EVALUATION_RUN_DIR = ""
ANNOTATION_FILENAME = "identity_annotations.csv"  # 也支持改为 identity_annotations.xlsx
SENSITIVITY_THRESHOLDS = [0.10, 0.20, 0.30, 0.40,0.50, 0.60, 0.70, 0.80, 0.90]
SAVE_SENSITIVITY_PLOT = False  # 先完成统计，避免同进程导入matplotlib触发OpenMP冲突
# 若需要单场景计数误差，可填原广角人工参考总数；不是抓拍图中人工ID数。
MANUAL_REFERENCE_COUNT = None
BATCH_TASK_COUNT = None  # None：导出当前save目录全部任务；正整数：只导出前N个
# 首次导出时留空；标注完成后填写程序打印的batch_时间戳目录。
# 应包含batch_manifest.json，不能只填写外层association_batch目录。
BATCH_RUN_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\association_batch\batch_metadata_20261023_184943_767871"
# 直接读取本次已完成的敏感性结果；print_errors不会加载检测器或去重模块。
REPORT_RUN_DIR = r""
PRINT_TASK_ERROR_SUMMARY = True
PRINT_IDENTITY_ERROR_DETAILS = True  # 打印错误个体组、真实ID、检测编号及图片
PRINT_PAIR_ERROR_DETAILS = False     # 如需逐一打印所有FP/FN检测对，改为True
# 显式选择是否复用，不再自动关联EVALUATION_RUN_DIR。
# 首次牛马导出无需已有结果：保持[]。以后可填完整的已导出单任务目录列表。
# 复用批次：已包含五组完成标注的目录；如已生成修正后的新批次，可改为该目录。
REUSE_BATCH_DIR = BATCH_RUN_DIR
REUSE_RUN_DIRS = []  # 如需补充单任务复用来源，在列表中填写；不必逐一列出旧批次的五组。
LOG_TIMEZONE_OFFSET_HOURS = 8  # 图片文件名为北京时间；ts为Unix秒时间戳。
# 只从新CSV更新这些任务，其他任务保留现有拍摄参数；扫描仍包含批次内全部任务。
CSV_REFRESH_TASK_IDS = ["20260621_105835"]
# 各任务默认读ANNOTATION_FILENAME；若个别任务另存XLSX，可在此指定。
BATCH_ANNOTATION_FILENAMES = {}  # 例如 {"20260117_111713": "identity_annotations.xlsx"}
# 可选：需要MAE/RMSE/NAE时，填写全部五个任务的广角人工参考总数。
BATCH_MANUAL_REFERENCE_COUNTS = {}  # 例如 {"任务编号": 20, ...}；留空只评关联
# 原脚本若设置了人工日志行号覆盖，请将同样的配置填在此处。
CSV_ROW_OVERRIDES = {}  # 例如 {("任务编号", "图片名.jpg"): 123}
# 从原始拍摄记录核实的逐图片参数；不使用人工身份或统计结果反推这些数值。
# 这里只修正已确认错误的图片，其余图片继续沿用原缓存参数。
VIEW_PARAMETER_OVERRIDES = {
    ("20260621_105853", "20260621_105853-20260621_105857.jpg"): {
        "ptz": [75.6, 1.3, 22.1],
        "viewing_angle_dict": {"x": 3.569999933242798, "y": 2.0},
        "source_ts": 1782010737,
        "source": "用户核实的同名图片原始记录；采集时间为20260621_105857，替换误用的71.3度记录。",
    },
}
# ====================================================================

FIELDS = ["task_id", "view_id", "image_name", "detection_id", "class_id",
          "x1", "y1", "x2", "y2", "gt_id", "status", "note"]
# 人工表不再含坐标；评价始终从原始JSON读取任务、图片、类别和坐标。
ANNOTATION_FIELDS = ["detection_id", "view_id", "image_name", "class_id", "gt_id", "status", "note"]
_RUNTIME_DIAGNOSTIC_FILE = None
_RUNTIME_DIAGNOSTICS = {}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def initialize_runtime_diagnostics():
    """只读安装元数据，不导入NumPy/PyTorch等数值包，不改变OpenMP环境。"""
    global _RUNTIME_DIAGNOSTIC_FILE, _RUNTIME_DIAGNOSTICS
    import importlib.metadata
    candidate = (REUSE_BATCH_DIR if MODE == "batch_export" else BATCH_RUN_DIR) if MODE.startswith("batch_") or MODE in {"print_errors", "repair_precision", "repair_metadata_and_sensitivity", "refresh_csv_and_sensitivity"} else EVALUATION_RUN_DIR
    directory = Path(candidate) if str(candidate).strip() else Path(__file__).resolve().parent
    if not directory.is_dir():
        directory = Path(__file__).resolve().parent
    _RUNTIME_DIAGNOSTIC_FILE = directory / datetime.now().strftime("runtime_diagnostic_%Y%m%d_%H%M%S_%f.json")
    versions = {}
    for name in ["numpy", "torch", "opencv-python", "opencv-python-headless", "scipy", "scikit-learn",
                 "matplotlib", "mkl", "intel-openmp", "llvm-openmp"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    _RUNTIME_DIAGNOSTICS = {"python_executable": sys.executable, "python_version": sys.version,
                            "mode": MODE, "package_versions": versions, "events": []}
    update_runtime_stage("程序启动；尚未导入原去重模块", echo=True)
    print("运行阶段记录：", _RUNTIME_DIAGNOSTIC_FILE, flush=True)


def update_runtime_stage(stage, echo=False):
    if echo:
        print("[阶段]", stage, flush=True)
    if _RUNTIME_DIAGNOSTIC_FILE is not None:
        _RUNTIME_DIAGNOSTICS["last_stage"] = stage
        _RUNTIME_DIAGNOSTICS["events"].append({"time": datetime.now().isoformat(), "stage": stage})
        write_json(_RUNTIME_DIAGNOSTIC_FILE, _RUNTIME_DIAGNOSTICS)


def read_annotation_table(path):
    """读取Excel编辑后的CSV或XLSX；XLSX读取只用Python标准库。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到标注文件：{path}；请检查ANNOTATION_FILENAME。")
    if path.suffix.lower() == ".csv":
        data = path.read_bytes()
        encodings = ("utf-16",) if data.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "gb18030")
        for encoding in encodings:
            try:
                content = data.decode(encoding)
                break
            except UnicodeError:
                continue
        else:
            raise ValueError("无法读取CSV编码，请另存为CSV UTF-8或XLSX。")
        import io
        try:
            dialect = csv.Sniffer().sniff(content[:10000], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        grid = list(csv.reader(io.StringIO(content), dialect))
        return annotation_grid_to_rows(grid)
    if path.suffix.lower() != ".xlsx":
        raise ValueError("标注文件仅支持.csv或.xlsx；旧版.xls请另存为.xlsx。")
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    shared = []
    with zipfile.ZipFile(path) as book:
        if "xl/sharedStrings.xml" in book.namelist():
            strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter("{"+ns["s"]+"}t")) for si in strings]
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        relationships = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in relationships}
        candidates = []
        for sheet in workbook.findall("s:sheets/s:sheet", ns):
            rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = targets[rid]
            xml_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath("xl/"+target)
            tree = ET.fromstring(book.read(xml_path))
            grid = []
            formula_cells = []
            for row in tree.findall("s:sheetData/s:row", ns):
                cells = {}
                for cell in row.findall("s:c", ns):
                    letters = re.match(r"([A-Za-z]+)", cell.attrib.get("r", ""))
                    if not letters:
                        raise ValueError("XLSX单元格缺少列地址。")
                    col = 0
                    for letter in letters.group(1).upper():
                        col = col*26 + ord(letter)-64
                    kind = cell.attrib.get("t", "n")
                    val = cell.find("s:v", ns)
                    text = "" if val is None else (val.text or "")
                    if kind == "inlineStr":
                        text = "".join(t.text or "" for t in cell.findall("s:is//s:t", ns))
                    elif kind == "s":
                        text = shared[int(text)] if text else ""
                    if cell.find("s:f", ns) is not None:
                        formula_cells.append(cell.attrib["r"])
                    cells[col-1] = text
                grid.append([cells.get(i, "") for i in range(max(cells, default=-1)+1)])
            if any({"detection_id", "gt_id", "status"}.issubset({str(v).strip() for v in row}) for row in grid):
                if formula_cells:
                    raise ValueError(f"标注工作表{sheet.attrib['name']}的{formula_cells[0]}含公式；请粘贴为值。")
                candidates.append((sheet.attrib["name"], grid))
        if len(candidates) != 1:
            raise ValueError("XLSX须有且仅有一个包含detection_id、gt_id、status表头的工作表。")
        return annotation_grid_to_rows(candidates[0][1])


def annotation_grid_to_rows(grid):
    required = {"detection_id", "gt_id", "status"}
    header_index = next((i for i, row in enumerate(grid)
                         if required.issubset({str(v).strip() for v in row})), None)
    if header_index is None:
        raise ValueError("缺少标注表头：detection_id、gt_id、status；请保留英文列名。")
    headers = [str(v).strip() for v in grid[header_index]]
    if len([h for h in headers if h]) != len(set(h for h in headers if h)):
        raise ValueError("标注表头存在重复列。")
    rows = []
    for values in grid[header_index+1:]:
        if not any(str(v).strip() for v in values):
            continue
        rows.append({h: str(values[i]).strip() if i < len(values) else ""
                     for i, h in enumerate(headers) if h})
    return rows


def load_source():
    script = Path(SOURCE_SCRIPT)
    if not script.is_file():
        raise FileNotFoundError("请将 capture_counting_source.py 与本脚本放在同一目录。")
    spec = importlib.util.spec_from_file_location("capture_counting_source_pilot", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CLASSES_VALUE = list(CLASSES)
    module.CONF_VALUE = CONFIDENCE
    module.OVERLAP_THRESHOLD = TAU_C
    module.CSV_ROW_OVERRIDES = dict(CSV_ROW_OVERRIDES)
    module.SAVE_CROPS = False
    return module


def activate_project():
    if PROJECT_ROOT:
        root = Path(PROJECT_ROOT)
        if not (root / "utils").is_dir():
            raise FileNotFoundError("PROJECT_ROOT 下没有 utils 文件夹。")
    else:
        root = next((p for p in [Path(__file__).resolve().parent,
                                *Path(__file__).resolve().parents]
                     if (p / "utils").is_dir()), None)
        if root is None:
            raise FileNotFoundError("请放入原项目根目录，或填写 PROJECT_ROOT。")
    sys.path.insert(0, str(root))
    return root


def first_task(source):
    root = Path(TASKS_ROOT_DIR)
    if not root.is_dir():
        raise FileNotFoundError(str(root))
    # 与原脚本一致：按名称排序，只选择直接含图片的任务文件夹。
    for folder in sorted(root.iterdir(), key=lambda p: p.name):
        if folder.is_dir():
            images = source.collect_images(folder)
            if images:
                return folder, images
    raise ValueError("save 目录下未发现直接含图片的任务子文件夹。")


def prepare_task(source, folder, images, run_dir):
    index = source.read_parameter_index(METADATA_CSV_PATH)
    task_key = source.normalize_match_name(folder.name)
    index = resolve_duplicate_parameter_records(source, {k: v for k,v in index.items() if k[0] == task_key})
    secondary = [p for p in images if re.match(r"^2-\d{8}_\d{6}-", p.name)]
    ordinary = [p for p in images if p not in secondary]
    matched, errors, audits = [], [], []
    for path in ordinary:
        item, audit = source.match_image(folder.name, path, index)
        audits.append(audit)
        if item is not None:
            chosen_row = item.get("csv_row")
            selected_record = next((record for records in index.values() for record in records
                                    if record["csv_row"] == chosen_row), None)
            if selected_record is not None:
                item["source_ts"] = selected_record.get("ts")
                item["duplicate_resolution"] = selected_record.get("duplicate_resolution", "single_record")
            matched.append(item)
        elif audit["status"] != "excluded_source":
            errors.append(f"{path.name}: {audit['status']}")
    sm, sa = source.align_second_captures(folder.name, secondary, index)
    matched.extend(sm)
    audits.extend(sa)
    for audit in sa:
        if audit["status"] not in {"second_capture_time_aligned", "second_capture_manual"}:
            errors.append(f"{audit['image_name']}: {audit['status']}")
    source.write_csv(run_dir / "metadata_match_audit.csv", audits, source.AUDIT_FIELDS)
    if errors:
        write_json(run_dir / "metadata_errors.json", errors)
        raise RuntimeError("图片/PTZ匹配未通过；见 metadata_match_audit.csv。不会跳到下一个任务。")
    if not matched:
        raise RuntimeError("第一个任务没有可计数抓拍图；不会跳到下一个任务。")
    return matched


def canonical_path(value):
    return str(value).replace("\\", "/").casefold()


def detection_key(record, class_id=None):
    if len(record) < 7:
        raise ValueError("检测记录不足7个字段，需要实际去重函数以确认结构。")
    box = tuple(float(x) for x in record[:4])
    if not all(math.isfinite(x) for x in box):
        raise ValueError("检测框含非有限值。")
    return (canonical_path(record[6]), int(record[4] if class_id is None else class_id), box)


def prediction_membership(raw, groups, expected_count):
    """严格验证 groups 是否完整保存全部输入实例；不猜测 labels 的排列含义。"""
    if not isinstance(groups, dict):
        raise ValueError("groups不是字典，请提供实际去重函数。")
    raw_counts = Counter(detection_key(d) for d in raw)
    seen, memberships, group_names = Counter(), defaultdict(set), []
    for cls, clusters in groups.items():
        if not isinstance(clusters, dict):
            raise ValueError("groups类别下不是分组字典，请提供实际去重函数。")
        for original_id, records in clusters.items():
            if not records:
                raise ValueError("groups存在空组。")
            pred_id = f"P{len(group_names) + 1:05d}"
            group_names.append({"pred_id": pred_id, "class_id": int(cls),
                                "source_group_key": str(original_id)})
            for d in records:
                key = detection_key(d, cls)
                seen[key] += 1
                memberships[key].add(pred_id)
    if raw_counts != seen:
        raise ValueError("groups与去重前检测记录不能完整一一对应。原始输出已保留；请提供实际去重函数，不进行推测映射。")
    if len(group_names) != int(expected_count):
        raise ValueError("分组数与stats['C']不一致，停止导出身份表。")
    if any(len(v) != 1 for v in memberships.values()):
        raise ValueError("相同图片/类别/检测框对应多个组，无法唯一识别实例；需要原函数返回逐检测身份。")
    return {k: next(iter(v)) for k, v in memberships.items()}, group_names


def render_materials(raw, detail, run_dir, task_name):
    from PIL import Image, ImageDraw, ImageFont

    annotation_dir = run_dir / "annotation"
    numbered_dir = annotation_dir / "numbered_images"
    crops_dir = annotation_dir / "crops"
    numbered_dir.mkdir(parents=True)
    crops_dir.mkdir()
    membership, group_names = prediction_membership(raw, detail["groups"], detail["summary"]["after_count"])
    views = {}
    for item in detail["images"]:
        path = item["image_path"]
        key = canonical_path(path)
        if key in views:
            raise ValueError("同一图片被重复输入。")
        views[key] = (f"V{len(views)+1:03d}", path)
    rows, by_image, predictions = [], defaultdict(list), []
    for i, d in enumerate(raw, 1):
        key = detection_key(d)
        if key[0] not in views:
            raise ValueError("检测记录的图片路径与匹配结果不一致。")
        view_id, path = views[key[0]]
        det_id = f"D{i:05d}"
        row = dict(zip(["x1", "y1", "x2", "y2"], map(float, d[:4])))
        row.update(task_id=task_name, view_id=view_id, image_name=Path(path).name,
                   detection_id=det_id, class_id=int(d[4]), gt_id="", status="", note="")
        rows.append(row)
        by_image[key[0]].append(row)
        predictions.append({"detection_id": det_id, "pred_id": membership[key]})
    font_path = next((p for p in [Path(r"C:\Windows\Fonts\arial.ttf"),
                                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
                      if p.is_file()), None)
    for key, (view_id, path) in views.items():
        with Image.open(path) as source_image:
            # 与检测框坐标相同，不进行EXIF方向变换或尺寸缩放。
            image = source_image.convert("RGB")
        w, h = image.size
        font = ImageFont.truetype(str(font_path), max(16, round(w / 100))) if font_path else ImageFont.load_default()
        draw = ImageDraw.Draw(image)
        line_width = max(2, round(w / 900))
        # 所有框颜色相同；显示D编号，不显示任何预测分组。
        with Image.open(path) as crop_source:
            for row in by_image[key]:
                x1, x2 = sorted([row["x1"], row["x2"]])
                y1, y2 = sorted([row["y1"], row["y2"]])
                box = (max(0, min(w, x1)), max(0, min(h, y1)),
                       max(0, min(w, x2)), max(0, min(h, y2)))
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError(f"空检测框: {row['detection_id']}")
                draw.rectangle(box, outline=(255, 230, 0), width=line_width)
                text = row["detection_id"]
                tb = draw.textbbox((0, 0), text, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                tx = min(max(0, box[0]), max(0, w-tw-6))
                ty = min(max(0, box[1]-th-8), max(0, h-th-6))
                draw.rectangle((tx, ty, tx+tw+6, ty+th+6), fill=(255, 230, 0))
                draw.text((tx+3, ty+3-tb[1]), text, font=font, fill=(0, 0, 0))
                pad_x, pad_y = (box[2]-box[0])*.3, (box[3]-box[1])*.3
                context = (max(0, math.floor(box[0]-pad_x)), max(0, math.floor(box[1]-pad_y)),
                           min(w, math.ceil(box[2]+pad_x)), min(h, math.ceil(box[3]+pad_y)))
                crop_source.convert("RGB").crop(context).save(crops_dir / f"{text}_{view_id}.jpg", quality=95)
        image.save(numbered_dir / f"{view_id}_{Path(path).stem}.jpg", quality=95)
        image.close()
    # 新任务导出精简CSV；可以在Excel中直接编辑，或另存为XLSX再读取。
    annotation_rows = [{k: r.get(k, "") for k in ANNOTATION_FIELDS} for r in rows]
    write_csv(annotation_dir / "identity_annotations.csv", annotation_rows, ANNOTATION_FIELDS)
    write_json(run_dir / "algorithm" / "predicted_ids.json", predictions)
    write_json(run_dir / "algorithm" / "prediction_groups.json", group_names)
    write_json(run_dir / "algorithm" / "annotation_reference.json", rows)
    # 标注文件夹只含中性编号，切勿把 algorithm 文件夹给初次标注者。
    (annotation_dir / "填写说明.txt").write_text(
        "每行是一张抓拍图中的一个原始YOLO检测框。只填写gt_id/status/note；保留detection_id不变。\n"
        "status：valid=真实目标且身份可确认；false_positive=误检；uncertain=身份无法确认。\n"
        "valid必须填写gt_id，例如A001；同一个体在不同图片中填同一个ID，不同个体填不同ID。\n"
        "false_positive和uncertain的gt_id留空，并在note说明原因。每一行都必须填写status。\n"
        "numbered_images是带编号全图；crops是带背景边缘的辅助裁剪图。图像可放大查看。\n"
        "ID只在本任务内有效。不要查看algorithm文件夹，不按预测结果猜测真实身份。\n"
        "可保存为CSV UTF-8，或另存为identity_annotations.xlsx后将脚本ANNOTATION_FILENAME改为对应文件名。\n"
        "原始坐标等以algorithm/annotation_reference.json为准，旧CSV中的坐标格式变化不影响统计。\n"
        "填写完成后再进行人工复核，然后切换脚本为evaluate。\n",
        encoding="utf-8")
    return len(rows)


def export():
    project = activate_project()
    source = load_source()
    folder, images = first_task(source)
    run_dir = Path(OUTPUT_ROOT_DIR) / datetime.now().strftime("pilot_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    print("选中第一个任务：", folder.name, "；tau_c=", TAU_C)
    write_json(run_dir / "run_config.json", {
        "task_id": folder.name, "selection": "first_direct_image_folder_sorted_by_name",
        "input_root": TASKS_ROOT_DIR, "task_folder": str(folder), "metadata_csv": METADATA_CSV_PATH,
        "classes": CLASSES, "confidence": CONFIDENCE, "overlap_threshold": TAU_C,
        "project_root": str(project), "source_script_sha256": hashlib.sha256(Path(SOURCE_SCRIPT).read_bytes()).hexdigest(),
        "csv_row_overrides": [{"task_name": k[0], "image_name": k[1], "csv_row": v}
                              for k, v in CSV_ROW_OVERRIDES.items()]})
    matched = prepare_task(source, folder, images, run_dir)
    from utils.spherical_count_geodesic_new import solve_pt_for_image_new, dedup_spherical_mutual_best_by_image
    algorithm_dir = run_dir / "algorithm"
    algorithm_dir.mkdir()
    # 原process_task负责检测、PTZ映射、原去重和原结果保存；不执行全目录main。
    row, class_rows = source.process_task(folder.name, matched, algorithm_dir,
                                         solve_pt_for_image_new, dedup_spherical_mutual_best_by_image)
    source.write_csv(run_dir / "task_counting_summary.csv", [row], source.SUMMARY_FIELDS)
    source.write_csv(run_dir / "category_counting_summary.csv", class_rows, source.CLASS_FIELDS)
    raw = read_json(algorithm_dir / "detections_before.json")
    detail = read_json(algorithm_dir / "summary.json")
    count = render_materials(raw, detail, run_dir, folder.name)
    print(f"抓拍图数={len(matched)}；去重前={row['before_count']}；去重后={row['after_count']}")
    print(f"已导出{count}行人工身份标注；尚未标注，不能计算关联P/R/F1。")
    print("填写：", run_dir / "annotation" / "identity_annotations.csv")
    print("本次输出目录：", run_dir)


def ratio(a, b):
    return a / b if b else None


def calculate_metrics(rows, predictions):
    """给定固定预测分组，评价身份明确的真实检测；不重新运行去重。"""
    valid = [r for r in rows if r["status"] == "valid"]
    tp = fp = fn = tn = 0
    for i, a in enumerate(valid):
        for b in valid[i+1:]:
            if a["task_id"] != b["task_id"] or a["view_id"] == b["view_id"]:
                continue
            true_same = a["gt_id"] == b["gt_id"]
            pred_same = predictions[a["detection_id"]] == predictions[b["detection_id"]]
            if true_same and pred_same:
                tp += 1
            elif pred_same:
                fp += 1
            elif true_same:
                fn += 1
            else:
                tn += 1
    pg, gg = defaultdict(list), defaultdict(list)
    for r in valid:
        pg[(r["task_id"], predictions[r["detection_id"]])].append(r)
        gg[(r["task_id"], r["gt_id"])].append(r)
    cross_groups = [g for g in pg.values() if len({r["view_id"] for r in g}) >= 2]
    repeat_gt = [g for g in gg.values() if len({r["view_id"] for r in g}) >= 2]
    false_merge = sum(len({r["gt_id"] for r in g}) > 1 for g in cross_groups)
    false_split = sum(len({predictions[r["detection_id"]] for r in g}) > 1 for g in repeat_gt)
    return {
        "scope": "Cross-view unordered detection pairs; identities confirmed on genuine detections; original predictions unchanged",
        "raw_detection_count": len(rows), "valid_detections": len(valid),
        "false_positive_detections": sum(r["status"] == "false_positive" for r in rows),
        "uncertain_detections": sum(r["status"] == "uncertain" for r in rows),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "association_precision": ratio(tp, tp+fp), "association_recall": ratio(tp, tp+fn),
        "association_f1": ratio(2*tp, 2*tp+fp+fn),
        "predicted_cross_view_groups": len(cross_groups), "false_merge_groups": false_merge,
        "false_merge_rate": ratio(false_merge, len(cross_groups)),
        "repeated_true_individuals": len(repeat_gt), "false_split_individuals": false_split,
        "false_split_rate": ratio(false_split, len(repeat_gt)),
    }


def load_evaluation_data(run_dir=None, annotation_filename=None):
    if run_dir is None:
        if not EVALUATION_RUN_DIR.strip():
            raise ValueError("请将 EVALUATION_RUN_DIR 设为已导出的 pilot_... 目录。")
        run_dir = EVALUATION_RUN_DIR
    run_dir = Path(run_dir)
    reference = read_json(run_dir / "algorithm" / "annotation_reference.json")
    predicted_rows = read_json(run_dir / "algorithm" / "predicted_ids.json")
    predictions = {r["detection_id"]: r["pred_id"] for r in predicted_rows}
    annotation_path = run_dir / "annotation" / (annotation_filename or ANNOTATION_FILENAME)
    annotated = read_annotation_table(annotation_path)
    original = {r["detection_id"]: r for r in reference}
    if len(original) != len(reference):
        raise ValueError("原始参考记录存在重复检测编号。")
    if len(annotated) != len(original) or len({r["detection_id"] for r in annotated}) != len(annotated):
        raise ValueError("标注表存在增删行或重复检测编号。")
    if len(predictions) != len(predicted_rows) or set(original) != {r["detection_id"] for r in annotated} or set(predictions) != set(original):
        raise ValueError("标注与原始检测编号不一致。")
    rows = []
    ignored_coordinate_changes = 0
    for user_row in annotated:
        old = original[user_row["detection_id"]]
        # 检测ID是主键。图像/任务ID若仍在人工表中，则进行交叉检查以防错贴或单列错序。
        for k in ("task_id", "view_id", "image_name"):
            if k in user_row and user_row[k] != str(old[k]).strip():
                raise ValueError(f"{user_row['detection_id']}的{k}与原始记录不符，请检查是否错贴了编号或图片。")
        for k in ("x1", "y1", "x2", "y2"):
            if k in user_row and user_row[k] != str(old[k]):
                ignored_coordinate_changes += 1
        r = dict(old)
        r.update(status=user_row["status"].strip().lower(), gt_id=user_row["gt_id"].strip(),
                 note=user_row.get("note", "").strip())
        if r["status"] not in {"valid", "false_positive", "uncertain"}:
            raise ValueError(f"{r['detection_id']}未填写合法status。")
        if r["status"] == "valid" and not r["gt_id"]:
            raise ValueError(f"{r['detection_id']}是valid但缺少gt_id。")
        if r["status"] != "valid" and r["gt_id"]:
            raise ValueError(f"{r['detection_id']}非valid，gt_id应留空。")
        rows.append(r)
    return run_dir, rows, predictions, annotation_path, ignored_coordinate_changes, reference


def evaluate():
    run_dir, rows, predictions, annotation_path, ignored_coordinate_changes, _ = load_evaluation_data()
    result = calculate_metrics(rows, predictions)
    result["overlap_threshold"] = read_json(run_dir / "run_config.json")["overlap_threshold"]
    result["annotation_file"] = annotation_path.name
    result["annotation_sha256"] = hashlib.sha256(annotation_path.read_bytes()).hexdigest()
    result["annotation_coordinate_cells_ignored"] = ignored_coordinate_changes
    write_json(run_dir / "evaluated_annotations.json", rows)
    write_json(run_dir / "association_metrics.json", result)
    write_csv(run_dir / "association_metrics.csv", [result], list(result))
    for key in ["association_precision", "association_recall", "association_f1", "false_merge_rate", "false_split_rate"]:
        v = result[key]
        print(key, "N/A" if v is None else f"{100*v:.3f}%")
    print("TP/FP/FN：", result["TP"], result["FP"], result["FN"])
    print("valid/误检/不确定：", result["valid_detections"], result["false_positive_detections"], result["uncertain_detections"])
    if ignored_coordinate_changes:
        print(f"已忽略旧表中{ignored_coordinate_changes}处坐标文本变化；评价使用原始JSON中的固定信息。")
    print("结果：", run_dir / "association_metrics.json")


def partition_signature(predictions):
    """比较组内成员，而不是比较可任意重编号的预测ID名称。"""
    groups = defaultdict(list)
    for detection_id, pred_id in predictions.items():
        groups[pred_id].append(detection_id)
    return tuple(sorted(tuple(sorted(v)) for v in groups.values()))


def check_cached_detections(raw, reference):
    """严格确认固定D编号仍对应导出时的原始检测顺序和框。"""
    if len(raw) != len(reference):
        raise ValueError("detections_before.json与annotation_reference.json的实例数不一致。")
    original = {r["detection_id"]: r for r in reference}
    for i, d in enumerate(raw, 1):
        det_id = f"D{i:05d}"
        if det_id not in original:
            raise ValueError(f"原始检测顺序无法对应{det_id}。")
        r = original[det_id]
        image_name = str(d[6]).replace("\\", "/").split("/")[-1]
        if (image_name != r["image_name"] or int(d[4]) != int(r["class_id"])
                or tuple(float(v) for v in d[:4]) != tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))):
            raise ValueError(f"{det_id}与原始JSON中的图片、类别或坐标不一致；不能复用身份标注。")


def predict_from_cached(raw, dedup_function, tau):
    # 每个阈值都使用独立深拷贝；保留原始顺序及误检，不按人工身份筛选算法输入。
    inputs = copy.deepcopy(raw)
    if inputs:
        update_runtime_stage(f"准备调用原去重函数：tau_c={tau:g}，检测数={len(inputs)}")
        start = time.perf_counter_ns()
        labels, groups, stats = dedup_function(inputs, tau=tau, verbose=False)
        elapsed_ms = (time.perf_counter_ns()-start)/1_000_000
        update_runtime_stage(f"原去重函数已返回：tau_c={tau:g}，检测数={len(inputs)}")
    else:
        labels, groups, stats, elapsed_ms = [], {}, {"C": 0, "per_class_count": {}}, 0.0
    after = int(stats["C"])
    if not 0 <= after <= len(raw):
        raise ValueError(f"tau={tau}去重后的数量异常：{after}。")
    membership, group_names = prediction_membership(raw, groups, after)
    predictions = {f"D{i:05d}": membership[detection_key(d)] for i, d in enumerate(raw, 1)}
    return predictions, after, elapsed_ms, group_names


def pair_errors(rows, predictions):
    valid = [r for r in rows if r["status"] == "valid"]
    fields = ["error_type", "detection_a", "view_a", "image_a", "gt_a", "pred_a",
              "detection_b", "view_b", "image_b", "gt_b", "pred_b"]
    errors = []
    for i, a in enumerate(valid):
        for b in valid[i+1:]:
            if a["task_id"] != b["task_id"] or a["view_id"] == b["view_id"]:
                continue
            pa, pb = predictions[a["detection_id"]], predictions[b["detection_id"]]
            true_same, pred_same = a["gt_id"] == b["gt_id"], pa == pb
            if true_same == pred_same:
                continue
            errors.append(dict(zip(fields, [
                "false_split_pair" if true_same else "false_merge_pair",
                a["detection_id"], a["view_id"], a["image_name"], a["gt_id"], pa,
                b["detection_id"], b["view_id"], b["image_name"], b["gt_id"], pb])))
    return errors, fields


def plot_sensitivity(results, destination):
    update_runtime_stage("准备导入matplotlib绘图", echo=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib不可用：跳过曲线绘制，CSV/JSON统计已完成。")
        return
    taus = [r["tau_c"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, metrics in zip(axes, [
        [("association_precision", "Precision"), ("association_recall", "Recall"), ("association_f1", "F1")],
        [("false_merge_rate", "False-merge rate"), ("false_split_rate", "False-split rate")],
    ]):
        for key, label in metrics:
            values = [100*r[key] if r[key] is not None else float("nan") for r in results]
            axis.plot(taus, values, marker="o", label=label)
        axis.set_xlabel(r"Deduplication threshold $\tau_c$")
        axis.set_ylabel("Rate (%)")
        axis.set_ylim(-3, 103)
        axis.set_xticks(taus)
        axis.grid(alpha=.25)
        axis.legend()
    axes[0].set_title("Association performance")
    axes[1].set_title("Merge and split errors")
    fig.savefig(destination, dpi=220)
    plt.close(fig)
    update_runtime_stage("绘图完成", echo=True)


def sensitivity():
    # 此函数不调用export/evaluate，不覆盖既有0.7评价和标注。
    run_dir, rows, old_predictions, annotation_path, ignored, reference = load_evaluation_data()
    config = read_json(run_dir / "run_config.json")
    raw_path = run_dir / "algorithm" / "detections_before.json"
    raw = read_json(raw_path)
    check_cached_detections(raw, reference)
    thresholds = [float(v) for v in SENSITIVITY_THRESHOLDS]
    if not thresholds or any(not math.isfinite(v) or not 0 < v <= 1 for v in thresholds):
        raise ValueError("SENSITIVITY_THRESHOLDS须为(0,1]内的非空阈值列表。")
    if len(thresholds) != len(set(thresholds)):
        raise ValueError("阈值列表存在重复值。")
    if MANUAL_REFERENCE_COUNT is not None:
        if isinstance(MANUAL_REFERENCE_COUNT, bool) or int(MANUAL_REFERENCE_COUNT) != MANUAL_REFERENCE_COUNT or MANUAL_REFERENCE_COUNT < 0:
            raise ValueError("MANUAL_REFERENCE_COUNT须为非负整数或None。")
    project = activate_project()
    # 只调用去重函数；不调用solve_pt_for_image_new或任何检测/相机控制函数。
    update_runtime_stage("准备导入utils.spherical_count_geodesic_new", echo=True)
    import utils.spherical_count_geodesic_new as implementation
    update_runtime_stage("原去重模块导入完成", echo=True)
    dedup_function = implementation.dedup_spherical_mutual_best_by_image
    source_path = getattr(implementation, "__file__", None)
    baseline_tau = float(config["overlap_threshold"])
    output = run_dir / datetime.now().strftime("sensitivity_%Y%m%d_%H%M%S_%f")
    output.mkdir(exist_ok=False)
    metadata = {
        "task_id": config["task_id"], "input_run_dir": str(run_dir),
        "thresholds": thresholds, "baseline_tau": baseline_tau,
        "classes": config.get("classes"), "confidence": config.get("confidence"),
        "annotation_file": annotation_path.name,
        "annotation_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
        "raw_detections_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "project_root": str(project), "dedup_module": str(source_path) if source_path else None,
        "dedup_module_sha256": hashlib.sha256(Path(source_path).read_bytes()).hexdigest() if source_path and Path(source_path).is_file() else None,
        "manual_reference_count": MANUAL_REFERENCE_COUNT,
        "evaluation_scope": "Same confirmed genuine detections; all original detections used by deduplication",
        "annotation_coordinate_cells_ignored": ignored,
    }
    write_json(output / "sensitivity_config.json", metadata)
    write_json(output / "evaluated_annotations.json", rows)
    print("复用任务：", config["task_id"], "；原始检测数：", len(raw))
    print(f"先核对原阈值tau_c={baseline_tau:g}的预测分组……")
    baseline = predict_from_cached(raw, dedup_function, baseline_tau)
    matched = partition_signature(baseline[0]) == partition_signature(old_predictions)
    write_json(output / "baseline_reproduction.json", {
        "tau_c": baseline_tau, "partition_reproduced": matched,
        "original_group_count": len(set(old_predictions.values())), "recomputed_group_count": baseline[1],
        "recomputed_metrics": calculate_metrics(rows, baseline[0]),
    })
    if not matched:
        raise RuntimeError("相同阈值无法复现原分组，已停止阈值比较。请检查原去重函数版本及缓存；见baseline_reproduction.json。")
    print("原分组复现通过。")
    cache = {baseline_tau: baseline}
    results, summary = [], []
    metric_keys = ["association_precision", "association_recall", "association_f1", "false_merge_rate", "false_split_rate"]
    for tau in thresholds:
        if tau not in cache:
            cache[tau] = predict_from_cached(raw, dedup_function, tau)
        predictions, after, elapsed, group_names = cache[tau]
        metrics = calculate_metrics(rows, predictions)
        result = {"task_id": config["task_id"], "tau_c": tau, "before_count": len(raw),
                  "after_count": after, "dedup_time_ms": elapsed, **metrics}
        if MANUAL_REFERENCE_COUNT is not None:
            result.update(manual_reference_count=int(MANUAL_REFERENCE_COUNT),
                          count_signed_error=after-int(MANUAL_REFERENCE_COUNT),
                          count_absolute_error=abs(after-int(MANUAL_REFERENCE_COUNT)))
        results.append(result)
        label = format(tau, ".12g").replace(".", "p")
        tau_dir = output / f"tau_{label}"
        tau_dir.mkdir()
        write_json(tau_dir / "association_metrics.json", result)
        write_json(tau_dir / "predicted_ids.json", [{"detection_id": k, "pred_id": v} for k, v in predictions.items()])
        write_json(tau_dir / "prediction_groups.json", group_names)
        errors, fields = pair_errors(rows, predictions)
        if len(errors) != metrics["FP"]+metrics["FN"]:
            raise RuntimeError("错误明细与关联统计不一致。")
        write_csv(tau_dir / "association_errors.csv", errors, fields)
        record = {"task_id": config["task_id"], "tau_c": tau, "before_count": len(raw), "after_count": after}
        record.update({key+"_pct": 100*metrics[key] if metrics[key] is not None else "" for key in metric_keys})
        record.update({k: metrics[k] for k in ["TP", "FP", "FN", "valid_detections", "false_positive_detections", "uncertain_detections",
                                             "false_merge_groups", "predicted_cross_view_groups", "false_split_individuals", "repeated_true_individuals"]})
        record["dedup_time_ms"] = elapsed
        for k in ("manual_reference_count", "count_signed_error", "count_absolute_error"):
            if k in result:
                record[k] = result[k]
        summary.append(record)
        write_csv(output / "sensitivity_summary.csv", summary, list(record))
        write_json(output / "sensitivity_results.json", results)
        display = ["N/A" if metrics[k] is None else f"{100*metrics[k]:.3f}%" for k in metric_keys]
        print(f"tau_c={tau:.2f}  数量={len(raw)}->{after}  P/R/F1={display[0]}/{display[1]}/{display[2]}  FMR/FSR={display[3]}/{display[4]}  TP/FP/FN={metrics['TP']}/{metrics['FP']}/{metrics['FN']}")
    if SAVE_SENSITIVITY_PLOT:
        plot_sensitivity(results, output / "sensitivity_curves.png")
    print("完成。原标注及原0.7结果未覆盖。输出：", output)
    print("请提供sensitivity_summary.csv和baseline_reproduction.json进行结果分析。")


def resolve_duplicate_parameter_records(source, index):
    """重复文件名按采集秒对应ts选取，未能唯一消歧时标记错误。"""
    resolved = {}
    epoch = datetime(1970, 1, 1)
    offset = float(LOG_TIMEZONE_OFFSET_HOURS) * 3600
    for (task, name), records in index.items():
        if len(records) <= 1:
            resolved[(task, name)] = records
            continue
        manual_rows = {int(value) for (t, n), value in CSV_ROW_OVERRIDES.items()
                       if source.normalize_match_name(t) == task and source.normalize_match_name(n) == name}
        valid = [record for record in records if not record.get("error")]
        selected, method = [], ""
        if len(manual_rows) == 1:
            selected = [r for r in valid if r["csv_row"] in manual_rows]
            method = "manual_csv_row"
        elif not manual_rows:
            try:
                capture_second = int((source.capture_name_time(name)-epoch).total_seconds()-offset)
                for record in valid:
                    try:
                        stamp = float(record.get("ts", ""))
                        if math.isfinite(stamp) and math.floor(stamp) == capture_second:
                            selected.append(record)
                    except (ValueError, TypeError):
                        pass
                method = "filename_capture_second_equals_ts"
            except ValueError:
                pass
            if not selected and valid and len(valid) == len(records):
                signatures = {(tuple(r["ptz"]), tuple(r["viewing_angle_dict"][k] for k in ("x", "y"))) for r in valid}
                if len(signatures) == 1:
                    selected, method = valid, "identical_parameter_duplicates"
        signatures = {(tuple(r["ptz"]), tuple(r["viewing_angle_dict"][k] for k in ("x", "y"))) for r in selected}
        if selected and len(signatures) == 1:
            chosen = copy.deepcopy(selected[0])
            chosen.update(duplicate_resolution=method,
                          original_candidate_csv_rows=[r["csv_row"] for r in records],
                          original_candidates=copy.deepcopy(records))
            resolved[(task, name)] = [chosen]
        else:
            message = "同名图片存在冲突参数，无法按采集时间唯一选择；请核对ts或填写CSV_ROW_OVERRIDES。"
            resolved[(task, name)] = [{**r, "error": message} for r in records]
    return resolved


def collect_reuse_runs(source, selected_ids):
    """从一个已完成批次读取任务目录，也兼容显式逐任务复用列表。"""
    candidates = []
    if str(REUSE_BATCH_DIR).strip():
        batch = Path(REUSE_BATCH_DIR)
        path = batch / "batch_manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"复用批次无效：{batch}。请填写含batch_manifest.json的旧批次目录。")
        manifest = read_json(path)
        for item in manifest["tasks"]:
            if item["state"] not in {"exported", "reused"}:
                raise ValueError(f"旧批次任务{item['task_id']}尚未成功导出，不能复用。")
            candidates.append(batch / item["task_id"])
    if not isinstance(REUSE_RUN_DIRS, (list, tuple)):
        raise ValueError("REUSE_RUN_DIRS须为目录列表。")
    candidates.extend(Path(value) for value in REUSE_RUN_DIRS if str(value).strip())
    reuse = {}
    for path in candidates:
        required = ["run_config.json", "algorithm/detections_before.json", "algorithm/summary.json",
                    "algorithm/annotation_reference.json", "algorithm/predicted_ids.json"]
        missing = [name for name in required if not (path / name).is_file()]
        if missing or not (path / "annotation").is_dir():
            raise ValueError(f"{path}不是完整的已导出单任务目录，缺少：{missing}")
        cfg = read_json(path / "run_config.json")
        task_id = cfg["task_id"]
        if task_id not in selected_ids:
            raise ValueError(f"复用任务{task_id}不在当前save目录选定任务中；请核查类别和路径。")
        if task_id in reuse and path.resolve() != reuse[task_id][0].resolve():
            raise ValueError(f"任务{task_id}指定了两个不同复用来源，请保留一个。")
        if (float(cfg["overlap_threshold"]) != float(TAU_C) or cfg.get("classes") != CLASSES
                or float(cfg.get("confidence", -1)) != float(CONFIDENCE)):
            raise ValueError(f"{task_id}的阈值、类别或置信度与当前配置不同；请保持原实验参数。")
        filename = BATCH_ANNOTATION_FILENAMES.get(task_id, ANNOTATION_FILENAME)
        load_evaluation_data(path, filename)
        reuse[task_id] = (path, cfg, filename)
    return reuse


def batch_export():
    """导出当前类别的全部任务；已标注任务复用原检测和身份，其他任务新导出。"""
    project, source = activate_project(), load_source()
    root = Path(TASKS_ROOT_DIR)
    if not root.is_dir():
        raise FileNotFoundError(str(root))
    tasks = [(p, source.collect_images(p)) for p in sorted(root.iterdir(), key=lambda p: p.name) if p.is_dir()]
    tasks = [(p, images) for p, images in tasks if images]
    if not tasks:
        raise ValueError("当前save目录下没有直接含图片的任务子目录。")
    if BATCH_TASK_COUNT is not None:
        if isinstance(BATCH_TASK_COUNT, bool) or not isinstance(BATCH_TASK_COUNT, int) or BATCH_TASK_COUNT <= 0:
            raise ValueError("BATCH_TASK_COUNT设为None导出全部，或设为正整数限制任务数。")
        if len(tasks) < BATCH_TASK_COUNT:
            raise ValueError(f"仅找到{len(tasks)}个任务，少于配置的{BATCH_TASK_COUNT}个。")
        tasks = tasks[:BATCH_TASK_COUNT]
    reuse = collect_reuse_runs(source, {p.name for p, _ in tasks})
    print(f"共{len(tasks)}个任务：复用已标注{len(reuse)}组，新导出{len(tasks)-len(reuse)}组。", flush=True)
    # 几何函数不加载相机或检测器。新任务真正需要检测时再导入原检测模块。
    geometry_path = project / "utils" / "spherical_count_geodesic_new.py"
    geometry = load_precision_geometry(geometry_path)
    mapper, dedup = geometry["absoute_coordinate_test_invert"], geometry["dedup_spherical_mutual_best_by_image"]
    solve = None
    parent = Path(OUTPUT_ROOT_DIR).parent / "association_batch"
    batch = parent / datetime.now().strftime("batch_all_%Y%m%d_%H%M%S_%f")
    batch.mkdir(parents=True, exist_ok=False)
    manifest = {"input_root": str(root), "project_root": str(project), "task_count": len(tasks),
                "selection": "all_image_task_folders_sorted_by_name" if BATCH_TASK_COUNT is None else "first_image_task_folders_sorted_by_name",
                "overlap_threshold": TAU_C, "classes": CLASSES, "confidence": CONFIDENCE,
                "reuse_batch_dir": str(REUSE_BATCH_DIR), "geometry_coordinate_decimals": None,
                "duplicate_parameter_policy": "manual_csv_row_or_capture_second_equals_ts_else_error",
                "log_timezone_offset_hours": LOG_TIMEZONE_OFFSET_HOURS,
                "tasks": [{"task_id": p.name, "state": "pending"} for p, _ in tasks]}
    write_json(batch / "batch_manifest.json", manifest)
    overview = []
    for (folder, images), item in zip(tasks, manifest["tasks"]):
        task_id, target = folder.name, batch / folder.name
        target.mkdir()
        print(f"[{len(overview)+1}/{len(tasks)}] {task_id}", flush=True)
        try:
            matched = prepare_task(source, folder, images, target)
            local_overrides = {k: v for k,v in VIEW_PARAMETER_OVERRIDES.items() if k[0] == task_id}
            # 参数来自已核实记录，仅更新拍摄状态；后续检测/标注不参与参数选择。
            _, verified_updates = apply_verified_view_parameters([], {"images": matched}, None, task_id, local_overrides)
            if verified_updates:
                refresh_parameter_audit(target, target, verified_updates)
            if task_id in reuse:
                previous, cfg, annotation_filename = reuse[task_id]
                detail = read_json(previous / "algorithm" / "summary.json")
                def basename(value):
                    return Path(str(value).replace("\\", "/")).name
                cached_names = [basename(view["image_path"]) for view in detail["images"]]
                current_names = [basename(view["image_path"]) for view in matched]
                if cached_names != current_names:
                    raise ValueError("缓存与当前任务的图片或输入顺序不一致；停止以保护既有检测编号及标注。")
                raw = read_json(previous / "algorithm" / "detections_before.json")
                reference = read_json(previous / "algorithm" / "annotation_reference.json")
                check_cached_detections(raw, reference)
                fixed, _ = recompute_precision_geometry(raw, detail, mapper)
                updates_by_image = {}
                for old_view, new_view in zip(detail["images"], matched):
                    if old_view["ptz"] != new_view["ptz"] or old_view["viewing_angle_dict"] != new_view["viewing_angle_dict"]:
                        updates_by_image[(task_id, basename(old_view["image_path"]))] = {
                            "ptz": new_view["ptz"], "viewing_angle_dict": new_view["viewing_angle_dict"],
                            "source_ts": new_view.get("source_ts"), "csv_row": new_view.get("csv_row"),
                            "source": "当前CSV按采集时间匹配，或使用VIEW_PARAMETER_OVERRIDES中已核实的记录。"}
                fixed, parameter_updates = apply_verified_view_parameters(fixed, detail, mapper, task_id, updates_by_image)
                check_cached_detections(fixed, reference)
                predictions, count, elapsed, names = predict_from_cached(fixed, dedup, TAU_C)
                labels, groups, stats = dedup(copy.deepcopy(fixed), tau=TAU_C, verbose=False)
                detail.update(images=matched, groups=groups, stats=stats, labels=labels.tolist() if hasattr(labels, "tolist") else labels)
                detail["summary"].update(after_count=count, removed_records=len(fixed)-count,
                                         after_per_class=json.dumps(stats["per_class_count"], ensure_ascii=False), dedup_time_ms=elapsed)
                shutil.copytree(previous / "algorithm", target / "algorithm")
                shutil.copytree(previous / "annotation", target / "annotation")
                old_annotation = previous / "annotation" / annotation_filename
                new_annotation = target / "annotation" / annotation_filename
                if old_annotation.read_bytes() != new_annotation.read_bytes():
                    raise AssertionError("复用的人工身份表发生变化。")
                write_json(target / "algorithm" / "detections_before.json", fixed)
                write_json(target / "algorithm" / "summary.json", detail)
                write_json(target / "algorithm" / "predicted_ids.json", [{"detection_id": k, "pred_id": v} for k,v in predictions.items()])
                write_json(target / "algorithm" / "prediction_groups.json", names)
                write_json(target / "run_config.json", dict(cfg, reused_from=str(previous),
                            geometry_coordinate_decimals=None, verified_view_parameter_updates=parameter_updates))
                write_json(target / "view_parameter_updates.json", parameter_updates)
                item.update(state="reused", reused_from=str(previous), before_count=len(fixed), after_count=count,
                            annotation_file=annotation_filename, annotation_sha256=hashlib.sha256(new_annotation.read_bytes()).hexdigest())
                annotation_state = "reused_completed"
                print("  已复用原检测编号和已填写身份表；不重新检测、不重新标注。", flush=True)
            else:
                if solve is None:
                    from utils.spherical_count_geodesic_new import solve_pt_for_image_new
                    solve = solve_pt_for_image_new
                algorithm = target / "algorithm"
                algorithm.mkdir()
                row, _ = source.process_task(task_id, matched, algorithm, solve, dedup)
                write_json(target / "run_config.json", {"task_id": task_id, "input_root": str(root),
                           "task_folder": str(folder), "classes": CLASSES, "confidence": CONFIDENCE,
                           "overlap_threshold": TAU_C, "metadata_csv": METADATA_CSV_PATH,
                           "project_root": str(project), "geometry_coordinate_decimals": None})
                raw = read_json(algorithm / "detections_before.json")
                detail = read_json(algorithm / "summary.json")
                render_materials(raw, detail, target, task_id)
                item.update(state="exported", before_count=row["before_count"], after_count=row["after_count"])
                annotation_state = "needs_annotation"
                print(f"  新导出{row['before_count']}条检测，需要填写身份表。", flush=True)
            overview.append({"task_id": task_id, "annotation_state": annotation_state,
                             "before_count": item["before_count"], "after_count": item["after_count"],
                             "reused_from": str(reuse[task_id][0]) if task_id in reuse else "",
                             "annotation_dir": str(target / "annotation")})
        except Exception as exc:
            item.update(state="failed", error=str(exc))
            write_json(batch / "batch_manifest.json", manifest)
            raise RuntimeError(f"任务{task_id}未完成，已停止；原批次未覆盖，当前进度保留在{batch}。") from exc
        write_json(batch / "batch_manifest.json", manifest)
        write_csv(batch / "annotation_reuse_summary.csv", overview, list(overview[0]))
    print(f"全部导出完成：复用已标注{len(reuse)}组，新导出{len(tasks)-len(reuse)}组。")
    print("只需填写annotation_reuse_summary.csv中needs_annotation任务的身份表。")
    print("新批次目录：", batch)
    print('全部任务标注完成后，设置BATCH_RUN_DIR为上述目录，MODE="batch_sensitivity"进行整体扫描。')
    return batch



def aggregate_association_metrics(task_results):
    counts = ["raw_detection_count", "valid_detections", "false_positive_detections", "uncertain_detections",
              "TP", "FP", "FN", "TN", "predicted_cross_view_groups", "false_merge_groups",
              "repeated_true_individuals", "false_split_individuals"]
    totals = {k: sum(r[k] for r in task_results) for k in counts}
    tp, fp, fn = totals["TP"], totals["FP"], totals["FN"]
    totals.update(task_count=len(task_results), aggregation="micro: sum within-task counts, never compare identities across tasks",
                  association_precision=ratio(tp, tp+fp), association_recall=ratio(tp, tp+fn),
                  association_f1=ratio(2*tp, 2*tp+fp+fn),
                  false_merge_rate=ratio(totals["false_merge_groups"], totals["predicted_cross_view_groups"]),
                  false_split_rate=ratio(totals["false_split_individuals"], totals["repeated_true_individuals"]))
    return totals


METRIC_KEYS = ["association_precision", "association_recall", "association_f1", "false_merge_rate", "false_split_rate"]


def load_batch_context(include_raw=False):
    """固定评价与阈值扫描共用同一标注、身份、任务清单校验。"""
    if not BATCH_RUN_DIR.strip():
        raise ValueError("请填写BATCH_RUN_DIR：包含batch_manifest.json的批次根目录。")
    batch = Path(BATCH_RUN_DIR)
    if not (batch / "batch_manifest.json").is_file():
        raise FileNotFoundError(f"{batch}不是有效批次根目录。请填写导出时打印的batch_时间戳目录，"
                                "其中应有batch_manifest.json；不能只填写外层association_batch目录。")
    manifest = read_json(batch / "batch_manifest.json")
    tasks = manifest["tasks"]
    if not tasks or len(tasks) != manifest["task_count"] or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("批次任务清单为空、不完整或存在重复编号。")
    contexts, errors = [], []
    for task in tasks:
        task_id = task["task_id"]
        try:
            if task["state"] not in {"exported", "reused"}:
                raise ValueError("该任务尚未成功导出。")
            target = batch / task_id
            filename = BATCH_ANNOTATION_FILENAMES.get(task_id, ANNOTATION_FILENAME)
            _, rows, predictions, annotation_path, ignored, reference = load_evaluation_data(target, filename)
            cfg = read_json(target / "run_config.json")
            if cfg["task_id"] != task_id or float(cfg["overlap_threshold"]) != float(manifest["overlap_threshold"]):
                raise ValueError("任务ID或原阈值与批次清单不一致。")
            for key in ("classes", "confidence"):
                if key in manifest and key in cfg and manifest[key] != cfg[key]:
                    raise ValueError(f"{key}与批次清单不一致。")
            context = {"task_id": task_id, "rows": rows, "old_predictions": predictions,
                       "baseline_tau": float(cfg["overlap_threshold"]), "cache": {},
                       "annotation_file": annotation_path.name,
                       "annotation_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
                       "annotation_coordinate_cells_ignored": ignored}
            if include_raw:
                raw_path = target / "algorithm" / "detections_before.json"
                raw = read_json(raw_path)
                check_cached_detections(raw, reference)
                context.update(raw=raw, raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest())
            contexts.append(context)
        except Exception as exc:
            errors.append(f"{task_id}: {exc}")
    if errors:
        raise ValueError("全部预定场景通过校验后才统计整体结果，不跳过未完成场景：\n"+"\n".join(errors))
    validate_batch_references([t["task_id"] for t in tasks])
    return batch, manifest, contexts


def validate_batch_references(task_ids):
    if not BATCH_MANUAL_REFERENCE_COUNTS:
        return
    for task_id in task_ids:
        value = BATCH_MANUAL_REFERENCE_COUNTS.get(task_id)
        if value is None or isinstance(value, bool) or int(value) != value or value < 0:
            raise ValueError("计数误差需为全部场景填写非负整数人工参考数；否则将BATCH_MANUAL_REFERENCE_COUNTS留空{}。")


def task_metrics(context, predictions, after_count, tau, elapsed_ms=None):
    result = calculate_metrics(context["rows"], predictions)
    result.update(task_id=context["task_id"], tau_c=tau, overlap_threshold=tau,
                  after_count=after_count, annotation_file=context["annotation_file"],
                  annotation_sha256=context["annotation_sha256"],
                  annotation_coordinate_cells_ignored=context["annotation_coordinate_cells_ignored"])
    if elapsed_ms is not None:
        result["dedup_time_ms"] = elapsed_ms
    if BATCH_MANUAL_REFERENCE_COUNTS:
        reference = int(BATCH_MANUAL_REFERENCE_COUNTS[context["task_id"]])
        signed = after_count-reference
        result.update(manual_reference_count=reference, count_signed_error=signed, count_absolute_error=abs(signed))
    return result


def overall_metrics(task_results, tau):
    result = aggregate_association_metrics(task_results)
    result.update(tau_c=tau, overlap_threshold=tau, total_after_count=sum(r["after_count"] for r in task_results))
    if BATCH_MANUAL_REFERENCE_COUNTS:
        n = len(task_results)
        result.update(mean_signed_error=sum(r["count_signed_error"] for r in task_results)/n,
                      MAE=sum(r["count_absolute_error"] for r in task_results)/n,
                      RMSE=math.sqrt(sum(r["count_signed_error"]**2 for r in task_results)/n),
                      NAE_pct=ratio(100*sum(r["count_absolute_error"] for r in task_results), sum(r["manual_reference_count"] for r in task_results)))
    return result


def metric_table_row(result):
    """JSON保持0至1，人工查看的CSV明确使用_pct百分数列。"""
    row = {k: v for k, v in result.items() if k not in METRIC_KEYS and k not in {"scope", "aggregation"}}
    for key in METRIC_KEYS:
        row[key+"_pct"] = 100*result[key] if result[key] is not None else ""
    return row


def write_metric_table(path, results):
    rows = [metric_table_row(result) for result in results]
    if not rows:
        raise ValueError("没有可输出的指标记录。")
    write_csv(path, rows, list(rows[0]))


def write_error_audit(destination, context, predictions):
    destination.mkdir(parents=True, exist_ok=True)
    errors, fields = pair_errors(context["rows"], predictions)
    expected = calculate_metrics(context["rows"], predictions)
    if len(errors) != expected["FP"]+expected["FN"]:
        raise RuntimeError("错误关联明细与TP/FP/FN统计不一致。")
    write_csv(destination / "association_errors.csv", errors, fields)


def identity_error_cases(rows, predictions):
    """按与FMR/FSR完全一致的定义返回错误组和被拆分真实个体。"""
    valid = [r for r in rows if r["status"] == "valid"]
    predicted_groups, true_groups = defaultdict(list), defaultdict(list)
    for r in valid:
        predicted_groups[(r["task_id"], predictions[r["detection_id"]])].append(r)
        true_groups[(r["task_id"], r["gt_id"])].append(r)
    merges = [{"pred_id": pred_id, "members": members} for (_, pred_id), members in predicted_groups.items()
              if len({r["view_id"] for r in members}) >= 2 and len({r["gt_id"] for r in members}) > 1]
    splits = [{"gt_id": gt_id, "members": members} for (_, gt_id), members in true_groups.items()
              if len({r["view_id"] for r in members}) >= 2 and len({predictions[r["detection_id"]] for r in members}) > 1]
    return merges, splits


def task_error_report(context, predictions, result):
    """返回可直接打印及保存的文本，不改变任何身份或统计定义。"""
    def rate(v):
        return "N/A" if v is None else f"{100*v:.3f}%"
    def members_text(members):
        return ", ".join(f"{r['detection_id']}@{r['view_id']}[{r['image_name']}]" for r in members)
    lines = [f"[tau_c={result['tau_c']:.2f}] 任务={context['task_id']}",
             f"  错误合并：FP={result['FP']}对；错误合并组={result['false_merge_groups']}/{result['predicted_cross_view_groups']}，FMR={rate(result['false_merge_rate'])}",
             f"  错误拆分：FN={result['FN']}对；被拆分真实个体={result['false_split_individuals']}/{result['repeated_true_individuals']}，FSR={rate(result['false_split_rate'])}",
             f"  TP={result['TP']}；有效检测={result['valid_detections']}；误检={result['false_positive_detections']}；身份不确定={result['uncertain_detections']}"]
    merges, splits = identity_error_cases(context["rows"], predictions)
    if len(merges) != result["false_merge_groups"] or len(splits) != result["false_split_individuals"]:
        raise RuntimeError("错误个体明细与FMR/FSR统计不一致。")
    if PRINT_IDENTITY_ERROR_DETAILS:
        if not merges:
            lines.append("  误合并组：无")
        for merge in merges:
            by_true = defaultdict(list)
            for r in merge["members"]:
                by_true[r["gt_id"]].append(r)
            detail = "；".join(f"真实ID={gt}: {members_text(members)}" for gt,members in by_true.items())
            lines.append(f"  误合并组 {merge['pred_id']}：{detail}")
        if not splits:
            lines.append("  被拆分真实个体：无")
        for split in splits:
            by_pred = defaultdict(list)
            for r in split["members"]:
                by_pred[predictions[r["detection_id"]]].append(r)
            detail = "；".join(f"预测组={pred}: {members_text(members)}" for pred,members in by_pred.items())
            lines.append(f"  被拆分真实ID {split['gt_id']}：{detail}")
    if PRINT_PAIR_ERROR_DETAILS:
        pairs, _ = pair_errors(context["rows"], predictions)
        for p in pairs:
            kind = "误合并FP" if p["error_type"] == "false_merge_pair" else "误拆分FN"
            lines.append(f"  {kind}：{p['detection_a']}[{p['image_a']},真实={p['gt_a']},预测={p['pred_a']}] <-> {p['detection_b']}[{p['image_b']},真实={p['gt_b']},预测={p['pred_b']}]")
    return "\n".join(lines)


def print_errors():
    """重放已有敏感性输出；不导入原去重模块、不重跑YOLO、不改动旧指标。"""
    if not REPORT_RUN_DIR.strip():
        raise ValueError("请填写REPORT_RUN_DIR，指向已有batch_sensitivity_时间戳目录。")
    report_dir = Path(REPORT_RUN_DIR)
    config = read_json(report_dir / "sensitivity_config.json")
    _, manifest, contexts = load_batch_context()
    saved = {t["task_id"]: t for t in config["tasks"]}
    if len(saved) != len(contexts) or set(saved) != {t["task_id"] for t in contexts}:
        raise ValueError("已有敏感性结果与BATCH_RUN_DIR不是同一组任务。")
    for context in contexts:
        if saved[context["task_id"]]["annotation_sha256"] != context["annotation_sha256"]:
            raise ValueError(f"{context['task_id']}人工标注在敏感性测试后发生变化，请重新运行batch_sensitivity后再打印。")
    report = ["关联错误明细：仅在每个任务内部统计身份明确的真实检测。",
              "FP/FN的单位为跨图检测对；错误合并组/被拆分真实个体的单位为个体组，二者不能混用。"]
    table = []
    for tau_value in config["thresholds"]:
        tau = float(tau_value)
        tau_dir = report_dir / ("tau_"+format(tau, ".12g").replace(".", "p"))
        threshold_results = []
        for context in contexts:
            task_dir = tau_dir / context["task_id"]
            ids = read_json(task_dir / "predicted_ids.json")
            predictions = {r["detection_id"]: r["pred_id"] for r in ids}
            if len(ids) != len(predictions) or set(predictions) != set(context["old_predictions"]):
                raise ValueError(f"tau={tau}，{context['task_id']}的检测编号不完整或重复。")
            result = task_metrics(context, predictions, len(set(predictions.values())), tau)
            old = read_json(task_dir / "association_metrics.json")
            for key in ("TP", "FP", "FN", "false_merge_groups", "predicted_cross_view_groups", "false_split_individuals", "repeated_true_individuals"):
                if result[key] != old[key]:
                    raise ValueError(f"tau={tau}，{context['task_id']}的{key}与已保存指标不一致，请核查标注和统计版本。")
            text = task_error_report(context, predictions, result)
            report.append(text)
            print(text, flush=True)
            threshold_results.append(result)
            table.append(metric_table_row(result))
        overall = overall_metrics(threshold_results, tau)
        summary = (f"[tau_c={tau:.2f} 合计] TP/FP/FN={overall['TP']}/{overall['FP']}/{overall['FN']}；"
                   f"错误合并组={overall['false_merge_groups']}/{overall['predicted_cross_view_groups']}；"
                   f"被拆分真实个体={overall['false_split_individuals']}/{overall['repeated_true_individuals']}")
        print(summary, flush=True)
        report.append(summary)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    text_path = report_dir / f"task_error_report_{stamp}.txt"
    table_path = report_dir / f"task_error_summary_{stamp}.csv"
    text_path.write_text("\n\n".join(report)+"\n", encoding="utf-8-sig")
    write_csv(table_path, table, list(table[0]))
    print("已从现有结果打印全部任务，未调用检测或去重。")
    print("错误明细文本：", text_path)
    print("逐任务统计表：", table_path)


def print_overall(result):
    display = ["N/A" if result[k] is None else f"{100*result[k]:.3f}%" for k in METRIC_KEYS]
    print(f"tau_c={result['tau_c']:.2f}  场景数={result['task_count']}  总数量={result['raw_detection_count']}->{result['total_after_count']}  P/R/F1={display[0]}/{display[1]}/{display[2]}  FMR/FSR={display[3]}/{display[4]}  TP/FP/FN={result['TP']}/{result['FP']}/{result['FN']}")
    if "MAE" in result:
        print("  计数MAE/RMSE/NAE(%)：", result["MAE"], result["RMSE"], result["NAE_pct"])


def batch_evaluate():
    """仅评价已保存的原阈值；不重新运行检测或去重。"""
    batch, manifest, contexts = load_batch_context()
    tau = float(manifest["overlap_threshold"])
    results = [task_metrics(t, t["old_predictions"], len(set(t["old_predictions"].values())), tau) for t in contexts]
    overall = overall_metrics(results, tau)
    output = batch / datetime.now().strftime("batch_evaluation_%Y%m%d_%H%M%S_%f")
    output.mkdir()
    write_json(output / "overall_metrics.json", overall)
    write_json(output / "per_task_metrics.json", results)
    write_metric_table(output / "overall_metrics.csv", [overall])
    write_metric_table(output / "per_task_metrics.csv", results)
    for task in contexts:
        destination = output / task["task_id"]
        write_error_audit(destination, task, task["old_predictions"])
        write_json(destination / "evaluated_annotations.json", task["rows"])
    print(f"固定阈值评价完成：已合并全部{len(contexts)}个场景，仅在各任务内部评价检测对。")
    print_overall(overall)
    print("汇总结果：", output)
    print('如需阈值扫描，请使用MODE="batch_sensitivity"。')


def validate_thresholds():
    values = [float(v) for v in SENSITIVITY_THRESHOLDS]
    if not values or len(values) != len(set(values)) or any(not math.isfinite(v) or not 0 < v <= 1 for v in values):
        raise ValueError("SENSITIVITY_THRESHOLDS须为(0,1]内不重复的非空列表。")
    # 防止输出目录格式化后发生碰撞。
    labels = [format(v, ".12g").replace(".", "p") for v in values]
    if len(labels) != len(set(labels)):
        raise ValueError("阈值精度过高导致输出目录重名，请减少阈值小数位。")
    return values


def batch_sensitivity(dedup_override=None, dedup_module_path=None):
    """所有任务共用固定阈值网格和身份标注；每轮从原始检测深拷贝开始。"""
    thresholds = validate_thresholds()
    batch, manifest, contexts = load_batch_context(include_raw=True)
    project = activate_project()
    if dedup_override is None:
        update_runtime_stage("准备导入utils.spherical_count_geodesic_new", echo=True)
        import utils.spherical_count_geodesic_new as implementation
        update_runtime_stage("原去重模块导入完成", echo=True)
        dedup = implementation.dedup_spherical_mutual_best_by_image
        module_path = getattr(implementation, "__file__", None)
    else:
        dedup = dedup_override
        module_path = str(dedup_module_path) if dedup_module_path else None
        update_runtime_stage("复用原源码中的几何及去重函数；不加载检测器、相机或绘图模块", echo=True)
    output = batch / datetime.now().strftime("batch_sensitivity_%Y%m%d_%H%M%S_%f")
    output.mkdir()
    write_json(output / "sensitivity_config.json", {
        "input_batch": str(batch), "task_count": len(contexts), "thresholds": thresholds,
        "baseline_tau": manifest["overlap_threshold"], "project_root": str(project),
        "dedup_module": module_path,
        "dedup_module_sha256": hashlib.sha256(Path(module_path).read_bytes()).hexdigest() if module_path and Path(module_path).is_file() else None,
        "manual_reference_counts": BATCH_MANUAL_REFERENCE_COUNTS,
        "tasks": [{k: t[k] for k in ("task_id", "annotation_file", "annotation_sha256", "raw_sha256")} for t in contexts],
    })
    checks, baseline_results = [], []
    for task in contexts:
        print("检查原阈值分组：", task["task_id"])
        tau = task["baseline_tau"]
        computed = predict_from_cached(task["raw"], dedup, tau)
        checks.append({"task_id": task["task_id"], "tau_c": tau,
                       "partition_reproduced": partition_signature(computed[0]) == partition_signature(task["old_predictions"]),
                       "original_group_count": len(set(task["old_predictions"].values())), "recomputed_group_count": computed[1]})
        task["cache"][tau] = computed
        baseline_results.append(task_metrics(task, computed[0], computed[1], tau, computed[2]))
        write_json(output / "baseline_reproduction.json", checks)
    if not all(r["partition_reproduced"] for r in checks):
        raise RuntimeError("原阈值分组无法全部复现，已停止扫描。请检查baseline_reproduction.json及原去重函数版本。")
    baseline_overall = overall_metrics(baseline_results, float(manifest["overlap_threshold"]))
    write_json(output / "baseline_overall_metrics.json", baseline_overall)
    print(f"全部{len(contexts)}个场景复现通过；原阈值总体指标如下：")
    print_overall(baseline_overall)
    print("开始阈值扫描：", thresholds)
    overall_results, all_task_results = [], []
    for tau in thresholds:
        task_results = []
        tau_dir = output / ("tau_"+format(tau, ".12g").replace(".", "p"))
        tau_dir.mkdir()
        for task in contexts:
            if tau not in task["cache"]:
                task["cache"][tau] = predict_from_cached(task["raw"], dedup, tau)
            predictions, after, elapsed, _ = task["cache"][tau]
            result = task_metrics(task, predictions, after, tau, elapsed)
            task_results.append(result)
            if PRINT_TASK_ERROR_SUMMARY:
                print(task_error_report(task, predictions, result), flush=True)
            destination = tau_dir / task["task_id"]
            write_error_audit(destination, task, predictions)
            write_json(destination / "predicted_ids.json", [{"detection_id": k, "pred_id": v} for k,v in predictions.items()])
            write_json(destination / "association_metrics.json", result)
        overall = overall_metrics(task_results, tau)
        overall_results.append(overall)
        all_task_results.extend(task_results)
        write_json(tau_dir / "overall_metrics.json", overall)
        write_json(output / "sensitivity_results.json", overall_results)
        write_json(output / "per_task_sensitivity.json", all_task_results)
        write_metric_table(output / "sensitivity_summary.csv", overall_results)
        write_metric_table(output / "per_task_sensitivity.csv", all_task_results)
        print_overall(overall)
    if SAVE_SENSITIVITY_PLOT:
        plot_sensitivity(overall_results, output / "sensitivity_curves.png")
    else:
        update_runtime_stage("敏感性统计完成；已按配置跳过绘图", echo=True)
    print(f"完成：{len(thresholds)}档阈值、{len(contexts)}个场景，共{len(all_task_results)}条逐场景记录。")
    print("原始检测、人工标注及原固定阈值结果未覆盖。结果目录：", output)
    print("请提供sensitivity_summary.csv和baseline_reproduction.json分析。")
    return output


def load_precision_geometry(module_path):
    """仅读取几何函数定义，不执行相机、检测器或绘图依赖的模块导入。"""
    import ast
    import os
    import typing
    import numpy as np

    module_path = Path(module_path)
    text = module_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(text, filename=str(module_path))
    definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    namespace = {"np": np, "math": math, "time": time, "os": os,
                 "EPS": 1e-12, "__name__": "precision_geometry_only"}
    namespace.update({name: getattr(typing, name) for name in ("List", "Sequence", "Union", "Iterable", "Dict")})
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(module_path), "exec"), namespace)
    mapper = namespace["absoute_coordinate_test_invert"]
    if "coordinate_decimals" not in mapper.__code__.co_varnames[:mapper.__code__.co_argcount]:
        raise ValueError("请先替换utils/spherical_count_geodesic_new.py为本次精度修复版。")
    return namespace


def geometry_degenerate_ids(raw):
    """只统计角点在P或T方向完全塌缩的区域。"""
    result = []
    for i, row in enumerate(raw, 1):
        p = [float(row[k]) for k in (7, 9, 11, 13)]
        t = [float(row[k]) for k in (8, 10, 12, 14)]
        if max(p)-min(p) <= 1e-12 or max(t)-min(t) <= 1e-12:
            result.append(f"D{i:05d}")
    return result


def recompute_precision_geometry(raw, detail, mapper):
    """保持检测顺序、框、类别、置信度、图像和PTZ/FoV，仅重新计算角点。"""
    import numpy as np

    by_image = {}
    for image in detail["images"]:
        name = Path(str(image["image_path"]).replace("\\", "/")).name
        if name in by_image:
            raise ValueError(f"同一任务存在重复图片名{name}，不能猜测参数对应关系。")
        by_image[name] = image
    fixed = copy.deepcopy(raw)
    largest_change = 0.0
    for i, (old, new) in enumerate(zip(raw, fixed), 1):
        if len(old) != 15:
            raise ValueError(f"D{i:05d}须为15列检测及角点数据，当前为{len(old)}列。")
        name = Path(str(old[6]).replace("\\", "/")).name
        if name not in by_image:
            raise ValueError(f"D{i:05d}找不到已有拍摄参数：{name}")
        view = by_image[name]
        pts = [(old[0], old[1]), (old[2], old[1]), (old[2], old[3]), (old[0], old[3])]
        precise, rounded = [], []
        for x, y in pts:
            args = (list(view["ptz"]), float(x), float(y), dict(view["viewing_angle_dict"]))
            precise.extend(mapper(*args, coordinate_decimals=None))
            rounded.extend(mapper(*args, coordinate_decimals=1))
        if not np.all(np.isfinite(precise)):
            raise ValueError(f"D{i:05d}产生非有限角点。")
        # 必须能复现旧角点，或旧角点本来就是未取整的；不借此修改方向和拍摄状态。
        if not (np.allclose(old[7:15], rounded, atol=1e-8, rtol=0)
                or np.allclose(old[7:15], precise, atol=1e-8, rtol=0)):
            raise ValueError(f"D{i:05d}按当前PTZ/FoV与方向设置不能复现旧角点；"
                             "本功能仅修复精度，请先核查映射版本和拍摄参数，不自动更改它们。")
        new[7:15] = [float(v) for v in precise]
        largest_change = max(largest_change, max((abs(float(a)-float(b)) for a, b in zip(old[7:15], precise)), default=0.0))
        if new[:7] != old[:7]:
            raise AssertionError("检测固定字段发生变化。")
    return fixed, largest_change


def repair_precision(parameter_overrides=None):
    """复制已标注批次并修复缓存精度；原缓存、标注及已有结果均不覆盖。"""
    batch, manifest, contexts = load_batch_context(include_raw=True)
    parameter_overrides = parameter_overrides or {}
    known_tasks = {context["task_id"] for context in contexts}
    for task_id, image_name in parameter_overrides:
        if task_id not in known_tasks:
            raise ValueError(f"参数替换配置中的任务{task_id}不在当前批次，停止以避免静默忽略。")
    project = activate_project()
    geometry_path = project / "utils" / "spherical_count_geodesic_new.py"
    geometry = load_precision_geometry(geometry_path)
    mapper = geometry["absoute_coordinate_test_invert"]
    dedup = geometry["dedup_spherical_mutual_best_by_image"]
    prefix = "batch_metadata_" if parameter_overrides else "batch_precision_"
    new_batch = batch.parent / datetime.now().strftime(prefix + "%Y%m%d_%H%M%S_%f")
    new_batch.mkdir(parents=True, exist_ok=False)
    new_manifest = copy.deepcopy(manifest)
    new_manifest.update(precision_repaired_from=str(batch), geometry_coordinate_decimals=None,
                        geometry_module_sha256=hashlib.sha256(geometry_path.read_bytes()).hexdigest(),
                        view_parameter_overrides=[{"task_id": k[0], "image_name": k[1], **v} for k,v in parameter_overrides.items()])
    for item in new_manifest["tasks"]:
        item["state"] = "pending"
    write_json(new_batch / "batch_manifest.json", new_manifest)
    reports = []
    report_rows = []
    for context, item in zip(contexts, new_manifest["tasks"]):
        task_id = context["task_id"]
        old_task, new_task = batch / task_id, new_batch / task_id
        try:
            detail = read_json(old_task / "algorithm" / "summary.json")
            raw = context["raw"]
            fixed, max_change = recompute_precision_geometry(raw, detail, mapper)
            fixed, parameter_updates = apply_verified_view_parameters(fixed, detail, mapper, task_id, parameter_overrides)
            max_change = max((abs(float(a)-float(b)) for before, after in zip(raw, fixed)
                              for a, b in zip(before[7:15], after[7:15])), default=0.0)
            check_cached_detections(fixed, read_json(old_task / "algorithm" / "annotation_reference.json"))
            inputs = copy.deepcopy(fixed)
            start = time.perf_counter_ns()
            labels, groups, stats = dedup(inputs, tau=context["baseline_tau"], verbose=False)
            dedup_ms = (time.perf_counter_ns()-start)/1_000_000
            membership, names = prediction_membership(fixed, groups, stats["C"])
            predictions = {f"D{i:05d}": membership[detection_key(d)] for i, d in enumerate(fixed, 1)}
            old_groups = {key: tuple(sorted(r["detection_id"] for r in context["rows"] if context["old_predictions"][r["detection_id"]] == key)) for key in set(context["old_predictions"].values())}
            new_groups = {key: tuple(sorted(r["detection_id"] for r in context["rows"] if predictions[r["detection_id"]] == key)) for key in set(predictions.values())}
            partition_changed = set(old_groups.values()) != set(new_groups.values())
            before_metrics = calculate_metrics(context["rows"], context["old_predictions"])
            after_metrics = calculate_metrics(context["rows"], predictions)

            new_task.mkdir()
            shutil.copytree(old_task / "annotation", new_task / "annotation")
            shutil.copytree(old_task / "algorithm", new_task / "algorithm")
            if hashlib.sha256((new_task / "annotation" / context["annotation_file"]).read_bytes()).hexdigest() != context["annotation_sha256"]:
                raise AssertionError("复制后人工标注校验失败。")
            refresh_parameter_audit(old_task, new_task, parameter_updates)
            write_json(new_task / "view_parameter_updates.json", parameter_updates)
            cfg = read_json(old_task / "run_config.json")
            cfg.update(precision_repaired_from=str(old_task), geometry_coordinate_decimals=None,
                       verified_view_parameter_updates=parameter_updates)
            write_json(new_task / "run_config.json", cfg)
            detail["groups"], detail["stats"], detail["labels"] = groups, stats, labels.tolist() if hasattr(labels, "tolist") else labels
            detail["precision_repair"] = {"source_run_dir": str(old_task), "only_geometry_precision_changed": not bool(parameter_updates), "view_parameter_updates": parameter_updates}
            summary = detail["summary"]
            summary.update(after_count=int(stats["C"]), removed_records=len(fixed)-int(stats["C"]),
                           after_per_class=json.dumps(stats["per_class_count"], ensure_ascii=False),
                           dedup_time_ms=dedup_ms)
            algorithm = new_task / "algorithm"
            write_json(algorithm / "detections_before.json", fixed)
            write_json(algorithm / "summary.json", detail)
            write_json(algorithm / "predicted_ids.json", [{"detection_id": k, "pred_id": v} for k, v in predictions.items()])
            write_json(algorithm / "prediction_groups.json", names)
            report = {"task_id": task_id, "only_geometry_precision_changed": not bool(parameter_updates), "view_parameter_updates": parameter_updates,
                      "source_raw_sha256": context["raw_sha256"], "source_annotation_sha256": context["annotation_sha256"],
                      "max_coordinate_change_deg": max_change,
                      "degenerate_before": geometry_degenerate_ids(raw), "degenerate_after": geometry_degenerate_ids(fixed),
                      "partition_changed": partition_changed, "before_metrics": before_metrics, "after_metrics": after_metrics}
            write_json(new_task / "precision_repair_report.json", report)
            reports.append(report)
            report_rows.append({"task_id": task_id, "tau_c": context["baseline_tau"],
                                "degenerate_before": len(report["degenerate_before"]), "degenerate_after": len(report["degenerate_after"]),
                                "updated_view_count": len(parameter_updates),
                                "partition_changed": partition_changed, "TP_before": before_metrics["TP"], "TP_after": after_metrics["TP"],
                                "FP_before": before_metrics["FP"], "FP_after": after_metrics["FP"],
                                "FN_before": before_metrics["FN"], "FN_after": after_metrics["FN"],
                                "FSR_before": before_metrics["false_split_rate"], "FSR_after": after_metrics["false_split_rate"]})
            item.update(state="reused", before_count=len(fixed), after_count=int(stats["C"]), precision_repaired_from=str(old_task))
            print(f"任务={task_id}；塌缩区域={len(report['degenerate_before'])}->{len(report['degenerate_after'])}；"
                  f"TP/FP/FN={before_metrics['TP']}/{before_metrics['FP']}/{before_metrics['FN']}"
                  f" -> {after_metrics['TP']}/{after_metrics['FP']}/{after_metrics['FN']}", flush=True)
        except Exception as exc:
            item.update(state="failed", error=str(exc))
            write_json(new_batch / "batch_manifest.json", new_manifest)
            raise RuntimeError(f"任务{task_id}精度修复未完成，停止且不跳过。原始批次保留；新目录：{new_batch}") from exc
        write_json(new_batch / "batch_manifest.json", new_manifest)
    write_json(new_batch / "precision_repair_report.json", reports)
    write_csv(new_batch / "precision_repair_summary.csv", report_rows, list(report_rows[0]))
    print("缓存更新完成：保留原检测和人工标注；仅更新已核实的拍摄参数及角点精度。原始批次未覆盖。")
    print("新批次目录：", new_batch)
    print('后续阈值扫描：设置MODE="batch_sensitivity"，将BATCH_RUN_DIR改为上述新目录。')
    print("原REPORT_RUN_DIR仍指向旧结果；查看新结果时需更新为新敏感性结果目录。")
    return new_batch


def apply_verified_view_parameters(raw, detail, mapper, task_id, overrides):
    """只应用用户从原始记录核实的参数，不按人工身份或指标调整参数。"""
    fixed = copy.deepcopy(raw)
    updates = []
    by_name = defaultdict(list)
    for view in detail["images"]:
        by_name[Path(str(view["image_path"]).replace("\\", "/")).name].append(view)
    for (selected_task, image_name), replacement in overrides.items():
        if selected_task != task_id:
            continue
        if len(by_name.get(image_name, [])) != 1:
            raise ValueError(f"任务{task_id}中无法唯一定位待更新图片{image_name}。")
        ptz = [float(v) for v in replacement["ptz"]]
        fov = {key: float(replacement["viewing_angle_dict"][key]) for key in ("x", "y")}
        if len(ptz) != 3 or not all(math.isfinite(v) for v in [*ptz, *fov.values()]):
            raise ValueError(f"{image_name}的替换参数应为有限的三项PTZ和两项FoV。")
        if ptz[2] <= 0 or not all(0 < v < 180 for v in fov.values()):
            raise ValueError(f"{image_name}的倍率或FoV无效。")
        if not str(replacement.get("source", "")).strip():
            raise ValueError(f"请为{image_name}记录已核实参数的来源source。")
        view = by_name[image_name][0]
        previous = {key: copy.deepcopy(view.get(key)) for key in ("ptz", "viewing_angle_dict", "csv_row", "source_ts")}
        view.update(ptz=ptz, viewing_angle_dict=fov, csv_row=replacement.get("csv_row"),
                    previous_csv_row=previous["csv_row"], metadata_source="manual_verified_override",
                    source_ts=replacement.get("source_ts"))
        affected = []
        for i, row in enumerate(fixed, 1):
            if Path(str(row[6]).replace("\\", "/")).name != image_name:
                continue
            corners = [(row[0], row[1]), (row[2], row[1]), (row[2], row[3]), (row[0], row[3])]
            values = [value for x, y in corners
                      for value in mapper(ptz, float(x), float(y), fov, coordinate_decimals=None)]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"D{i:05d}的更新角点无效。")
            row[7:15] = [float(v) for v in values]
            affected.append(f"D{i:05d}")
        updates.append({"task_id": task_id, "image_name": image_name, "previous": previous,
                        "replacement": {"ptz": ptz, "viewing_angle_dict": fov,
                                        "source_ts": replacement.get("source_ts"),
                                        "csv_row": replacement.get("csv_row"), "source": replacement["source"]},
                        "affected_detection_ids": affected})
        print(f"[拍摄参数更新] {task_id}/{image_name}：PTZ {previous['ptz']} -> {ptz}；"
              + (f"复用{len(affected)}条原检测及其人工标注。" if raw else "准备阶段已采用核实参数。"), flush=True)
    if any(a[:7] != b[:7] for a, b in zip(raw, fixed)):
        raise AssertionError("参数更新不应改变原始检测框、类别、置信度、顺序或图片路径。")
    return fixed, updates


def refresh_parameter_audit(old_task, new_task, updates):
    """保留旧审计，并在新审计中明确标记已核实参数的替换来源。"""
    source = old_task / "metadata_match_audit.csv"
    if not source.is_file():
        return
    shutil.copy2(source, new_task / "metadata_match_audit_before_repair.csv")
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields, records = list(reader.fieldnames or []), list(reader)
    by_name = {item["image_name"]: item for item in updates}
    for row in records:
        if row.get("image_name") not in by_name:
            continue
        update = by_name[row["image_name"]]
        row["status"] = "manual_verified_parameter_override"
        row["selected_csv_row"] = update["replacement"].get("csv_row") or ""
        row["details"] = json.dumps({"parameter_update": update, "previous_audit_details": row.get("details", "")}, ensure_ascii=False)
    write_csv(new_task / "metadata_match_audit.csv", records, fields)


def repair_metadata_and_sensitivity():
    """更新明确核实的拍摄参数及浮点角点，随后自动扫描原有五场景。"""
    global BATCH_RUN_DIR
    if not VIEW_PARAMETER_OVERRIDES:
        raise ValueError("请先在VIEW_PARAMETER_OVERRIDES中填写已核实的拍摄参数。")
    old_batch = BATCH_RUN_DIR
    new_batch = repair_precision(parameter_overrides=VIEW_PARAMETER_OVERRIDES)
    try:
        BATCH_RUN_DIR = str(new_batch)
        geometry_path = activate_project() / "utils" / "spherical_count_geodesic_new.py"
        geometry = load_precision_geometry(geometry_path)
        results = batch_sensitivity(dedup_override=geometry["dedup_spherical_mutual_best_by_image"],
                                    dedup_module_path=geometry_path)
        print("参数修复与敏感性分析完成。新批次：", new_batch)
        print("新敏感性结果：", results)
        print("已沿用全部原检测及人工身份，未重新检测、标注或标定相机。")
    finally:
        BATCH_RUN_DIR = old_batch


def collect_csv_parameter_updates(batch, task_ids, source):
    """按缓存中的图片匹配新CSV；不读取图片、不运行检测、不改变人工标注。"""
    manifest = read_json(batch / "batch_manifest.json")
    known = {task["task_id"] for task in manifest["tasks"]}
    if not task_ids or len(set(task_ids)) != len(task_ids) or any(task not in known for task in task_ids):
        raise ValueError("CSV_REFRESH_TASK_IDS须为当前已标注批次内不重复的任务编号。")
    index = source.read_parameter_index(METADATA_CSV_PATH)
    overrides, all_audits = {}, []
    for task_id in task_ids:
        detail = read_json(batch / task_id / "algorithm" / "summary.json")
        paths = [Path(str(view["image_path"]).replace("\\", "/")) for view in detail["images"]]
        names = [path.name for path in paths]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"{task_id}缓存中图片为空或存在重复文件名。")
        key = source.normalize_match_name(task_id)
        selected_index = resolve_duplicate_parameter_records(source, {k:v for k,v in index.items() if k[0]==key})
        ordinary = [path for path in paths if not re.match(r"^2-\d{8}_\d{6}-", path.name)]
        secondary = [path for path in paths if path not in ordinary]
        matched, audits, errors = [], [], []
        for path in ordinary:
            item, audit = source.match_image(task_id, path, selected_index)
            audits.append(audit)
            if item is None:
                errors.append(f"{path.name}: {audit['status']}")
            else:
                matched.append(item)
        second_matches, second_audits = source.align_second_captures(task_id, secondary, selected_index)
        matched.extend(second_matches)
        audits.extend(second_audits)
        for audit in second_audits:
            if audit["status"] not in {"second_capture_time_aligned", "second_capture_manual"}:
                errors.append(f"{audit['image_name']}: {audit['status']}")
        by_name = {Path(str(item["image_path"]).replace("\\", "/")).name:item for item in matched}
        if errors or set(by_name) != set(names) or len(by_name)!=len(matched):
            raise ValueError(f"{task_id}的新CSV不能完整且唯一地匹配缓存图片："+"；".join(errors)
                             +f"；缺少={sorted(set(names)-set(by_name))}。没有生成或覆盖缓存。")
        row_records = {record["csv_row"]:record for records in selected_index.values() for record in records}
        old_views = {Path(str(view["image_path"]).replace("\\", "/")).name:view for view in detail["images"]}
        for name in names:
            current = by_name[name]
            row = int(current["csv_row"])
            record = row_records[row]
            old = old_views[name]
            overrides[(task_id, name)] = {
                "ptz": list(current["ptz"]), "viewing_angle_dict": dict(current["viewing_angle_dict"]),
                "source_ts": record.get("ts"), "csv_row": row,
                "source": f"从用户更新的CSV同步：{METADATA_CSV_PATH}，CSV第{row}行；按缓存图片匹配，不使用身份标注调整参数。"}
            all_audits.append({"task_id":task_id, "image_name":name, "csv_row":row,
                               "source_ts":record.get("ts", ""),
                               "duplicate_resolution":record.get("duplicate_resolution", "single_record"),
                               "old_ptz":json.dumps(old["ptz"]), "new_ptz":json.dumps(current["ptz"]),
                               "old_fov":json.dumps(old["viewing_angle_dict"]), "new_fov":json.dumps(current["viewing_angle_dict"]),
                               "parameters_changed":old["ptz"]!=current["ptz"] or old["viewing_angle_dict"]!=current["viewing_angle_dict"]})
    return overrides, all_audits


def refresh_csv_and_sensitivity():
    """从最新CSV更新指定任务的拍摄参数和缓存角点，然后重新扫描全部已标注任务。"""
    global BATCH_RUN_DIR
    if not isinstance(CSV_REFRESH_TASK_IDS, (list, tuple)):
        raise ValueError("CSV_REFRESH_TASK_IDS须为任务编号列表。")
    batch = Path(BATCH_RUN_DIR)
    if not (batch / "batch_manifest.json").is_file():
        raise FileNotFoundError("BATCH_RUN_DIR须指向已标注完成且包含batch_manifest.json的批次目录。")
    csv_path = Path(METADATA_CSV_PATH)
    if not csv_path.is_file():
        raise FileNotFoundError(f"找不到更新后的CSV：{csv_path}。请修改METADATA_CSV_PATH。")
    source = load_source()
    overrides, audits = collect_csv_parameter_updates(batch, list(CSV_REFRESH_TASK_IDS), source)
    changed = sum(row["parameters_changed"] for row in audits)
    print(f"已匹配{len(CSV_REFRESH_TASK_IDS)}个指定任务、{len(audits)}张缓存图片，"
          f"其中{changed}张图片的PTZ或FoV发生变化。", flush=True)
    if not changed:
        print("新CSV与缓存参数相同；仍将建立新批次并按当前几何精度复算，不假定有性能提升。", flush=True)
    old_batch = BATCH_RUN_DIR
    new_batch = repair_precision(parameter_overrides=overrides)
    snapshot = new_batch / "source_metadata_csv_snapshot.csv"
    shutil.copy2(csv_path, snapshot)
    manifest = read_json(new_batch / "batch_manifest.json")
    manifest["csv_refresh"] = {"task_ids":list(CSV_REFRESH_TASK_IDS), "source_csv":str(csv_path),
                               "source_csv_sha256":hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                               "snapshot":snapshot.name, "matched_view_count":len(audits), "changed_view_count":changed}
    write_json(new_batch / "batch_manifest.json", manifest)
    write_csv(new_batch / "csv_parameter_refresh_audit.csv", audits, list(audits[0]))
    for task_id in CSV_REFRESH_TASK_IDS:
        cfg_path = new_batch / task_id / "run_config.json"
        cfg = read_json(cfg_path)
        cfg["previous_metadata_csv"] = cfg.get("metadata_csv")
        cfg["metadata_csv"] = str(csv_path)
        write_json(cfg_path, cfg)
    try:
        BATCH_RUN_DIR = str(new_batch)
        geometry_path = activate_project() / "utils" / "spherical_count_geodesic_new.py"
        geometry = load_precision_geometry(geometry_path)
        results = batch_sensitivity(dedup_override=geometry["dedup_spherical_mutual_best_by_image"],
                                    dedup_module_path=geometry_path)
        print("CSV参数同步与全部任务的敏感性分析完成。")
        print("新批次目录：", new_batch)
        print("新敏感性结果目录：", results)
        print("参数变化明细：", new_batch / "csv_parameter_refresh_audit.csv")
        print("原检测框、检测编号、人工标注及原结果均未覆盖；没有重新检测或标定相机。")
    finally:
        BATCH_RUN_DIR = old_batch


def main():
    actions = {"export": export, "evaluate": evaluate, "sensitivity": sensitivity,
               "batch_export": batch_export, "batch_evaluate": batch_evaluate, "batch_sensitivity": batch_sensitivity,
               "print_errors": print_errors, "repair_precision": repair_precision,
               "repair_metadata_and_sensitivity": repair_metadata_and_sensitivity,
               "refresh_csv_and_sensitivity": refresh_csv_and_sensitivity}
    if MODE not in actions:
        raise ValueError("MODE须为："+", ".join(actions))
    initialize_runtime_diagnostics()
    actions[MODE]()
    update_runtime_stage("程序正常完成", echo=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)

