# -*- coding: utf-8 -*-
"""逐任务计算：初始广角图像平面内，实际计数变焦视场并集的面积覆盖率。

解压到项目根目录，在顶部设置路径后由PyCharm运行。不加载YOLO，不访问相机。
沿用项目像素/PT连续关系反算中心，并使用平面变焦窗口近似。
该值不是地面面积覆盖率、动物覆盖率或质量达标覆盖率。
"""
import csv
import importlib.util
import json
import math
import statistics
import struct
import time
import traceback
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from project_coverage_geometry import ProjectGeometry

# ======================= 用户配置 =======================
# 采用项目utils/pixel_to_pt.py的默认方向与连续公式反算中心。
# calibrated：使用utils/translate_z.py引用的CAMERA_CONFIG和onviftosdk_z。
# logged：使用每图日志FoV，仍沿用项目像素/PT关系和相同平面窗口公式。
ZOOM_FOV_SOURCE = "calibrated"
PIXEL_TO_PT_FUNCTION = "re_absoute_coordinate_test_invert"
REVERSE_PAN_OVERRIDE = None      # None=使用项目函数默认值（本次附件为False）
REVERSE_TILT_OVERRIDE = None
PAN_OFFSET_DEG = 0.0
TILT_OFFSET_DEG = 0.0
_PROJECT_GEOMETRY = None
# 优先建议复用原计数程序成功任务的summary.json，确保图片集合完全一致。
# "counting_results"：设置PREVIOUS_COUNT_RUN_DIR为batch_csv_...目录。
# "task_folders"：扫描原始任务图片，沿用附件的CSV匹配规则。
### 注意：运行牛马的覆盖率时 utils/pixel_to_pt.py 中的reverse_pan=True, reverse_tilt=True
INPUT_MODE = "task_folders"
TASKS_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\save"
METADATA_CSV_PATH = r"D:\pyprogramfile\static_capture\计数数据\ptz_log1.csv"
PREVIOUS_COUNT_RUN_DIR = r""
SAVE_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\area_coverage"
# 设置全景图、检测图根目录（支持各任务子目录）；空字符串时尝试日志旧路径。
WIDE_IMAGES_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\计数数据\原始数据\牛马\box"
DETECTION_IMAGES_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\牛马\box"

### 注意：运行水鸟的覆盖率时 utils/pixel_to_pt.py 中的reverse_pan=False, reverse_tilt=False
# TASKS_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\水鸟\save"
# METADATA_CSV_PATH = r"D:\pyprogramfile\static_capture\计数数据\ptz_log.csv"
# PREVIOUS_COUNT_RUN_DIR = r""
# SAVE_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\水鸟\area_coverage"
# # 设置全景图、检测图根目录（支持各任务子目录）；空字符串时尝试日志旧路径。
# WIDE_IMAGES_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\计数数据\原始数据\水鸟\box"
# DETECTION_IMAGES_ROOT_DIR = r"D:\pyprogramfile\static_capture\计数数据\原始数据\水鸟\box"

# 两张底图都在box目录时只需填写这一项；支持box下各任务子目录。
# task_folders模式留空时，自动尝试TASKS_ROOT_DIR/box及其同级box目录。
BOX_IMAGES_ROOT_DIR = r""
# 自动匹配不到/存在同名冲突时，直接指定对应的两张2560x1440图片。
# IMAGE_PATH_OVERRIDES = {"20260117_111753": {
#     "wide": r"D:\images\20260117_111753-20260117_111753.jpg",
#     "detection": r"D:\images\20260117_111753-20260117_111753boxs.jpg"}}
IMAGE_PATH_OVERRIDES = {}
DETECTION_NAME_SUFFIXES = ("boxs", "_boxs", "_boxes", "boxes")
SAVE_IMAGE_OVERLAYS = True
IMAGE_WIDTH = 2560
IMAGE_HEIGHT = 1440
OVERLAY_LINE_WIDTH = 4

# 初始广角日志通过旧路径中的完整目录名识别，不根据最小倍率猜测。
WIDE_SOURCE_PATH_PARTS = ("image_cache",)
# 如同任务有多张广角图，人工核对后指定日志行号（表头为第1行）。
# 也支持没有image_cache标记时手动选择；只能选择该任务内有效日志行。
WIDE_CSV_ROW_OVERRIDES = {}      # 例如 {"20260621_105835": 12}
# 原计数程序对冲突变焦记录的行号覆盖；task_folders模式应与计数时一致。
CSV_ROW_OVERRIDES = {}
SECOND_CAPTURE_MIN_DELAY_S = 0
SECOND_CAPTURE_MAX_DELAY_S = 2
EXCLUDE_NAME_PARTS = ()

# 归一化初始广角图像上的均匀像素中心采样；不需要读取原图。
GRID_WIDTH = 2560
GRID_HEIGHT = 1440
CHECK_GRID_CONVERGENCE = True   # 额外计算半分辨率，报告两种网格的百分比点差
CONVERGENCE_WARNING_PP = 0.10
SAVE_COVERAGE_MASK = True
METADATA_SOURCE = Path(__file__).with_name("Cross-View Spherical Deduplication for Category-wise Counting——niuma.py")
# METADATA_SOURCE = Path(__file__).with_name("Cross-View Spherical Deduplication for Category-wise Counting——bird.py")

TASK_FIELDS = ["task_name", "status", "zoom_image_count", "unique_view_count",
               "wide_csv_row", "wide_pan_deg", "wide_tilt_deg", "wide_zoom_ratio",
               "wide_fov_x_deg", "wide_fov_y_deg", "grid_width", "grid_height",
               "covered_grid_cells", "total_grid_cells", "area_coverage_pct",
               "coarse_coverage_pct", "grid_difference_pp", "grid_warning",
               "zero_intersection_view_count", "overlay_status", "overlay_details", "error"]
VIEW_FIELDS = ["task_name", "image_name", "csv_row", "pan_deg", "tilt_deg", "zoom_ratio",
               "fov_x_deg", "fov_y_deg", "individual_coverage_pct",
               "additional_union_coverage_pp", "center_u_px", "center_v_px",
               "window_width_px", "window_height_px", "mapped_fov_x_deg",
               "mapped_fov_y_deg", "inverse_roundtrip_error_deg", "fov_source"]


def project_geometry():
    global _PROJECT_GEOMETRY
    if _PROJECT_GEOMETRY is None:
        _PROJECT_GEOMETRY = ProjectGeometry(
            ZOOM_FOV_SOURCE, PIXEL_TO_PT_FUNCTION,
            REVERSE_PAN_OVERRIDE, REVERSE_TILT_OVERRIDE,
            PAN_OFFSET_DEG, TILT_OFFSET_DEG)
    return _PROJECT_GEOMETRY


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_matching_source():
    if not METADATA_SOURCE.is_file():
        raise FileNotFoundError("请同时保留压缩包内的counting_metadata_source.py")
    spec = importlib.util.spec_from_file_location("counting_metadata_for_coverage", METADATA_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CSV_ROW_OVERRIDES = CSV_ROW_OVERRIDES
    module.SECOND_CAPTURE_MIN_DELAY_S = SECOND_CAPTURE_MIN_DELAY_S
    module.SECOND_CAPTURE_MAX_DELAY_S = SECOND_CAPTURE_MAX_DELAY_S
    module.EXCLUDE_NAME_PARTS = EXCLUDE_NAME_PARTS
    return module


def is_wide_source(record):
    parts = str(record["old_path"]).replace("\\", "/").casefold().split("/")
    return any(p.casefold() in parts for p in WIDE_SOURCE_PATH_PARTS)


def pick_wide(task_name, index, source):
    # 重复的同文件名日志按原规则取最后一条，但不在不同广角图之间猜选。
    candidates = [records[-1] for (task, _), records in index.items()
                  if task == source.normalize_match_name(task_name)]
    override = WIDE_CSV_ROW_OVERRIDES.get(task_name)
    if override is not None:
        chosen = [r for (task, _), records in index.items()
                  if task == source.normalize_match_name(task_name)
                  for r in records if r["csv_row"] == override]
        if len(chosen) != 1 or chosen[0]["error"]:
            raise ValueError("广角行号覆盖无效，必须属于本任务且参数有效")
        return chosen[0]
    wide = [r for r in candidates if is_wide_source(r)]
    if len(wide) != 1:
        detail = [(r["csv_row"], r["old_path"]) for r in wide]
        raise ValueError("初始广角记录缺失或不唯一。候选=%s；请设置WIDE_CSV_ROW_OVERRIDES" % detail)
    if wide[0]["error"]:
        raise ValueError("初始广角参数无效：" + wide[0]["error"])
    return wide[0]


def validate_view(view):
    p, t, z = map(float, view["ptz"])
    fx = float(view["viewing_angle_dict"]["x"])
    fy = float(view["viewing_angle_dict"]["y"])
    if not all(math.isfinite(v) for v in (p, t, z, fx, fy)):
        raise ValueError("视点参数包含非有限值")
    if not (z > 0 and 0 < fx < 180 and 0 < fy < 180):
        raise ValueError("倍率/FoV超出有效范围")
    return p, t, z, fx, fy


def union_coverage(wide, views, width, height, details=True):
    if width < 2 or height < 2:
        raise ValueError("覆盖网格宽高须至少为2")
    validate_view(wide)
    # 所有边界统一为2560x1440像素单位，低分辨率检查只改变采样密度。
    x = ((np.arange(width)+.5)*IMAGE_WIDTH/width)[None,:]
    y = ((np.arange(height)+.5)*IMAGE_HEIGHT/height)[:,None]
    union = np.zeros((height, width), dtype=bool)
    rows = []
    for view in views:
        p, t, z, fx, fy = validate_view(view)
        rect=project_geometry().rectangle(wide,view,IMAGE_WIDTH,IMAGE_HEIGHT)
        mask=((x>=rect['left']) & (x<=rect['right'])
              & (y>=rect['top']) & (y<=rect['bottom']))
        additional = np.count_nonzero(mask & ~union)
        union |= mask
        if details:
            rows.append(dict(image_name=Path(str(view.get("image_path", ""))).name,
                             csv_row=view.get("csv_row", ""), pan_deg=p, tilt_deg=t,
                             zoom_ratio=z, fov_x_deg=fx, fov_y_deg=fy,
                             individual_coverage_pct=100.0 * np.count_nonzero(mask) / mask.size,
                             additional_union_coverage_pp=100.0 * additional / mask.size,
                             **{k:rect[k] for k in VIEW_FIELDS if k in rect}))
    return union, rows


def write_mask_png(path, mask):
    # 只输出初始广角坐标系内的覆盖示意图：绿色=覆盖，灰色=未覆盖。
    rgb = np.empty((*mask.shape, 3), dtype=np.uint8)
    rgb[:] = [225, 225, 225]
    rgb[mask] = [38, 160, 85]
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data) & 0xffffffff))
    raw = b"".join(b"\x00" + line.tobytes() for line in rgb)
    payload = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", mask.shape[1], mask.shape[0], 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    Path(path).write_bytes(payload)


def footprint_polygon(wide, view):
    """按论文平面窗口模型绘制矩形；边界与面积统计完全一致。"""
    rect=project_geometry().rectangle(wide,view,IMAGE_WIDTH,IMAGE_HEIGHT)
    x1=max(0.0,rect['left']);x2=min(float(IMAGE_WIDTH),rect['right'])
    y1=max(0.0,rect['top']);y2=min(float(IMAGE_HEIGHT),rect['bottom'])
    if x1>=x2 or y1>=y2:
        return []
    return [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]


def build_image_index(root):
    if not str(root).strip():
        return {}
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError("图片根目录不存在：" + str(base))
    result = {}
    for path in base.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            result.setdefault(path.name.casefold(), []).append(path)
    return result


def find_image(task, name, image_index):
    candidates = image_index.get(name.casefold(), [])
    if len(candidates) > 1:
        selected = [p for p in candidates if task.casefold() in
                    [part.casefold() for part in p.parts[:-1]]]
        if len(selected) == 1:
            return selected[0]
        raise ValueError("图片同名冲突，请设置IMAGE_PATH_OVERRIDES：" + name)
    return candidates[0] if candidates else None


def unique_existing_image(candidates, description):
    unique = list(dict.fromkeys(p.resolve() for p in candidates if p.is_file()))
    if len(unique) > 1:
        raise ValueError(description + "存在多张图片：" + "; ".join(str(p) for p in unique))
    return unique[0] if unique else None


def resolve_overlay_images(task, wide_record, wide_index, detection_index, source):
    """按来源优先级选择一对底图；不将box目录与日志旧目录的副本混为候选。"""
    override = IMAGE_PATH_OVERRIDES.get(task, {})
    basename = source.file_basename(wide_record["old_path"])
    if override.get("wide"):
        wide_path = Path(override["wide"])
    else:
        wide_path = find_image(task, basename, wide_index)
        # 提供了box/全景图片索引时不退回旧路径，避免混用旧副本。
        if wide_path is None and not wide_index:
            old = Path(wide_record["old_path"])
            wide_path = old if old.is_file() else None
    if override.get("detection"):
        return {"wide": wide_path, "detection": Path(override["detection"])}

    stem, extension = Path(basename).stem, Path(basename).suffix
    names = [stem + suffix + extension for suffix in DETECTION_NAME_SUFFIXES]
    # 第一优先级：与选中的全景图同一文件夹，即box/任务编号/。
    detection = None
    if wide_path is not None:
        detection = unique_existing_image([wide_path.parent/name for name in names],
                                          "全景图同目录的检测图")
    # 若同目录没有检测图，再查单独配置的检测根目录；不与第一优先级合并。
    if detection is None:
        candidates = [find_image(task,name,detection_index) for name in names]
        detection = unique_existing_image([p for p in candidates if p is not None],
                                          "指定检测根目录的检测图")
    # 没有配置任何底图索引时，才尝试日志中的旧目录。
    if detection is None and not wide_index and not detection_index:
        parent = Path(wide_record["old_path"]).parent
        detection = unique_existing_image([parent/name for name in names],
                                          "日志旧目录的检测图")
    return {"wide": wide_path, "detection": detection}


def save_overlays(task, wide_record, wide, views, destination, wide_index, detection_index, source):
    from PIL import Image, ImageDraw, ImageFont
    paths = resolve_overlay_images(task, wide_record, wide_index, detection_index, source)
    messages = []
    write_json(destination/"overlay_source_images.json",
               {kind: str(path.resolve()) if path is not None else None
                for kind,path in paths.items()})
    colors = [(255,70,40), (20,160,255), (255,180,0), (180,40,220),
              (0,180,95), (255,50,150), (20,180,180), (130,100,255)]
    polygons = [dict(view_id=i, image_path=v.get("image_path", ""),
                     csv_row=v.get("csv_row", ""), polygon_px=footprint_polygon(wide,v),
                     color_rgb=colors[(i-1)%len(colors)]) for i,v in enumerate(views,1)]
    write_json(destination/"coverage_boundaries.json", polygons)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    saved = 0
    for kind in ["wide", "detection"]:
        path = paths.get(kind)
        if path is None or not path.is_file():
            messages.append(kind + "图片缺失，请设置对应根目录或IMAGE_PATH_OVERRIDES")
            continue
        try:
            with Image.open(path) as original:
                if original.size != (IMAGE_WIDTH, IMAGE_HEIGHT):
                    raise ValueError("图片尺寸为%s，要求2560x1440，不自动缩放" % (original.size,))
                canvas = original.convert("RGB")
            draw = ImageDraw.Draw(canvas)
            for item in polygons:
                poly = [tuple(p) for p in item["polygon_px"]]
                if len(poly) < 3:
                    continue
                color = tuple(item["color_rgb"])
                draw.line(poly+[poly[0]], fill=color, width=OVERLAY_LINE_WIDTH)
                x,y = poly[0]
                x=max(0,min(IMAGE_WIDTH-80,int(x)+5))
                y=max(0,min(IMAGE_HEIGHT-36,int(y)+5))
                text = 'V%d' % item['view_id']
                box = draw.textbbox((x,y),text,font=font)
                draw.rectangle((box[0]-2,box[1]-2,box[2]+2,box[3]+2),fill=(255,255,255))
                draw.text((x,y),text,font=font,fill=color)
            canvas.save(destination/("coverage_on_"+kind+".png"))
            canvas.close()
            saved += 1
        except Exception as exc:
            messages.append(kind + ": " + str(exc))
    return ("complete" if saved==2 else "partial" if saved else "missing"), "; ".join(messages)


def prepared_tasks(source, index):
    if INPUT_MODE == "counting_results":
        root = Path(PREVIOUS_COUNT_RUN_DIR)
        summaries = sorted(root.glob("*/summary.json"))
        if not PREVIOUS_COUNT_RUN_DIR.strip() or not summaries:
            raise ValueError("请设置PREVIOUS_COUNT_RUN_DIR为原计数batch_csv结果目录")
        tasks = []
        for path in summaries:
            obj = json.loads(path.read_text(encoding="utf-8"))
            task = obj.get("summary", {}).get("task_name", path.parent.name)
            if obj.get("summary", {}).get("status") != "success":
                tasks.append((task, [], ["原计数任务并非success，未计算覆盖率"]))
                continue
            images = obj.get("images", [])
            if not images:
                tasks.append((task, [], ["原计数summary未包含逐图PTZ及FoV"]))
                continue
            tasks.append((task, images, []))
        return tasks, []
    if INPUT_MODE != "task_folders":
        raise ValueError("INPUT_MODE必须为task_folders或counting_results")
    root = Path(TASKS_ROOT_DIR)
    if not root.is_dir():
        raise FileNotFoundError(root)
    # 不改名、不递归捞取其他图像，与原计数脚本一致。
    tasks, audits = [], []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name.casefold() == "box":
            continue  # 全景/检测底图目录，不作为一个变焦计数任务
        paths = source.collect_images(folder)
        if not paths:
            continue
        secondary = [p for p in paths if source.re.match(r"^2-\d{8}_\d{6}-", p.name)]
        ordinary = [p for p in paths if p not in secondary]
        matched, errors = [], []
        for path in ordinary:
            item, audit = source.match_image(folder.name, path, index)
            audits.append(audit)
            if item is not None:
                matched.append(item)
            elif audit["status"] != "excluded_source":
                errors.append(path.name + ": " + audit["status"])
        second, second_audits = source.align_second_captures(folder.name, secondary, index)
        matched.extend(second)
        audits.extend(second_audits)
        errors.extend(a["image_name"] + ": " + a["status"] for a in second_audits
                      if a["status"] not in {"second_capture_time_aligned", "second_capture_manual"})
        tasks.append((folder.name, matched, errors))
    return tasks, audits


def main():
    geometry=project_geometry()
    print('覆盖几何:',geometry.info())
    source = load_matching_source()
    index = source.read_parameter_index(METADATA_CSV_PATH)
    tasks, audits = prepared_tasks(source, index)
    if not tasks:
        raise ValueError("没有待统计任务")
    box_root = BOX_IMAGES_ROOT_DIR
    if not str(box_root).strip() and INPUT_MODE == "task_folders":
        for candidate in [Path(TASKS_ROOT_DIR)/"box", Path(TASKS_ROOT_DIR).parent/"box"]:
            if candidate.is_dir():
                box_root = str(candidate)
                break
    wide_root = WIDE_IMAGES_ROOT_DIR or box_root
    detection_root = DETECTION_IMAGES_ROOT_DIR or box_root
    wide_index = build_image_index(wide_root) if SAVE_IMAGE_OVERLAYS else {}
    detection_index = build_image_index(detection_root) if SAVE_IMAGE_OVERLAYS else {}
    run_dir = Path(SAVE_ROOT_DIR) / datetime.now().strftime("area_coverage_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    source.write_csv(run_dir / "metadata_match_audit.csv", audits, source.AUDIT_FIELDS)
    # 保存所有可能广角记录以便核查，不为缺失/歧义任务生成伪数值。
    wide_records = []
    for (task, _), records in index.items():
        record = records[-1]
        if is_wide_source(record):
            wide_records.append(dict(task_name=task, csv_row=record["csv_row"],
                                     old_path=record["old_path"],
                                     ptz=record.get("ptz"),
                                     fov=record.get("viewing_angle_dict"), error=record["error"]))
    write_json(run_dir / "wide_reference_candidates.json", wide_records)
    write_json(run_dir / "run_config.json", dict(input_mode=INPUT_MODE,
               tasks_root=TASKS_ROOT_DIR, metadata_csv=METADATA_CSV_PATH,
               previous_count_run=PREVIOUS_COUNT_RUN_DIR,
               wide_images_root=WIDE_IMAGES_ROOT_DIR, detection_images_root=DETECTION_IMAGES_ROOT_DIR,
               box_images_root=box_root,
               image_size=[IMAGE_WIDTH,IMAGE_HEIGHT], save_image_overlays=SAVE_IMAGE_OVERLAYS,
               image_overrides=IMAGE_PATH_OVERRIDES,
               grid=[GRID_WIDTH, GRID_HEIGHT], convergence_check=CHECK_GRID_CONVERGENCE,
               wide_source_parts=WIDE_SOURCE_PATH_PARTS,
               wide_row_overrides=WIDE_CSV_ROW_OVERRIDES,
               capture_row_overrides=[dict(task=k[0], image=k[1], row=v)
                                      for k,v in CSV_ROW_OVERRIDES.items()],
               definition='Union of project-model planar zoom windows clipped to initial wide image',
               geometry=geometry.info(),
               assumptions='project continuous pixel/PT inversion and planar window approximation'))
    rows, view_rows = [], []
    for task_name, views, errors in tasks:
        row = dict.fromkeys(TASK_FIELDS, "")
        row.update(task_name=task_name, zoom_image_count=len(views), status="failed")
        try:
            if errors:
                raise ValueError("; ".join(errors))
            if not views:
                raise ValueError("未匹配到实际计数使用的变焦图像")
            wide_record = pick_wide(task_name, index, source)
            wide = dict(ptz=wide_record["ptz"], viewing_angle_dict=wide_record["viewing_angle_dict"])
            wp, wt, wz, wx, wy = validate_view(wide)
            mask, details = union_coverage(wide, views, GRID_WIDTH, GRID_HEIGHT)
            covered = int(np.count_nonzero(mask))
            value = 100.0 * covered / mask.size
            difference = coarse_value = ""
            if CHECK_GRID_CONVERGENCE:
                coarse, _ = union_coverage(wide, views, max(2, GRID_WIDTH//2),
                                           max(2, GRID_HEIGHT//2), details=False)
                coarse_value = float(100.0 * np.mean(coarse))
                difference = abs(value - coarse_value)
            row.update(status="success", unique_view_count=len({validate_view(v) for v in views}),
                       wide_csv_row=wide_record["csv_row"], wide_pan_deg=wp, wide_tilt_deg=wt,
                       wide_zoom_ratio=wz, wide_fov_x_deg=wx, wide_fov_y_deg=wy,
                       grid_width=GRID_WIDTH, grid_height=GRID_HEIGHT,
                       covered_grid_cells=covered, total_grid_cells=mask.size,
                       area_coverage_pct=value, coarse_coverage_pct=coarse_value,
                       grid_difference_pp=difference,
                       grid_warning=bool(difference != "" and difference > CONVERGENCE_WARNING_PP),
                       zero_intersection_view_count=sum(d["individual_coverage_pct"] == 0 for d in details))
            view_rows.extend(dict(task_name=task_name, **d) for d in details)
            if SAVE_COVERAGE_MASK or SAVE_IMAGE_OVERLAYS:
                dest = run_dir / task_name
                dest.mkdir(exist_ok=True)
                if SAVE_COVERAGE_MASK:
                    write_mask_png(dest / "coverage_mask.png", mask)
                write_json(dest / "view_metadata.json", dict(wide=wide, images=views))
                if SAVE_IMAGE_OVERLAYS:
                    try:
                        status, message = save_overlays(task_name, wide_record, wide, views,
                                                        dest, wide_index, detection_index, source)
                        row.update(overlay_status=status, overlay_details=message)
                    except Exception as exc:
                        row.update(overlay_status="failed", overlay_details=str(exc))
                    if row["overlay_status"] != "complete":
                        print(task_name, "画框提示:", row["overlay_details"])
            print(task_name, "面积覆盖率=%.3f%%" % value,
                  "图像数=%d" % len(views), "网格差=%s个百分点" % difference)
        except Exception as exc:
            row.update(error=str(exc))
            (run_dir / (task_name + "_error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
            print(task_name, "未计算:", exc)
        rows.append(row)
        write_csv(run_dir / "scene_area_coverage.csv", rows, TASK_FIELDS)
        write_csv(run_dir / "view_area_coverage.csv", view_rows, VIEW_FIELDS)
    values = [r["area_coverage_pct"] for r in rows if r["status"] == "success"]
    write_json(run_dir / "summary.json", dict(task_count=len(rows), successful_tasks=len(values),
               failed_tasks=len(rows)-len(values),
               mean_coverage_pct=statistics.mean(values) if values else None,
               sample_sd_pct=statistics.stdev(values) if len(values)>1 else None,
               min_coverage_pct=min(values) if values else None,
               max_coverage_pct=max(values) if values else None,
               grid_warning_tasks=sum(bool(r["grid_warning"]) for r in rows if r["status"]=="success"),
               note='逐任务百分比等权汇总；缺失/无效任务不记为0；面积按初始广角图像平面定义。'))
    print("完成：%d/%d任务。结果：%s" % (len(values), len(rows), run_dir))


if __name__ == "__main__":
    main()
