# -*- coding: utf-8 -*-
"""
根据 Labelme JSON 生成论文中的野外场景抓拍统计表。

统计范围：
1. 每个场景文件夹中，文件名包含 clean_panorama 的 JSON 是广角标注；
2. 其余 JSON 是抓拍视点标注；
3. 只有同时出现在广角 JSON 和抓拍 JSON 中的目标才进入论文统计；
4. 广角中存在但抓拍中不存在的目标视为漏拍，仅在控制台提示，不写入表格；
5. 像素占比 = 目标标注框面积 / 原始整幅图像面积；
6. 每个场景可以设置不同的最小成像比例阈值；
7. 一个抓拍 JSON 中包含两个及以上有效目标时，记为联合抓拍视点。

输出：
    统计结果/field_evaluation_summary.xlsx

可直接在 Windows PyCharm 中运行，不需要命令行参数。
首次使用请安装：pip install openpyxl
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# =============================================================================
# 用户配置区
# =============================================================================

# 根目录：其下每个子文件夹代表一个场景。
DATA_ROOT = Path(r"D:\pyprogramfile\static_capture\像素统计\json_data")

# 输出目录。
OUTPUT_DIR = DATA_ROOT / "统计结果"

# 广角 JSON 文件名中包含的关键词，不区分大小写。
PANORAMA_KEYWORD = "clean_panorama"

# 按“场景文件夹名称”分别设置最小成像比例。
# 0.01 表示目标框面积至少占整幅图像面积的 1%。
# 请将下面的键修改为你的实际文件夹名称，并填写实验使用的真实阈值。
SCENE_MIN_IMAGING_RATIOS: Dict[str, float] = {
    "open_grassland": 0.002,
    "mixed_grassland": 0.01,
    "waterbird": 0.004,
    "wetland_bird": 0.006,
}

# 如果场景未写入上面的字典：
# None = 直接报错，防止误用错误阈值；
# 数值 = 对未单独配置的场景使用该默认值。
DEFAULT_MIN_IMAGING_RATIO: Optional[float] = None

# 如果只处理指定场景，在列表中填写文件夹名；None 表示处理全部场景。
# 示例：SCENE_NAMES = ["mixed_grassland", "waterbird"]
SCENE_NAMES: Optional[List[str]] = None

# 同一目标编号不应出现在多个抓拍 JSON 中。保持 True 可避免重复统计。
STRICT_DUPLICATE_CAPTURE_IDS = True

# 论文表格中的像素占比保留小数位数，例如 1.234%。
OCCUPANCY_PERCENT_DECIMALS = 3


# =============================================================================
# 数据结构
# =============================================================================


@dataclass(frozen=True)
class Annotation:
    label: str
    json_path: Path
    image_width: int
    image_height: int
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def box_width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def box_height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def box_area(self) -> float:
        return self.box_width * self.box_height

    @property
    def occupancy(self) -> float:
        image_area = self.image_width * self.image_height
        if image_area <= 0:
            raise ValueError(f"图像面积无效：{self.json_path}")
        return self.box_area / image_area


@dataclass
class SceneStatistics:
    scene: str
    threshold: float
    evaluated_targets: int
    capture_views: int
    qualified_targets: int
    wide_box_areas: List[float]
    capture_box_areas: List[float]
    capture_occupancies: List[float]
    below_threshold_box_areas: List[float]
    below_threshold_occupancies: List[float]
    below_threshold_shortfalls: List[float]
    missed_ids: List[str]


# =============================================================================
# Labelme JSON 读取与检查
# =============================================================================


def natural_key(value: str) -> List[object]:
    """自然排序：T2 排在 T10 前面。"""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(value))
    ]


def get_scene_threshold(scene_name: str) -> float:
    if scene_name in SCENE_MIN_IMAGING_RATIOS:
        threshold = SCENE_MIN_IMAGING_RATIOS[scene_name]
    elif DEFAULT_MIN_IMAGING_RATIO is not None:
        threshold = DEFAULT_MIN_IMAGING_RATIO
    else:
        raise KeyError(
            f"场景 '{scene_name}' 尚未设置质量阈值。请在 "
            "SCENE_MIN_IMAGING_RATIOS 中加入该文件夹名称及阈值。"
        )

    if not isinstance(threshold, (int, float)) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(
            f"场景 '{scene_name}' 的阈值必须是 0 到 1 之间的小数，"
            f"当前值为：{threshold}"
        )
    return float(threshold)


def read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except UnicodeDecodeError:
        with path.open("r", encoding="utf-8-sig") as file:
            return json.load(file)
    except Exception as exc:
        raise ValueError(f"无法读取 JSON：{path}\n{exc}") from exc


def read_annotations(path: Path) -> Dict[str, Annotation]:
    data = read_json(path)
    image_width = data.get("imageWidth")
    image_height = data.get("imageHeight")
    if not isinstance(image_width, (int, float)) or not isinstance(image_height, (int, float)):
        raise ValueError(f"JSON 缺少有效的 imageWidth/imageHeight：{path}")

    image_width = int(image_width)
    image_height = int(image_height)
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"图像尺寸无效：{path}")

    annotations: Dict[str, Annotation] = {}
    shapes = data.get("shapes", [])
    if not isinstance(shapes, list):
        raise ValueError(f"shapes 不是列表：{path}")

    for index, shape in enumerate(shapes, start=1):
        label = str(shape.get("label", "")).strip()
        if not label:
            raise ValueError(f"{path.name} 的第 {index} 个标注没有目标编号。")
        if label in annotations:
            raise ValueError(
                f"{path.name} 中目标编号 '{label}' 重复。请在 Labelme 中修正。"
            )

        points = shape.get("points", [])
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError(f"{path.name} 中目标 '{label}' 的 points 无效。")

        try:
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
        except Exception as exc:
            raise ValueError(f"{path.name} 中目标 '{label}' 的坐标无效。") from exc

        raw_x1, raw_x2 = min(xs), max(xs)
        raw_y1, raw_y2 = min(ys), max(ys)
        x1 = min(max(raw_x1, 0.0), float(image_width))
        x2 = min(max(raw_x2, 0.0), float(image_width))
        y1 = min(max(raw_y1, 0.0), float(image_height))
        y2 = min(max(raw_y2, 0.0), float(image_height))

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"{path.name} 中目标 '{label}' 的框宽度或高度不大于 0。")

        shape_type = str(shape.get("shape_type", "polygon") or "polygon").lower()
        if shape_type != "rectangle":
            print(
                f"[警告] {path.name} / {label} 的 shape_type={shape_type}，"
                "程序将使用其外接矩形计算像素占比。"
            )
        if (raw_x1, raw_y1, raw_x2, raw_y2) != (x1, y1, x2, y2):
            print(f"[警告] {path.name} / {label} 的坐标越界，已截断到图像边界。")

        annotations[label] = Annotation(
            label=label,
            json_path=path,
            image_width=image_width,
            image_height=image_height,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
        )

    return annotations


def find_scene_jsons(scene_dir: Path) -> Tuple[Path, List[Path]]:
    json_files = sorted(scene_dir.glob("*.json"), key=lambda item: natural_key(item.name))
    panorama_files = [
        path for path in json_files
        if PANORAMA_KEYWORD.lower() in path.stem.lower()
    ]
    if len(panorama_files) != 1:
        raise ValueError(
            f"场景 '{scene_dir.name}' 应有且仅有一个文件名包含 "
            f"'{PANORAMA_KEYWORD}' 的广角 JSON，实际找到 {len(panorama_files)} 个。"
        )

    panorama_path = panorama_files[0]
    capture_paths = [path for path in json_files if path != panorama_path]
    if not capture_paths:
        raise ValueError(f"场景 '{scene_dir.name}' 没有抓拍 JSON。")
    return panorama_path, capture_paths


def discover_scene_dirs() -> List[Path]:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"数据目录不存在：{DATA_ROOT}")

    if SCENE_NAMES:
        result = [DATA_ROOT / name for name in SCENE_NAMES]
        missing = [str(path) for path in result if not path.is_dir()]
        if missing:
            raise FileNotFoundError("以下场景文件夹不存在：\n" + "\n".join(missing))
        return result

    result = [
        path for path in DATA_ROOT.iterdir()
        if path.is_dir()
        and path.resolve() != OUTPUT_DIR.resolve()
        and any(path.glob("*.json"))
    ]

    # 兼容 DATA_ROOT 本身就是一个场景文件夹。
    if not result and any(DATA_ROOT.glob("*.json")):
        result = [DATA_ROOT]

    if not result:
        raise FileNotFoundError(f"在 {DATA_ROOT} 下没有找到场景 JSON。")
    return sorted(result, key=lambda path: natural_key(path.name))


# =============================================================================
# 场景统计
# =============================================================================


def process_scene(scene_dir: Path) -> SceneStatistics:
    scene = scene_dir.name
    threshold = get_scene_threshold(scene)
    panorama_path, capture_paths = find_scene_jsons(scene_dir)
    panorama = read_annotations(panorama_path)
    if not panorama:
        raise ValueError(f"场景 '{scene}' 的广角 JSON 没有目标标注。")

    capture_occurrences: Dict[str, List[Tuple[str, Annotation]]] = {}
    valid_view_target_ids: Dict[str, List[str]] = {}

    for capture_path in capture_paths:
        capture_annotations = read_annotations(capture_path)
        view_id = capture_path.stem
        matched_ids = sorted(
            set(capture_annotations).intersection(panorama), key=natural_key
        )
        unexpected_ids = sorted(
            set(capture_annotations).difference(panorama), key=natural_key
        )

        if unexpected_ids:
            print(
                f"[警告] 场景 {scene} 的 {capture_path.name} 含有广角图中不存在的编号："
                f"{', '.join(unexpected_ids)}。这些编号不参与统计。"
            )

        # 没有任何有效目标的抓拍 JSON 不进入论文表格。
        if not matched_ids:
            print(f"[忽略] {scene}/{capture_path.name} 没有可匹配目标。")
            continue

        valid_view_target_ids[view_id] = matched_ids
        for target_id in matched_ids:
            capture_occurrences.setdefault(target_id, []).append(
                (view_id, capture_annotations[target_id])
            )

    duplicated = {
        target_id: occurrences
        for target_id, occurrences in capture_occurrences.items()
        if len(occurrences) > 1
    }
    if duplicated and STRICT_DUPLICATE_CAPTURE_IDS:
        messages = []
        for target_id in sorted(duplicated, key=natural_key):
            views = ", ".join(view_id for view_id, _ in duplicated[target_id])
            messages.append(f"{target_id}: {views}")
        raise ValueError(
            f"场景 '{scene}' 中同一目标出现在多个抓拍视点："
            + "; ".join(messages)
            + "。请修正标注，避免重复统计。"
        )

    # 非严格模式下，为避免同一目标重复计数，选取像素占比最大的一次。
    selected_capture = {
        target_id: max(occurrences, key=lambda item: item[1].occupancy)
        for target_id, occurrences in capture_occurrences.items()
    }

    evaluated_ids = sorted(
        set(panorama).intersection(selected_capture), key=natural_key
    )
    missed_ids = sorted(set(panorama).difference(selected_capture), key=natural_key)

    if not evaluated_ids:
        raise ValueError(f"场景 '{scene}' 没有能够匹配的抓拍目标。")

    if missed_ids:
        print(
            f"[漏拍-不计入论文] {scene}: {', '.join(missed_ids)} "
            f"（共 {len(missed_ids)} 个）"
        )

    wide_annotations = [panorama[target_id] for target_id in evaluated_ids]
    capture_annotations = [
        selected_capture[target_id][1] for target_id in evaluated_ids
    ]
    wide_box_areas = [annotation.box_area for annotation in wide_annotations]
    capture_box_areas = [annotation.box_area for annotation in capture_annotations]
    capture_occupancies = [annotation.occupancy for annotation in capture_annotations]
    below_threshold_box_areas = [
        box_area
        for box_area, occupancy in zip(capture_box_areas, capture_occupancies)
        if occupancy < threshold
    ]
    below_threshold_occupancies = [
        occupancy for occupancy in capture_occupancies if occupancy < threshold
    ]
    below_threshold_shortfalls = [
        (threshold - occupancy) / threshold * 100.0
        for occupancy in capture_occupancies
        if occupancy < threshold and threshold > 0
    ]
    qualified_targets = sum(
        occupancy >= threshold for occupancy in capture_occupancies
    )
    return SceneStatistics(
        scene=scene,
        threshold=threshold,
        evaluated_targets=len(evaluated_ids),
        capture_views=len(valid_view_target_ids),
        qualified_targets=qualified_targets,
        wide_box_areas=wide_box_areas,
        capture_box_areas=capture_box_areas,
        capture_occupancies=capture_occupancies,
        below_threshold_box_areas=below_threshold_box_areas,
        below_threshold_occupancies=below_threshold_occupancies,
        below_threshold_shortfalls=below_threshold_shortfalls,
        missed_ids=missed_ids,
    )


# =============================================================================
# 最终论文表格
# =============================================================================


def finite_values(values: Iterable[float]) -> List[float]:
    return [float(value) for value in values if math.isfinite(float(value))]


def format_mean_std_percent(values: Sequence[float]) -> str:
    data = finite_values(values)
    if not data:
        return ""
    mean_percent = statistics.mean(data) * 100.0
    std_percent = statistics.stdev(data) * 100.0 if len(data) >= 2 else 0.0
    decimals = OCCUPANCY_PERCENT_DECIMALS
    return f"{mean_percent:.{decimals}f} ± {std_percent:.{decimals}f}"


def format_mean_std(values: Sequence[float], decimals: int = 1) -> str:
    data = finite_values(values)
    if not data:
        return ""
    mean_value = statistics.mean(data)
    std_value = statistics.stdev(data) if len(data) >= 2 else 0.0
    return f"{mean_value:.{decimals}f} ± {std_value:.{decimals}f}"


def format_qualified(qualified: int, total: int) -> str:
    rate = qualified / total * 100.0 if total else 0.0
    return f"{qualified}/{total} ({rate:.1f}%)"


def scene_to_row(result: SceneStatistics) -> dict:
    below_count = len(result.below_threshold_occupancies)
    return {
        "Scene": result.scene,
        "Evaluated targets": result.evaluated_targets,
        "Capture views": result.capture_views,
        "Quality threshold (%)": result.threshold * 100.0,
        "Wide-view bounding-box area (10^3 px²)": format_mean_std(
            [value / 1000.0 for value in result.wide_box_areas], decimals=2
        ),
        "Zoom-in bounding-box area (10^3 px²)": format_mean_std(
            [value / 1000.0 for value in result.capture_box_areas], decimals=2
        ),
        "Zoom-in pixel occupancy (%)": format_mean_std_percent(
            result.capture_occupancies
        ),
        "Quality-compliant captures": format_qualified(
            result.qualified_targets, result.evaluated_targets
        ),
        "Below-threshold targets": below_count,
        "Below-threshold bounding-box area (10^3 px²)": (
            format_mean_std(
                [value / 1000.0 for value in result.below_threshold_box_areas],
                decimals=2,
            ) if below_count else "—"
        ),
        "Below-threshold pixel occupancy (%)": (
            format_mean_std_percent(result.below_threshold_occupancies)
            if below_count else "—"
        ),
        "Mean relative threshold shortfall (%)": (
            statistics.mean(result.below_threshold_shortfalls)
            if below_count else "—"
        ),
    }


def build_overall_row(results: Sequence[SceneStatistics]) -> dict:
    targets = sum(result.evaluated_targets for result in results)
    views = sum(result.capture_views for result in results)
    qualified = sum(result.qualified_targets for result in results)
    wide_box_areas = [value for result in results for value in result.wide_box_areas]
    capture_box_areas = [
        value for result in results for value in result.capture_box_areas
    ]
    capture_values = [value for result in results for value in result.capture_occupancies]
    below_box_areas = [
        value for result in results for value in result.below_threshold_box_areas
    ]
    below_occupancies = [
        value for result in results for value in result.below_threshold_occupancies
    ]
    shortfalls = [
        value for result in results for value in result.below_threshold_shortfalls
    ]

    return {
        "Scene": "Overall",
        "Evaluated targets": targets,
        "Capture views": views,
        "Quality threshold (%)": "Scene-specific",
        "Wide-view bounding-box area (10^3 px²)": format_mean_std(
            [value / 1000.0 for value in wide_box_areas], decimals=2
        ),
        "Zoom-in bounding-box area (10^3 px²)": format_mean_std(
            [value / 1000.0 for value in capture_box_areas], decimals=2
        ),
        "Zoom-in pixel occupancy (%)": format_mean_std_percent(capture_values),
        "Quality-compliant captures": format_qualified(qualified, targets),
        "Below-threshold targets": len(below_occupancies),
        "Below-threshold bounding-box area (10^3 px²)": (
            format_mean_std(
                [value / 1000.0 for value in below_box_areas], decimals=2
            )
            if below_box_areas else "—"
        ),
        "Below-threshold pixel occupancy (%)": (
            format_mean_std_percent(below_occupancies)
            if below_occupancies else "—"
        ),
        "Mean relative threshold shortfall (%)": (
            statistics.mean(shortfalls) if shortfalls else "—"
        ),
    }


def write_final_excel(rows: Sequence[dict], output_path: Path) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise ImportError(
            "缺少 openpyxl。请在 PyCharm 环境中安装：pip install openpyxl"
        ) from exc

    headers = [
        "Scene",
        "Evaluated targets",
        "Capture views",
        "Quality threshold (%)",
        "Wide-view bounding-box area (10^3 px²)",
        "Zoom-in bounding-box area (10^3 px²)",
        "Zoom-in pixel occupancy (%)",
        "Quality-compliant captures",
        "Below-threshold targets",
        "Below-threshold bounding-box area (10^3 px²)",
        "Below-threshold pixel occupancy (%)",
        "Mean relative threshold shortfall (%)",
    ]

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Field evaluation"
    worksheet.append(headers)
    for row in rows:
        worksheet.append([row[header] for header in headers])

    header_fill = PatternFill("solid", fgColor="1F4E78")
    overall_fill = PatternFill("solid", fgColor="D9EAF7")
    thin_gray = Side(style="thin", color="B7B7B7")
    border = Border(left=thin_gray, right=thin_gray, top=thin_gray, bottom=thin_gray)

    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = Font(color="FFFFFF", bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    for row_index in range(2, worksheet.max_row + 1):
        is_overall = worksheet.cell(row=row_index, column=1).value == "Overall"
        for cell in worksheet[row_index]:
            cell.border = border
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if is_overall:
                cell.fill = overall_fill
                cell.font = Font(bold=True)

    threshold_column = headers.index("Quality threshold (%)") + 1
    shortfall_column = headers.index("Mean relative threshold shortfall (%)") + 1
    for row_index in range(2, worksheet.max_row + 1):
        threshold_cell = worksheet.cell(row=row_index, column=threshold_column)
        if isinstance(threshold_cell.value, (int, float)):
            threshold_cell.number_format = "0.000"
        shortfall_cell = worksheet.cell(row=row_index, column=shortfall_column)
        if isinstance(shortfall_cell.value, (int, float)):
            shortfall_cell.number_format = "0.0"

    widths = {
        "A": 23,
        "B": 18,
        "C": 16,
        "D": 22,
        "E": 33,
        "F": 33,
        "G": 27,
        "H": 27,
        "I": 25,
        "J": 39,
        "K": 34,
        "L": 38,
    }
    for column_letter, width in widths.items():
        worksheet.column_dimensions[column_letter].width = width

    worksheet.row_dimensions[1].height = 36
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = (
        f"A1:{get_column_letter(worksheet.max_column)}{worksheet.max_row}"
    )
    worksheet.sheet_view.showGridLines = False

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)


def main() -> None:
    scene_dirs = discover_scene_dirs()
    print("=" * 78)
    print("生成论文野外场景抓拍统计表")
    print(f"数据目录：{DATA_ROOT}")
    print("漏拍目标：仅在控制台提示，不进入论文统计")
    print("=" * 78)

    results: List[SceneStatistics] = []
    for scene_dir in scene_dirs:
        result = process_scene(scene_dir)
        results.append(result)
        print(
            f"[完成] {result.scene}: "
            f"阈值={result.threshold:.3%}, "
            f"纳入目标={result.evaluated_targets}, "
            f"视点={result.capture_views}, "
            f"质量达标={result.qualified_targets}/{result.evaluated_targets}, "
            f"广角框面积={format_mean_std([v / 1000.0 for v in result.wide_box_areas], decimals=2)} kpx^2, "
            f"抓拍框面积={format_mean_std([v / 1000.0 for v in result.capture_box_areas], decimals=2)} kpx^2, "
            f"抓拍占比={format_mean_std_percent(result.capture_occupancies)}%"
        )

    table_rows = [scene_to_row(result) for result in results]
    table_rows.append(build_overall_row(results))

    output_path = OUTPUT_DIR / "field_evaluation_summary.xlsx"
    write_final_excel(table_rows, output_path)

    total_missed = sum(len(result.missed_ids) for result in results)
    print("=" * 78)
    print(f"论文表格已生成：{output_path}")
    print(f"未纳入论文的漏拍目标：{total_missed} 个")
    print("=" * 78)


if __name__ == "__main__":
    main()
