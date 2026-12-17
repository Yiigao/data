# -*- coding: utf-8 -*-
"""计数返修数据统计；Python 3.8+，仅使用标准库，PyCharm直接运行。

将本脚本与以下四个文件放在同一目录，或修改下方路径：
  水鸟数据标注_new.xlsx、牛马数据标注_new.xlsx、
  水鸟_counting_summary.csv、per_task_sensitivity.csv。

不会重新检测、去重、标注或修改输入文件。XLSX仅用于读取记录。
两列人工计数分别作为参考，不自动求平均、不虚构共识计数。
"""
import csv
import hashlib
import io
import json
import math
import posixpath
import re
import statistics
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

# ==================== 修改这里；无需命令行参数 ====================
DATA_DIR = Path(r"D:\pyprogramfile\static_capture\计数数据")
WATERBIRD_ANNOTATION_FILE = DATA_DIR / "水鸟数据标注_广角+细节.xlsx"
GRAZING_ANNOTATION_FILE = DATA_DIR / "牛马数据标注_广角+细节.xlsx"
WATERBIRD_COUNT_FILE = DATA_DIR / "水鸟_counting_summary.csv"
GRAZING_SENSITIVITY_FILE = DATA_DIR / "per_task_sensitivity.csv"
OUTPUT_PARENT = DATA_DIR / "counting_revision_results2"

ANNOTATION_COLUMNS = {
    "task": "任务号", "R1": "真实数量1", "R2": "真实数量2", "wide_view": "检测"
}
# 留空则自动寻找包含上述表头的唯一工作表。
WATERBIRD_SHEET = ""
GRAZING_SHEET = ""
# 若后续另有明确的共识列，填写列名；目前没有，不默认生成共识。
CONSENSUS_COLUMN = None

# "unspecified"：仅报告两列记录的一致性，不称为复核前独立观察者一致性。
# 确认两列是复核前独立计数后，改为 "independent_before_review"；
# 若是共同复核后仍保留的两个数，改为 "after_review_retained_counts"。
REFERENCE_COUNTS_STAGE = "unspecified"

# 仅控制终端/文字摘要中展示哪个牛马阈值；所有阈值仍完整导出。
# 0.1不是自动确定的最终论文参数；若不展示指定阈值，可改为None。
GRAZING_REPORT_TAU_C = 0.1
WATERBIRD_RUN_TAU_C = 0.1
EXPECTED_TASK_COUNTS = {"Waterbirds": 25, "Grazing animals": 13}
EXPECTED_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# ================================================================

XML_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS = {"m": XML_MAIN}
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PAIR_COUNT_FIELDS = ["TP", "FP", "FN", "TN", "predicted_cross_view_groups", "false_merge_groups",
                     "repeated_true_individuals", "false_split_individuals"]
DETECTION_FIELDS = ["raw_detection_count", "valid_detections", "false_positive_detections", "uncertain_detections"]
RATE_FIELDS = ["association_precision", "association_recall", "association_f1", "false_merge_rate", "false_split_rate"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def as_count(value, label):
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise ValueError("{}不是有效整数：{!r}".format(label, value))
    require(number.is_finite() and number >= 0 and number == number.to_integral_value(),
            "{}必须是非负整数，当前为{!r}".format(label, value))
    return int(number)


def as_tau(value):
    try:
        tau = float(value)
    except (ValueError, TypeError):
        raise ValueError("无效阈值：{!r}".format(value))
    require(math.isfinite(tau) and 0 < tau <= 1, "阈值须在(0,1]内。")
    return tau


def task_key(value):
    text = str(value).strip().replace("\\", "/").rsplit("/", 1)[-1]
    match = re.fullmatch(r"(?:2-)?(\d{8}_\d{6})(?:-\d{8}_\d{6})?(?:\.[A-Za-z0-9]+)?", text)
    require(match is not None, "无法识别任务编号：{!r}".format(value))
    return match.group(1)


def read_csv(path):
    raw = Path(path).read_bytes()
    encodings = ["utf-16", "utf-8-sig", "gb18030"] if raw[:2] in [b"\xff\xfe", b"\xfe\xff"] else ["utf-8-sig", "gb18030", "utf-16"]
    content = None
    for encoding in encodings:
        try:
            content = raw.decode(encoding)
            break
        except UnicodeError:
            pass
    require(content is not None, "CSV编码无法识别：{}".format(path))
    try:
        dialect = csv.Sniffer().sniff(content[:8192], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(content), dialect=dialect)
    headers = [str(h).strip() for h in (reader.fieldnames or [])]
    require(headers and len(headers) == len(set(headers)), "CSV表头缺失或重复：{}".format(path))
    reader.fieldnames = headers
    rows = []
    for line, row in enumerate(reader, 2):
        if not any(str(v or "").strip() for v in row.values()):
            continue
        require(None not in row, "{}第{}行列数多于表头。".format(path, line))
        rows.append({k: str(v or "").strip() for k, v in row.items()})
    require(rows, "CSV没有数据：{}".format(path))
    return rows


def column_number(cell_reference):
    result = 0
    for char in re.match(r"[A-Za-z]+", cell_reference).group(0).upper():
        result = result * 26 + ord(char) - ord("A") + 1
    return result - 1


def read_xlsx_tables(path):
    """标准库读取XLSX：支持共享字符串、内联字符串和数值；不计算Excel公式。"""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in item.findall(".//m:t", NS)) for item in root.findall("m:si", NS)]
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        book = ET.fromstring(archive.read("xl/workbook.xml"))
        tables = []
        for sheet in book.findall("m:sheets/m:sheet", NS):
            target = targets[sheet.attrib["{" + REL_NS + "}id"]]
            member = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
            xml = ET.fromstring(archive.read(member))
            grid, formulas = [], set()
            for row in xml.findall("m:sheetData/m:row", NS):
                values = {}
                for cell in row.findall("m:c", NS):
                    index = column_number(cell.attrib["r"])
                    if cell.find("m:f", NS) is not None:
                        formulas.add((int(row.attrib["r"]), index))
                    kind = cell.attrib.get("t")
                    if kind == "inlineStr":
                        value = "".join(t.text or "" for t in cell.findall("m:is//m:t", NS))
                    else:
                        element = cell.find("m:v", NS)
                        value = element.text if element is not None else ""
                        if kind == "s" and value:
                            value = shared[int(value)]
                    values[index] = value or ""
                grid.append((int(row.attrib["r"]), [values.get(i, "") for i in range(max(values, default=-1) + 1)]))
            tables.append((sheet.attrib["name"], grid, formulas))
    return tables


def read_annotations(path, sheet_name, domain):
    required = list(ANNOTATION_COLUMNS.values()) + ([CONSENSUS_COLUMN] if CONSENSUS_COLUMN else [])
    candidates = []
    for name, grid, formulas in read_xlsx_tables(path):
        if sheet_name and name != sheet_name:
            continue
        for i, (row_number, row) in enumerate(grid):
            headers = [str(v).strip() for v in row]
            if set(required).issubset(headers):
                candidates.append((name, grid, formulas, i, headers))
                break
    require(len(candidates) == 1, "{}应唯一匹配一个含指定表头的工作表，当前匹配{}个。".format(path, len(candidates)))
    name, grid, formulas, header_i, headers = candidates[0]
    for column in required:
        require(headers.count(column) == 1, "{}表头{}重复。".format(path, column))
    positions = {column: headers.index(column) for column in required}
    records = {}
    for row_number, values in grid[header_i + 1:]:
        if not any(str(v).strip() for v in values):
            continue
        def value(column):
            index = positions[column]
            require((row_number, index) not in formulas,
                    "{}工作表{}的第{}行{}含公式，请先另存为值，避免读取过期缓存。".format(path, name, row_number, column))
            return values[index] if index < len(values) else ""
        task = task_key(value(ANNOTATION_COLUMNS["task"]))
        require(task not in records, "{}出现重复任务{}。".format(path, task))
        refs = {key: as_count(value(ANNOTATION_COLUMNS[key]), "{} {}".format(task, key)) for key in ["R1", "R2"]}
        if CONSENSUS_COLUMN:
            refs["Consensus"] = as_count(value(CONSENSUS_COLUMN), "{}共识计数".format(task))
        records[task] = {"task_id": task, "domain": domain, "references": refs,
                         "wide_view_count": as_count(value(ANNOTATION_COLUMNS["wide_view"]), task + "广角检测数")}
    expected = EXPECTED_TASK_COUNTS.get(domain)
    require(expected is None or len(records) == expected,
            "{}任务数为{}，预期{}。如研究范围确已改变，请修改EXPECTED_TASK_COUNTS。".format(domain, len(records), expected))
    return records


def observer_agreement(records, domain):
    pairs = [(r["references"]["R1"], r["references"]["R2"]) for r in records.values()]
    differences = [b-a for a, b in pairs]
    absolute = [abs(d) for d in differences]
    n = len(pairs)
    return {"domain": domain, "task_count": n, "counts_stage": REFERENCE_COUNTS_STAGE,
            "R1_total": sum(a for a,b in pairs), "R2_total": sum(b for a,b in pairs),
            "R1_mean": statistics.mean(a for a,b in pairs), "R2_mean": statistics.mean(b for a,b in pairs),
            "exact_agreement_tasks": sum(d == 0 for d in differences),
            "exact_agreement_pct": 100*sum(d == 0 for d in differences)/n,
            "within_one_count_tasks": sum(d <= 1 for d in absolute),
            "within_one_count_pct": 100*sum(d <= 1 for d in absolute)/n,
            "mean_absolute_difference": statistics.mean(absolute), "max_absolute_difference": max(absolute),
            "mean_signed_difference_R2_minus_R1": statistics.mean(differences),
            "sample_SD_of_difference": statistics.stdev(differences) if n > 1 else None}


def association_rates(counts):
    tp, fp, fn = [counts[key] for key in ["TP", "FP", "FN"]]
    return {"association_precision": ratio(tp, tp+fp), "association_recall": ratio(tp, tp+fn),
            "association_f1": ratio(2*tp, 2*tp+fp+fn),
            "false_merge_rate": ratio(counts["false_merge_groups"], counts["predicted_cross_view_groups"]),
            "false_split_rate": ratio(counts["false_split_individuals"], counts["repeated_true_individuals"])}


def read_sensitivity(path, annotations):
    rows = read_csv(path)
    required = {"task_id", "tau_c", "after_count", *PAIR_COUNT_FIELDS, *DETECTION_FIELDS}
    require(required.issubset(rows[0]), "关联CSV缺少列：{}".format(sorted(required-set(rows[0]))))
    indexed = {}
    for row in rows:
        task, tau = task_key(row["task_id"]), as_tau(row["tau_c"])
        require((task,tau) not in indexed, "重复的任务/阈值：{} / {}".format(task,tau))
        counts = {key: as_count(row[key], "{} {} {}".format(task,tau,key)) for key in PAIR_COUNT_FIELDS+DETECTION_FIELDS+["after_count"]}
        require(counts["raw_detection_count"] == sum(counts[key] for key in DETECTION_FIELDS[1:]), task+"的有效、误检、不确定数之和不等于原始检测数。")
        require(counts["after_count"] <= counts["raw_detection_count"], task+"去重后数量超过原数量。")
        require(counts["false_merge_groups"] <= counts["predicted_cross_view_groups"], task+"错误合并组分母异常。")
        require(counts["false_split_individuals"] <= counts["repeated_true_individuals"], task+"错误拆分个体分母异常。")
        rates = association_rates(counts)
        for key in RATE_FIELDS:
            supplied = row.get(key+"_pct", "")
            if supplied:
                require(rates[key] is not None and abs(float(supplied)-100*rates[key]) < 1e-6,
                        "{} {} 的{}与TP/FP/FN或分母不一致。".format(task,tau,key))
        indexed[(task,tau)] = {"task_id": task, "tau_c": tau, **counts, **rates,
                               "annotation_sha256": row.get("annotation_sha256", "")}
    tasks = {task for task,tau in indexed}
    require(tasks == set(annotations), "牛马标注与关联CSV任务集合不同；缺少={}；多出={}。".format(sorted(set(annotations)-tasks), sorted(tasks-set(annotations))))
    thresholds = sorted({tau for task,tau in indexed})
    require(EXPECTED_THRESHOLDS is None or thresholds == sorted(float(v) for v in EXPECTED_THRESHOLDS),
            "阈值集合与EXPECTED_THRESHOLDS不一致，不能静默漏掉某一档。")
    for task in tasks:
        task_rows = [indexed[(task,tau)] for tau in thresholds if (task,tau) in indexed]
        require(len(task_rows) == len(thresholds), task+"缺少部分阈值结果。")
        for field in DETECTION_FIELDS + ["repeated_true_individuals", "annotation_sha256"]:
            require(len({r[field] for r in task_rows}) == 1, task+"跨阈值的"+field+"变化，不能作为固定输入敏感性分析。")
        require(len({r["TP"]+r["FN"] for r in task_rows}) == 1, task+"跨阈值的真实重复检测对数量变化。")
    return indexed, thresholds


def summarize_association(indexed, thresholds):
    summary = []
    for tau in thresholds:
        rows = [r for (task,t),r in indexed.items() if t == tau]
        totals = {key: sum(r[key] for r in rows) for key in PAIR_COUNT_FIELDS+DETECTION_FIELDS}
        rates = association_rates(totals)
        summary.append({"tau_c": tau, "task_count": len(rows), **totals,
                        "total_after_count": sum(r["after_count"] for r in rows),
                        **{key+"_pct": 100*value if value is not None else None for key,value in rates.items()}})
    return summary


def best_per_task(indexed):
    results = []
    for task in sorted({task for task,tau in indexed}):
        rows = [r for (t,tau),r in indexed.items() if t == task]
        scored = [r for r in rows if r["association_f1"] is not None]
        if not scored:
            results.append({"task_id": task, "status": "F1_not_applicable", "best_tested_thresholds": ""})
            continue
        highest = max(r["association_f1"] for r in scored)
        candidates = [r for r in scored if abs(r["association_f1"]-highest) <= 1e-12]
        minimum_fp = min(r["FP"] for r in candidates)
        candidates = sorted([r for r in candidates if r["FP"] == minimum_fp], key=lambda r:r["tau_c"])
        representative = candidates[0]
        results.append({"task_id": task, "status": "post_hoc_best_F1_then_min_FP" if highest > 0 else "no_correct_links_at_any_tested_threshold",
                        "best_tested_thresholds": ";".join(format(r["tau_c"], ".12g") for r in candidates),
                        "display_representative_tau": representative["tau_c"],
                        "TP": representative["TP"], "FP": representative["FP"], "FN": representative["FN"],
                        **{key+"_pct":100*representative[key] if representative[key] is not None else None for key in RATE_FIELDS}})
    return results


def counting_metrics(records):
    errors = [r["signed_error"] for r in records]
    refs = [r["reference_count"] for r in records]
    return {"task_count": len(records), "reference_total": sum(refs),
            "predicted_total": sum(r["estimated_count"] for r in records),
            "mean_signed_error": statistics.mean(errors),
            "MAE": statistics.mean(abs(e) for e in errors),
            "RMSE": math.sqrt(statistics.mean(e*e for e in errors)),
            "NAE_pct": ratio(100*sum(abs(e) for e in errors), sum(refs)),
            "overestimated_tasks": sum(e > 0 for e in errors),
            "underestimated_tasks": sum(e < 0 for e in errors),
            "exact_count_tasks": sum(e == 0 for e in errors)}


def build_counting_data(waterbirds, grazing, sensitivity, thresholds):
    water_rows = read_csv(WATERBIRD_COUNT_FILE)
    required = {"task_name", "status", "before_count", "after_count"}
    require(required.issubset(water_rows[0]), "水鸟计数CSV缺少必要列。")
    water_counts = {}
    for row in water_rows:
        task = task_key(row["task_name"])
        require(task not in water_counts, "水鸟计数CSV任务重复："+task)
        require(row["status"].lower() == "success", "水鸟任务未成功完成："+task)
        before = as_count(row["before_count"], task+"放大检测总和")
        after = as_count(row["after_count"], task+"去重计数")
        require(after <= before, task+"水鸟去重后数量超过去重前。")
        if row.get("removed_records", ""):
            require(as_count(row["removed_records"], task+"删除数") == before-after, task+"删除数与前后计数不一致。")
        water_counts[task] = (before, after)
    require(set(water_counts) == set(waterbirds), "水鸟人工表与自动计数CSV的任务编号集合不一致。")
    details = []
    def append_predictions(domain, annotations, method, tau, predictions):
        require(set(predictions) == set(annotations), domain+"的"+method+"任务未完整匹配。")
        for task in sorted(annotations):
            record = annotations[task]
            for reference_name, reference in record["references"].items():
                prediction = predictions[task]
                error = prediction-reference
                details.append({"domain": domain, "method": method, "tau_c": tau,
                                "reference": reference_name, "task_id": task,
                                "reference_count": reference, "estimated_count": prediction,
                                "signed_error": error, "absolute_error": abs(error), "squared_error": error*error})
    for domain, annotations in [("Waterbirds",waterbirds),("Grazing animals",grazing)]:
        append_predictions(domain, annotations, "WV-YOLO", None, {t:r["wide_view_count"] for t,r in annotations.items()})
    append_predictions("Waterbirds", waterbirds, "Zoom-in sum", None, {t:v[0] for t,v in water_counts.items()})
    append_predictions("Waterbirds", waterbirds, "Proposed", WATERBIRD_RUN_TAU_C, {t:v[1] for t,v in water_counts.items()})
    append_predictions("Grazing animals", grazing, "Zoom-in sum", None,
                       {t:sensitivity[(t,thresholds[0])]["raw_detection_count"] for t in grazing})
    for tau in thresholds:
        append_predictions("Grazing animals", grazing, "Proposed", tau,
                           {t:sensitivity[(t,tau)]["after_count"] for t in grazing})
    groups = defaultdict(list)
    for row in details:
        groups[(row["domain"],row["method"],row["tau_c"],row["reference"])].append(row)
    metrics = []
    for (domain,method,tau,reference), rows in groups.items():
        metrics.append({"domain":domain,"method":method,"tau_c":tau,"reference":reference, **counting_metrics(rows)})
    return details, metrics


def threshold_comparison(association, counting):
    result = []
    for row in association:
        item = dict(row)
        for record in counting:
            if record["domain"] == "Grazing animals" and record["method"] == "Proposed" and record["tau_c"] == row["tau_c"]:
                for key in ["mean_signed_error","MAE","RMSE","NAE_pct"]:
                    item[key+"_"+record["reference"]] = record[key]
        result.append(item)
    return result


def write_csv(path, records):
    require(records, "没有可写出的记录：{}".format(path))
    fields = []
    for row in records:
        for key in row:
            if key not in fields:
                fields.append(key)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key:("" if value is None else value) for key,value in row.items()} for row in records)


def fmt(value, digits=3):
    return "N/A" if value is None else ("{:."+str(digits)+"f}").format(value)


def create_text_summary(agreement, counting, association):
    lines = ["计数返修统计摘要", "", "一、两列人工计数的一致性"]
    for row in agreement:
        lines.append("{}：{}个任务；完全一致{}/{}（{}%）；平均绝对差{}；最大绝对差{}。".format(
            row["domain"],row["task_count"],row["exact_agreement_tasks"],row["task_count"],
            fmt(row["exact_agreement_pct"],2),fmt(row["mean_absolute_difference"],3),row["max_absolute_difference"]))
    lines.extend(["", "两列分别作为R1和R2参考；未自动平均。仅当文件确有共识列且配置后，才统计Consensus。",
                  "counts_stage="+REFERENCE_COUNTS_STAGE,
                  "若两列是复核后的记录，上述一致性不能写为复核前独立观察者一致性。",
                  "", "二、计数误差：ME=预测减人工参考，正数表示总体高估，负数表示总体低估。"])
    for row in counting:
        if row["domain"]=="Grazing animals" and row["method"]=="Proposed" and row["tau_c"]!=GRAZING_REPORT_TAU_C:
            continue
        lines.append("{} | {} | tau={} | {}：ME={}，MAE={}，RMSE={}，NAE={}%".format(
            row["domain"],row["method"],row["tau_c"] if row["tau_c"] is not None else "未记录/不适用",
            row["reference"],fmt(row["mean_signed_error"]),fmt(row["MAE"]),fmt(row["RMSE"]),fmt(row["NAE_pct"],2)))
    lines.extend(["", "三、牛马关联敏感性：按任务内计数求和，不产生跨任务检测对。"])
    for row in association:
        lines.append("tau={}：TP/FP/FN={}/{}/{}；P/R/F1={}/{}/{}%；FMR/FSR={}/{}%".format(
            row["tau_c"],row["TP"],row["FP"],row["FN"],fmt(row["association_precision_pct"],2),
            fmt(row["association_recall_pct"],2),fmt(row["association_f1_pct"],2),fmt(row["false_merge_rate_pct"],2),fmt(row["false_split_rate_pct"],2)))
    best = max((r for r in association if r["association_f1_pct"] is not None),key=lambda r:r["association_f1_pct"],default=None)
    if best:
        lines.append("已测试网格中总体F1最高：tau={}，F1={}%；这是当前数据上的探索结果，不等同于独立验证的通用最优阈值。".format(best["tau_c"],fmt(best["association_f1_pct"],2)))
    lines.extend(["", "四、论文使用说明", "1. 观察者计数与算法误差按任务编号匹配，人与其他场景未纳入本次分析。",
                  "2. 无法确认两列是复核前还是复核后，仅凭数值不能证明盲法、独立性或共识已完成。",
                  "3. 没有统一共识时可并列报告相对R1/R2的误差，不要把两列平均后称为人工真值。",
                  "4. 关联指标来自固定原始检测；误检和不确定检测不进入身份关联指标，但仍保留在自动计数结果中。",
                  "5. false_merge_rate的分母是有效检测构成的预测跨图组；false_split_rate的分母是真实跨图重复个体。",
                  "6. mean_signed_error不是mean_squared_error，不要混用MSE缩写。",
                  "7. 分母为0的关联指标或NAE保持空白/N/A，不自动改成0或100%。",
                  "8. best_threshold_per_task.csv是使用人工身份事后筛选的结果，只作阈值适配分析。",
                  "9. 水鸟仅有一次运行的计数CSV，没有水鸟关联标注或阈值扫描，不能声称完成水鸟关联敏感性实验。"])
    if WATERBIRD_RUN_TAU_C is None:
        lines.append("10. 水鸟CSV未记载去重阈值；WATERBIRD_RUN_TAU_C仍为None，请核实当次运行配置后再写入论文。")
    return "\n".join(lines)+"\n"


def main():
    require(REFERENCE_COUNTS_STAGE in {"unspecified","independent_before_review","after_review_retained_counts"}, "REFERENCE_COUNTS_STAGE设置无效。")
    if WATERBIRD_RUN_TAU_C is not None:
        as_tau(WATERBIRD_RUN_TAU_C)
    inputs = [WATERBIRD_ANNOTATION_FILE,GRAZING_ANNOTATION_FILE,WATERBIRD_COUNT_FILE,GRAZING_SENSITIVITY_FILE]
    for path in inputs:
        require(Path(path).is_file(), "找不到输入文件：{}".format(path))
    water = read_annotations(WATERBIRD_ANNOTATION_FILE,WATERBIRD_SHEET,"Waterbirds")
    grazing = read_annotations(GRAZING_ANNOTATION_FILE,GRAZING_SHEET,"Grazing animals")
    indexed, thresholds = read_sensitivity(GRAZING_SENSITIVITY_FILE,grazing)
    if GRAZING_REPORT_TAU_C is not None:
        require(as_tau(GRAZING_REPORT_TAU_C) in thresholds, "展示阈值不在已有扫描网格中。")
    agreement = [observer_agreement(water,"Waterbirds"),observer_agreement(grazing,"Grazing animals")]
    association = summarize_association(indexed,thresholds)
    details, counting = build_counting_data(water,grazing,indexed,thresholds)
    best = best_per_task(indexed)
    output = Path(OUTPUT_PARENT)/datetime.now().strftime("analysis_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True,exist_ok=False)
    write_csv(output/"observer_agreement.csv",agreement)
    write_csv(output/"per_task_counting_errors.csv",details)
    write_csv(output/"counting_metrics_all.csv",counting)
    write_csv(output/"association_sensitivity_summary.csv",association)
    write_csv(output/"best_threshold_per_task.csv",best)
    write_csv(output/"threshold_counting_and_association.csv",threshold_comparison(association,counting))
    (output/"summary_for_revision.txt").write_text(create_text_summary(agreement,counting,association),encoding="utf-8")
    metadata = {"input_files":[{"path":str(Path(path).resolve()),"sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest()} for path in inputs],
                "reference_counts_stage":REFERENCE_COUNTS_STAGE,"consensus_column":CONSENSUS_COLUMN,
                "grazing_report_tau_c":GRAZING_REPORT_TAU_C,"waterbird_run_tau_c":WATERBIRD_RUN_TAU_C,
                "task_counts":{"Waterbirds":len(water),"Grazing animals":len(grazing)},
                "thresholds":thresholds,"association_aggregation":"micro, within-task cross-image pairs only"}
    (output/"analysis_config.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    print(create_text_summary(agreement,counting,association))
    print("统计完成。输入文件未修改；结果目录：",output)
    return output


if __name__ == "__main__":
    main()
