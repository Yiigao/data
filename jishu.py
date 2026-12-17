
# -*- coding: utf-8 -*-
"""
XML 标注目标数量统计

功能：
1. 自动遍历 save 目录下的所有任务文件夹
2. 读取每张图片对应的 XML 标注文件
3. 统计每张图片各类别目标数量及总数量
4. 按任务编号汇总目标数量
5. 输出 Excel 文件，包含图片统计、任务汇总、异常记录三个工作表

适用于 LabelImg / Pascal VOC XML 格式
"""

import os
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


# ==================================================
# 配置区域
# ==================================================

ROOT_DIR = Path(
    r"C:\Users\gaoyi\Desktop\计数数据\标注数据\牛马\save"
)

OUTPUT_FILE = ROOT_DIR / "目标数量统计.xlsx"


# ==================================================
# XML 解析
# ==================================================

def get_text(element, tag, default=""):
    """安全读取 XML 标签内容"""
    node = element.find(tag)
    if node is None or node.text is None:
        return default
    return node.text.strip()


def parse_xml(xml_path):
    """
    读取单个 XML 文件

    返回：
        image_name: 图片名称
        class_counts: 各类别目标数量
        total: 目标总数
    """

    tree = ET.parse(xml_path)
    root = tree.getroot()

    image_name = get_text(
        root, "filename", xml_path.stem + ".jpg"
    )

    objects = root.findall(".//object")

    class_counts = Counter()

    for obj in objects:
        class_name = get_text(obj, "name", "未命名")
        class_counts[class_name] += 1

    total = sum(class_counts.values())

    return image_name, class_counts, total


# ==================================================
# Excel 格式设置
# ==================================================

def format_sheet(ws):
    """设置 Excel 表格格式"""

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.font = Font(
            name="微软雅黑",
            bold=True,
            color="FFFFFF"
        )
        cell.fill = PatternFill(
            "solid", fgColor="4472C4"
        )
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center"
        )

    ws.row_dimensions[1].height = 24

    for col in ws.columns:
        max_length = 0
        col_letter = get_column_letter(col[0].column)

        for cell in col:
            if cell.value is not None:
                max_length = max(
                    max_length,
                    len(str(cell.value))
                )

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

        ws.column_dimensions[col_letter].width = min(
            max(max_length + 4, 14), 45
        )


# ==================================================
# 主程序
# ==================================================

def main():

    if not ROOT_DIR.exists():
        print(f"目录不存在：{ROOT_DIR}")
        return

    xml_files = sorted(ROOT_DIR.rglob("*.xml"))

    if not xml_files:
        print("没有找到 XML 标注文件！")
        return

    print(f"共发现 {len(xml_files)} 个 XML 文件")
    print("开始统计...\n")

    image_records = []
    task_records = defaultdict(Counter)
    errors = []

    all_classes = set()

    for index, xml_path in enumerate(xml_files, 1):

        try:
            image_name, class_counts, total = parse_xml(
                xml_path
            )

            # 优先使用 XML 中的 folder 作为任务编号
            tree = ET.parse(xml_path)
            root = tree.getroot()

            task_id = get_text(
                root, "folder", xml_path.parent.name
            )

            if not task_id:
                task_id = xml_path.parent.name

            # 图片级记录
            record = {
                "任务编号": task_id,
                "图片名称": image_name,
                "XML文件": xml_path.name,
            }

            record.update(class_counts)
            record["目标总数"] = total

            image_records.append(record)

            # 任务级累计
            task_records[task_id].update(class_counts)
            task_records[task_id]["目标总数"] += total
            task_records[task_id]["图片数量"] += 1

            all_classes.update(class_counts.keys())

            print(
                f"[{index}/{len(xml_files)}] "
                f"{task_id} | {image_name} | "
                f"目标数量：{total}"
            )

        except Exception as e:
            errors.append({
                "XML文件": str(xml_path),
                "异常原因": str(e)
            })

            print(f"[异常] {xml_path.name}: {e}")

    # ==================================================
    # 创建 Excel
    # ==================================================

    wb = Workbook()

    # ---------- Sheet 1：图片级统计 ----------

    ws1 = wb.active
    ws1.title = "图片统计"

    classes = sorted(all_classes)

    headers = [
        "任务编号",
        "图片名称",
        "XML文件"
    ] + classes + ["目标总数"]

    ws1.append(headers)

    for record in image_records:

        row = [
            record["任务编号"],
            record["图片名称"],
            record["XML文件"]
        ]

        for cls in classes:
            row.append(record.get(cls, 0))

        row.append(record["目标总数"])

        ws1.append(row)

    format_sheet(ws1)

    # ---------- Sheet 2：任务级汇总 ----------

    ws2 = wb.create_sheet("任务汇总")

    headers = [
        "任务编号",
        "图片数量"
    ] + classes + ["目标总数"]

    ws2.append(headers)

    for task_id in sorted(task_records):

        counter = task_records[task_id]

        row = [
            task_id,
            counter["图片数量"]
        ]

        for cls in classes:
            row.append(counter[cls])

        row.append(counter["目标总数"])

        ws2.append(row)

    # 最后一行增加全部任务总计
    if task_records:

        total_row = ["全部任务", sum(
            c["图片数量"] for c in task_records.values()
        )]

        for cls in classes:
            total_row.append(sum(
                c[cls] for c in task_records.values()
            ))

        total_row.append(sum(
            c["目标总数"] for c in task_records.values()
        ))

        ws2.append(total_row)

        for cell in ws2[ws2.max_row]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill(
                "solid", fgColor="D9EAF7"
            )

    format_sheet(ws2)

    # ---------- Sheet 3：异常记录 ----------

    ws3 = wb.create_sheet("异常记录")

    ws3.append(["XML文件", "异常原因"])

    for error in errors:
        ws3.append([
            error["XML文件"],
            error["异常原因"]
        ])

    format_sheet(ws3)

    # ==================================================
    # 保存结果
    # ==================================================

    wb.save(OUTPUT_FILE)

    print("\n" + "=" * 55)
    print("统计完成！")
    print(f"XML 文件总数：{len(xml_files)}")
    print(f"成功解析：{len(image_records)}")
    print(f"解析失败：{len(errors)}")
    print(f"任务数量：{len(task_records)}")

    print(
        f"全部图片目标总数："
        f"{sum(r['目标总数'] for r in image_records)}"
    )

    print(f"\nExcel 保存位置：{OUTPUT_FILE}")
    print("=" * 55)


if __name__ == "__main__":
    main()
