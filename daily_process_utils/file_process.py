# -*- coding: utf-8 -*-
"""
按文件名开头的时间戳归类文件。

例如：
20260621_105835-20260621_105835.jpg
20260621_105835-20260621_105835boxs.jpg

移动到：
原目录/20260621_105835/

仅处理指定目录中的文件，不递归处理子文件夹。
如果目标文件已存在，则跳过，避免覆盖。
"""

import re
import shutil
from pathlib import Path


# =========================
# 配置区：修改为实际文件夹路径
# =========================
SOURCE_DIR = Path(
    r"C:\Users\gaoyi\Desktop\计数数据\原始数据\人\save"
)

# 匹配文件名开头的时间戳，例如 20260621_105835
# TIMESTAMP_PATTERN = re.compile(r"^(\d{8}_\d{6})")
# 同时兼容普通文件名和带有“2-”前缀的文件名
TIMESTAMP_PATTERN = re.compile(r"^(?:2-)?(\d{8}_\d{6})")


def main():
    if not SOURCE_DIR.is_dir():
        print(f"目录不存在，请检查 SOURCE_DIR：\n{SOURCE_DIR}")
        return

    moved_count = 0
    skipped_count = 0
    failed_count = 0
    grouped_folders = set()

    # 先获取当前目录的文件列表，避免新建文件夹影响遍历
    files = sorted(
        (path for path in SOURCE_DIR.iterdir() if path.is_file()),
        key=lambda path: path.name,
    )

    for source_file in files:
        match = TIMESTAMP_PATTERN.match(source_file.name)

        if match is None:
            print(f"[跳过] 文件名不符合格式：{source_file.name}")
            skipped_count += 1
            continue

        folder_name = match.group(1)
        target_dir = SOURCE_DIR / folder_name
        target_file = target_dir / source_file.name

        try:
            target_dir.mkdir(exist_ok=True)

            if target_file.exists():
                print(f"[跳过] 目标文件已存在：{target_file}")
                skipped_count += 1
                continue

            shutil.move(str(source_file), str(target_file))

            moved_count += 1
            grouped_folders.add(folder_name)
            print(f"[成功] {source_file.name} → {folder_name}")

        except OSError as exc:
            failed_count += 1
            print(f"[失败] {source_file.name}：{exc}")

    print("\n处理完成")
    print(f"成功移动：{moved_count} 个文件")
    print(f"归入文件夹：{len(grouped_folders)} 个")
    print(f"跳过：{skipped_count} 个文件")
    print(f"失败：{failed_count} 个文件")


if __name__ == "__main__":
    main()