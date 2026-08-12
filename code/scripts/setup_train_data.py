#!/usr/bin/env python3
"""
将比赛官方数据从 data/train/ 复制到 YOLO 标准目录结构中。
- 初始数据位置：data/train/（比赛官方放入的原始训练图片+XML标注）
- 目标位置：data/images/det/train/（YOLO 检测训练图片目录）
- 复制完成后保留 data/train/ 作为备份

此脚本应在 train.sh 流程第一步执行。
"""

import os
import shutil
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# 自动检测项目根目录（code/scripts/ → project/）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

SRC_DIR = PROJECT_ROOT / "data" / "train"                        # 比赛官方原始数据
DST_DIR = PROJECT_ROOT / "data" / "images" / "det" / "train"     # YOLO 检测训练图片


def main():
    if not SRC_DIR.exists():
        print(f"[跳过] 源目录 {SRC_DIR} 不存在，无需处理。")
        return

    print("=" * 60)
    print("数据复制：data/train/ → data/images/det/train/")
    print(f"  源目录: {SRC_DIR}")
    print(f"  目标目录: {DST_DIR}")
    print("=" * 60)

    # 确保目标目录存在
    os.makedirs(DST_DIR, exist_ok=True)

    # 收集所有需要复制的文件
    files_to_copy = []
    for filename in os.listdir(SRC_DIR):
        src_path = SRC_DIR / filename
        if src_path.is_file():
            files_to_copy.append((src_path, filename))

    if not files_to_copy:
        print("没有找到文件。")
    else:
        print(f"找到 {len(files_to_copy)} 个文件，开始并行复制...")

        copy_count = 0
        error_count = 0

        # 定义复制任务函数
        def copy_file(src_path, filename):
            dst_path = DST_DIR / filename
            shutil.copy2(str(src_path), str(dst_path))  # copy2 自动覆盖同名文件
            return filename

        # 使用线程池并行复制（I/O密集型任务）
        max_workers = os.cpu_count() or 4
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            futures = {
                executor.submit(copy_file, src_path, filename): filename
                for src_path, filename in files_to_copy
            }
            # 使用 tqdm 显示进度
            pbar = tqdm(as_completed(futures), total=len(files_to_copy), desc="复制进度", unit="文件")
            for future in pbar:
                filename = futures[future]
                try:
                    future.result()
                    copy_count += 1
                except Exception as e:
                    error_count += 1
                    pbar.write(f"复制失败 {filename}: {e}")

                pbar.set_postfix_str(f"已复制: {copy_count}")

        print(f"\n全部完成！复制: {copy_count} 个，失败: {error_count} 个")

    print("原目录已保留作为备份。")
    print("=" * 60)


if __name__ == "__main__":
    main()
