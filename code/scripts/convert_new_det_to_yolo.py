"""
将殷契文渊甲骨文字检测数据集（new_det）中的图片和 JSON 标注转换为 YOLO 检测格式，
复制到 data/images/det/train 和 data/labels/det/train。

数据准备步骤：
  1. 从殷契文渊（Yin Qi Wen Yuan）下载甲骨文字检测数据集
  2. 将下载的文件夹重命名为 new_det
  3. 原始数据集可能分 train/val 子文件夹，需将二者合并：
     - 所有图片（JPG）放入 new_det/img/
     - 所有 JSON 标注放入 new_det/label/
  4. 将整个 new_det/ 文件夹放入 private_data/ 目录下
  5. 最终结构：private_data/new_det/img/*.jpg + private_data/new_det/label/*.json

筛选条件：
  - 图片最长边 > 800 像素
  - label 中所有标注的校验位（第5位）必须全部为 1.0（甲骨字）

JSON 格式示例: {"img_name": "w01906", "ann": [[x1, y1, x2, y2, flag], ...]}
YOLO 格式: class_id x_center y_center width height (归一化 0-1), class_id = 0
"""

import json
import os
import shutil
import sys
import threading
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# 解决 Windows 控制台 GBK 编码问题
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 自动检测项目根目录（code/scripts/ → project/）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 路径配置
# 殷契文渊数据按要求整理后的目录结构：
#   private_data/new_det/img/   ← 所有 JPG 图片（原始 train + val 合并）
#   private_data/new_det/label/ ← 所有 JSON 标注（原始 train + val 合并）
SRC_IMG_DIR = PROJECT_ROOT / "private_data" / "new_det" / "img"       # 外部图片目录
SRC_LABEL_DIR = PROJECT_ROOT / "private_data" / "new_det" / "label"   # 外部 JSON 标注目录

# 如果图片和标注在同一目录，改为：
# SRC_IMG_DIR = PROJECT_ROOT / "private_data" / "samples"
# SRC_LABEL_DIR = PROJECT_ROOT / "private_data" / "samples"
DST_IMG_DIR = PROJECT_ROOT / "data" / "images" / "det" / "train"     # 目标图片目录
DST_LABEL_DIR = PROJECT_ROOT / "data" / "labels" / "det" / "train"   # 目标标签目录

# YOLO class_id（单类别）
CLASS_ID = 0
MIN_LONGEST_SIDE = 800  # 图片最长边最小像素值

# 确保目标目录存在
os.makedirs(DST_IMG_DIR, exist_ok=True)
os.makedirs(DST_LABEL_DIR, exist_ok=True)

# 统计
stats = {
    "total_json": 0,
    "no_image": 0,
    "too_small": 0,
    "not_all_oracle": 0,
    "no_valid_bbox": 0,
    "success": 0,
}

# 支持的图片扩展名
IMG_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]

stats_lock = threading.Lock()
skipped_details = []
skipped_details_lock = threading.Lock()


def process_single_json(json_fname: str) -> dict:
    """处理单个 JSON 标注文件，返回结果字典。"""
    json_path = SRC_LABEL_DIR / json_fname

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return {"status": "json_error", "fname": json_fname, "reason": str(e)}

    img_name = data.get("img_name", "")
    annotations = data.get("ann", [])

    if not img_name or not annotations:
        return {"status": "empty", "fname": json_fname, "reason": "img_name 或 ann 为空"}

    # 筛选条件 2: 校验位全为 1.0（甲骨字）
    all_oracle = all(len(ann) >= 5 and ann[4] == 1.0 for ann in annotations)
    if not all_oracle:
        non_oracle_count = sum(1 for ann in annotations if len(ann) < 5 or ann[4] != 1.0)
        return {
            "status": "not_all_oracle",
            "fname": json_fname,
            "reason": f"{non_oracle_count}/{len(annotations)} 个标注非甲骨字"
        }

    # 查找对应图片
    img_path = None
    for ext in IMG_EXTENSIONS:
        candidate = SRC_IMG_DIR / (img_name + ext)
        if candidate.exists():
            img_path = candidate
            break
        candidate_upper = SRC_IMG_DIR / (img_name + ext.upper())
        if candidate_upper.exists():
            img_path = candidate_upper
            break

    if img_path is None:
        return {"status": "no_image", "fname": json_fname, "reason": f"找不到对应图片 {img_name}"}

    # 筛选条件 1: 最长边 > 800 像素
    try:
        with Image.open(img_path) as img:
            img_w, img_h = img.size
    except Exception as e:
        return {"status": "img_read_error", "fname": json_fname, "reason": f"无法读取图片 {img_path.name}: {e}"}

    longest_side = max(img_w, img_h)
    if longest_side <= MIN_LONGEST_SIDE:
        return {
            "status": "too_small",
            "fname": json_fname,
            "reason": f"最长边={longest_side}px ≤ {MIN_LONGEST_SIDE}px"
        }

    # 转换标注为 YOLO 格式
    yolo_lines = []
    for ann in annotations:
        x1, y1, x2, y2, flag = ann

        w = x2 - x1
        h = y2 - y1

        if w <= 0 or h <= 0:
            continue

        x_center = (x1 + x2) / 2.0 / img_w
        y_center = (y1 + y2) / 2.0 / img_h
        norm_w = w / img_w
        norm_h = h / img_h

        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))

        yolo_lines.append(f"{CLASS_ID} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

    if not yolo_lines:
        return {"status": "no_valid_bbox", "fname": json_fname, "reason": "过滤后无有效检测框"}

    # 复制图片到目标目录
    dst_img_path = DST_IMG_DIR / img_path.name
    try:
        shutil.copy2(img_path, dst_img_path)
    except Exception as e:
        return {"status": "copy_error", "fname": json_fname, "reason": f"复制图片失败 {img_path.name}: {e}"}

    # 写入 YOLO 标签文件（不同图片写入不同文件，线程安全）
    dst_label_path = DST_LABEL_DIR / (img_name + ".txt")
    try:
        with open(dst_label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))
    except Exception as e:
        return {"status": "write_error", "fname": json_fname, "reason": f"写入标签失败 {img_name}.txt: {e}"}

    return {"status": "success", "fname": json_fname}

print("=" * 60)
print("开始处理 new_det → YOLO 检测格式转换")
print(f"项目根目录: {PROJECT_ROOT}")
print(f"源图片目录: {SRC_IMG_DIR}")
print(f"源标注目录: {SRC_LABEL_DIR}")
print(f"目标图片目录: {DST_IMG_DIR}")
print(f"目标标签目录: {DST_LABEL_DIR}")
print(f"筛选条件: 最长边 > {MIN_LONGEST_SIDE}px, 全部为甲骨字(flag=1.0)")
print("=" * 60)

# 获取所有 JSON 文件
if not SRC_LABEL_DIR.exists():
    print(f"[警告] 源标注目录不存在: {SRC_LABEL_DIR}")
    print("请将外部数据放在 private_data/ 目录下后重试。")
    sys.exit(0)

json_files = sorted([f for f in os.listdir(SRC_LABEL_DIR) if f.lower().endswith(".json")])
print(f"找到 {len(json_files)} 个 JSON 标注文件\n")

stats["total_json"] = len(json_files)

# 多线程并行处理
max_workers = os.cpu_count() or 4
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    future_to_fname = {
        executor.submit(process_single_json, fname): fname
        for fname in json_files
    }

    with tqdm(total=len(json_files), desc="转换 JSON → YOLO", unit="个") as pbar:
        for future in as_completed(future_to_fname):
            fname = future_to_fname[future]
            try:
                result = future.result()
            except Exception as e:
                with stats_lock:
                    stats["no_valid_bbox"] += 1
                with skipped_details_lock:
                    skipped_details.append(f"{fname}: 处理异常 {e}")
                pbar.update(1)
                continue

            status = result["status"]
            with stats_lock:
                if status == "success":
                    stats["success"] += 1
                elif status == "no_image":
                    stats["no_image"] += 1
                elif status == "too_small":
                    stats["too_small"] += 1
                elif status == "not_all_oracle":
                    stats["not_all_oracle"] += 1
                elif status == "no_valid_bbox":
                    stats["no_valid_bbox"] += 1
                else:
                    # json_error, empty, img_read_error, copy_error, write_error
                    stats["no_valid_bbox"] += 1

            if status != "success" and "reason" in result:
                with skipped_details_lock:
                    skipped_details.append(f"{fname}: {result['reason']}")

            pbar.update(1)
            pbar.set_postfix_str(f"成功: {stats['success']}")

# 输出汇总
print("\n" + "=" * 60)
print("处理完成！汇总：")
print(f"  JSON 文件总数:          {stats['total_json']}")
print(f"  成功处理:               {stats['success']}")
print(f"  跳过 - 找不到图片:      {stats['no_image']}")
print(f"  跳过 - 图片太小(≤800):  {stats['too_small']}")
print(f"  跳过 - 含非甲骨字标注:  {stats['not_all_oracle']}")
print(f"  跳过 - 无有效检测框:    {stats['no_valid_bbox']}")
print(f"  跳过总数:               {stats['no_image'] + stats['too_small'] + stats['not_all_oracle'] + stats['no_valid_bbox']}")
print("=" * 60)

if skipped_details:
    print(f"\n跳过详情（前 30 条，共 {len(skipped_details)} 条）:")
    for detail in skipped_details[:30]:
        print(f"  - {detail}")
    if len(skipped_details) > 30:
        print(f"  ... 还有 {len(skipped_details) - 30} 条")
