#!/usr/bin/env python3
"""
创建识别分类数据集：从检测数据集的 XML 标注中裁剪单字符图片。
输入：data/images/det/train/ 和 data/images/det/val/ 中的图片+XML
      （det 的 val 是检测模型的验证集，但裁剪出的字符全部作为识别训练数据）
输出：data/images/rec/train/{ord(ch)}/
      （rec/val 由后续 split_val.py 从 rec/train 中划分）

注意：det/train 和 det/val 的图片都会被裁剪，字符图片统一放入 rec/train/，
      因为这是识别模型的分类数据，与检测模型的 train/val 划分无关。
"""

import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import xml.etree.ElementTree as ET
from tqdm import tqdm
import unicodedata

# 自动检测项目根目录（code/scripts/ → project/）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

IMAGE_TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "images", "det", "train")
IMAGE_VAL_DIR = os.path.join(PROJECT_ROOT, "data", "images", "det", "val")
OUT_TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "images", "rec", "train")
# 裁剪日志统一输出
ERROR_LOG_TRAIN = os.path.join(PROJECT_ROOT, "code", "error_log_train_cls.json")
ERROR_LOG_VAL = os.path.join(PROJECT_ROOT, "code", "error_log_val_cls.json")


def get_class_id(ch):
    """获取字符对应的类文件夹名：直接使用Unicode码点数字。"""
    return str(ord(ch))


def _is_displayable_char(ch):
    """检查字符是否为有效的可显示 Unicode 字符（排除控制符、格式符等）"""
    if len(ch) != 1:
        return False
    cat = unicodedata.category(ch)
    if cat in ('Cc', 'Cf'):
        return False
    if ord(ch) == 0x25A1:   # □ 白色方框，非有效文字
        return False
    return True


def get_real_image_info(img_path):
    try:
        with Image.open(img_path) as img:
            return img.size
    except Exception as e:
        print(f"  无法读取图片 {img_path}: {e}")
        return None


def parse_position_and_rect(pos_str):
    if not pos_str:
        return None
    pos_str = pos_str.strip()
    if ';' in pos_str:
        parts = pos_str.split(';')
        points = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            xy = p.split(',')
            if len(xy) >= 2:
                try:
                    points.append((float(xy[0]), float(xy[1])))
                except ValueError:
                    continue
        if not points:
            return None
        unique_points = list(dict.fromkeys(points))
        xs = [pt[0] for pt in unique_points]
        ys = [pt[1] for pt in unique_points]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
    else:
        coords = pos_str.split(',')
        coords = [c.strip() for c in coords if c.strip()]
        if len(coords) < 4:
            return None
        try:
            x1 = float(coords[0])
            y1 = float(coords[1])
            x2 = float(coords[2])
            y2 = float(coords[3])
        except ValueError:
            return None
        xmin, xmax = min(x1, x2), max(x1, x2)
        ymin, ymax = min(y1, y2), max(y1, y2)
    if xmin == xmax:
        xmax += 1.0
    if ymin == ymax:
        ymax += 1.0
    return (xmin, ymin, xmax - xmin, ymax - ymin)


def rotate_image(img, rotation):
    if rotation is None or rotation == '' or int(rotation) == 0:
        return img
    angle = int(rotation)
    return img.rotate(-angle, expand=True, resample=3)


def process_single_image(img_file, image_dir, out_dir, subset_name):
    """处理单个图像文件，返回（成功数，失败数，错误信息）"""
    img_path = os.path.join(image_dir, img_file)
    base_name = os.path.splitext(img_file)[0]
    xml_file = os.path.join(image_dir, base_name + ".xml")

    success_count = 0
    failure_reasons = {}
    errors = []

    if not os.path.exists(xml_file):
        errors.append(f"缺少同名 XML")
        return success_count, failure_reasons, errors

    img_size = get_real_image_info(img_path)
    if img_size is None:
        errors.append(f"无法读取图片尺寸")
        return success_count, failure_reasons, errors
    real_w, real_h = img_size

    try:
        with open(xml_file, 'r', encoding='utf-16') as f:
            xml_content = f.read()
    except:
        try:
            with open(xml_file, 'r', encoding='utf-8') as f:
                xml_content = f.read()
        except Exception as e:
            errors.append(f"XML 文件读取失败: {e}")
            return success_count, failure_reasons, errors

    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as e:
        errors.append(f"XML 解析失败: {e}")
        return success_count, failure_reasons, errors

    char_elements = root.findall('.//char')
    char_elements_sorted = sorted(char_elements, key=lambda c: int(c.get('id', '0')))

    try:
        pil_image = Image.open(img_path).convert('RGB')
    except Exception as e:
        errors.append(f"无法打开图片: {e}")
        return success_count, failure_reasons, errors

    for char_elem in char_elements_sorted:
        char_id = char_elem.get('id', '0')
        pos_str = char_elem.get('position', '')
        rotation = char_elem.get('rotation', None)
        text_content = char_elem.text.strip() if char_elem.text else ''

        label_char = None
        if text_content and len(text_content) == 1 and _is_displayable_char(text_content):
            label_char = text_content
        if not label_char:
            continue

        rect = parse_position_and_rect(pos_str)
        if rect is None:
            failure_reasons[f"char_{char_id}_invalid_rect"] = failure_reasons.get(f"char_{char_id}_invalid_rect", 0) + 1
            continue

        x, y, w, h = rect
        x = max(0, min(x, real_w))
        y = max(0, min(y, real_h))
        xmax_crop = max(0, min(x + w, real_w))
        ymax_crop = max(0, min(y + h, real_h))

        if x >= xmax_crop or y >= ymax_crop:
            failure_reasons[f"char_{char_id}_zero_area"] = failure_reasons.get(f"char_{char_id}_zero_area", 0) + 1
            continue

        # 有效截图：如果边长小于11像素，以中心点为基准向外扩展到11像素
        w_crop = xmax_crop - x
        h_crop = ymax_crop - y
        if w_crop < 11:
            cx = (x + xmax_crop) / 2.0
            x = max(0.0, cx - 5.5)
            xmax_crop = min(float(real_w), cx + 5.5)
        if h_crop < 11:
            cy = (y + ymax_crop) / 2.0
            y = max(0.0, cy - 5.5)
            ymax_crop = min(float(real_h), cy + 5.5)

        try:
            crop_img = pil_image.crop((int(x), int(y), int(xmax_crop), int(ymax_crop)))
        except Exception as e:
            failure_reasons[f"char_{char_id}_crop_failed"] = failure_reasons.get(f"char_{char_id}_crop_failed", 0) + 1
            continue

        if rotation and int(rotation) != 0:
            crop_img = rotate_image(crop_img, rotation)

        class_id = get_class_id(label_char)
        if class_id is None:
            failure_reasons[f"char_{char_id}_no_class_id"] = failure_reasons.get(f"char_{char_id}_no_class_id", 0) + 1
            continue

        class_dir = os.path.join(out_dir, class_id)
        os.makedirs(class_dir, exist_ok=True)

        out_filename = f"{base_name}_{char_id}.png"
        out_path = os.path.join(class_dir, out_filename)

        try:
            crop_img.save(out_path, "PNG")
        except Exception as e:
            failure_reasons[f"char_{char_id}_save_failed"] = failure_reasons.get(f"char_{char_id}_save_failed", 0) + 1
            continue

        success_count += 1

    pil_image.close()
    return success_count, failure_reasons, errors


def process_image_subset(image_dir, out_dir, subset_name, error_log_path=None):
    """并行处理图像子集"""
    all_files = os.listdir(image_dir)
    img_files = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
    # 仅处理图片名包含 "ZHJWD" 的图片
    img_files = [f for f in img_files if "ZHJWD" in f]
    print(f"处理 {subset_name} 子集: {len(img_files)} 张图片（仅含 ZHJWD）")

    if error_log_path is None:
        if subset_name == "train":
            error_log_path = ERROR_LOG_TRAIN
        else:
            error_log_path = ERROR_LOG_VAL

    total_success = 0
    total_failures = 0
    file_results = []
    failure_summary = {}

    max_workers = os.cpu_count() or 4
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {executor.submit(process_single_image, img_file, image_dir, out_dir, subset_name): img_file for img_file in img_files}

        with tqdm(total=len(img_files), desc=f"处理 {subset_name} 图片", unit="张") as pbar:
            for future in as_completed(future_to_file):
                img_file = future_to_file[future]
                try:
                    success_count, failure_reasons, errors = future.result()
                except Exception as e:
                    errors = [f"处理异常: {e}"]
                    success_count = 0
                    failure_reasons = {"unhandled_exception": 1}

                file_result = {
                    "file": img_file,
                    "success": success_count,
                    "failures": sum(failure_reasons.values()),
                    "errors": errors,
                    "failure_reasons": failure_reasons
                }
                file_results.append(file_result)

                total_success += success_count
                total_failures += sum(failure_reasons.values())

                for reason, count in failure_reasons.items():
                    failure_summary[reason] = failure_summary.get(reason, 0) + count

                pbar.update(1)

    print(f"\n{subset_name} 子集处理完成！")
    print(f"总图片数: {len(img_files)}")
    print(f"成功裁剪字符数: {total_success}")
    print(f"失败字符数: {total_failures}")

    if total_failures > 0:
        print("\n失败原因统计:")
        for reason, count in sorted(failure_summary.items(), key=lambda x: x[1], reverse=True):
            print(f"  {reason}: {count} 次")

    error_log_data = {
        "subset": subset_name,
        "total_images": len(img_files),
        "total_success_chars": total_success,
        "total_failed_chars": total_failures,
        "failure_summary": failure_summary,
        "file_results": file_results,
        "failed_files": [fr for fr in file_results if fr["success"] == 0 and (fr["errors"] or fr["failures"] > 0)]
    }
    with open(error_log_path, "w", encoding="utf-8") as f:
        json.dump(error_log_data, f, ensure_ascii=False, indent=2)
    print(f"{subset_name} 错误日志已保存至 {error_log_path}")

    return file_results


# ---------- 主流程 ----------
if __name__ == "__main__":
    # det/train 和 det/val 的字符全部裁剪到 rec/train 中
    # rec/val 由后续 split_val.py 统一从 rec/train 划分
    print("注意：det/train 和 det/val 的裁剪字符都输出到 rec/train/")
    print("     rec/val 由后续 split_val.py 统一划分（5%）\n")
    
    if os.path.exists(IMAGE_TRAIN_DIR):
        process_image_subset(IMAGE_TRAIN_DIR, OUT_TRAIN_DIR, "det_train", ERROR_LOG_TRAIN)
    else:
        print(f"[跳过] det/train 目录不存在: {IMAGE_TRAIN_DIR}")
    
    if os.path.exists(IMAGE_VAL_DIR):
        process_image_subset(IMAGE_VAL_DIR, OUT_TRAIN_DIR, "det_val", ERROR_LOG_VAL)
    else:
        print(f"[跳过] det/val 目录不存在: {IMAGE_VAL_DIR}")
