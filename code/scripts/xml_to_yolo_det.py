#!/usr/bin/env python3
"""
Convert XML annotation files for ancient Chinese characters to YOLO detection format.
Input: XML files in data/images/det/train/ and data/images/det/val/ (paired with PNG images)
Output: YOLO detection format .txt files in data/labels/det/train/ and data/labels/det/val/
Format: <class_id> <x_center> <y_center> <width> <height> (normalized 0-1)
Class ID: 0 (single class 'ancient_text')
Supports both rectangle ("x1,y1,x2,y2") and polygon ("x1,y1;x2,y2;...") position formats from XML.
"""

import os
import sys
import xml.etree.ElementTree as ET
import re
from typing import Tuple, Optional, Dict, Any, List
from PIL import Image
import logging
import traceback
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# Configure logging — 仅显示 WARNING 和 ERROR，抑制 INFO
logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
CLASS_ID = 0  # single class as per data.yaml
IMAGE_EXTS = ['.png', '.jpg', '.jpeg']
XML_EXT = '.xml'
LABEL_EXT = '.txt'

# 自动检测项目根目录（code/scripts/ → project/）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 训练集图像和标签目录（相对于 PROJECT_ROOT）
IMAGES_TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "images", "det", "train")
LABELS_TRAIN_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "labels", "det", "train")
# 验证集图像和标签目录（相对于 PROJECT_ROOT）
IMAGES_VAL_DIR = os.path.join(PROJECT_ROOT, "data", "images", "det", "val")
LABELS_VAL_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "labels", "det", "val")
SUMMARY_FILE = os.path.join(PROJECT_ROOT, "conversion_summary.txt")


def get_image_size(image_path: str) -> Tuple[int, int]:
    """Get actual image dimensions using PIL."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            return width, height
    except Exception as e:
        logger.error(f"Failed to read image {image_path}: {e}")
        raise


def compute_bbox_from_position(position_str: str) -> Optional[Tuple[float, float, float, float]]:
    """
    Parse position string and compute bounding box in (x, y, width, height) format.

    坐标转换：
        矩形 [x1, y1, x2, y2] -> bbox = [x1, y1, x2-x1, y2-y1]
        多边形 [x1,y1; x2,y2; ...] -> bbox = [min(x), min(y), max(x)-min(x), max(y)-min(y)]

    Returns (top_left_x, top_left_y, width, height) or None if parsing fails.
    """
    if ';' in position_str:
        # Polygon format
        xs, ys = [], []
        parts = position_str.split(';')
        for part in parts:
            if ',' in part:
                x_str, y_str = part.split(',')
                try:
                    xs.append(float(x_str.strip()))
                    ys.append(float(y_str.strip()))
                except ValueError:
                    logger.warning(f"Invalid coordinate pair: {part}")
        if not xs or not ys:
            return None
        x = min(xs)
        y = min(ys)
        w = max(xs) - x
        h = max(ys) - y
        return (x, y, w, h)
    else:
        # Rectangle format
        coords = position_str.split(',')
        if len(coords) == 4:
            try:
                x1, y1, x2, y2 = map(float, coords)
                return (x1, y1, x2 - x1, y2 - y1)
            except ValueError:
                logger.warning(f"Invalid rectangle coordinates: {position_str}")
        else:
            logger.warning(f"Unexpected position format: {position_str}")
    return None


def extract_characters_from_extension(extension: str) -> List[str]:
    """
    Extract character sequence from page extension attribute.
    Example: "父戊。襾𣥠。" -> ["父", "戊", "襾", "𣥠"]
    """
    if not extension:
        return []
    
    # Remove content inside parentheses
    cleaned = re.sub(r'\([^)]*\)', '', extension)
    cleaned = re.sub(r'（[^）]*）', '', cleaned)
    cleaned = re.sub(r'\{[^}]*\}', '', cleaned)
    # Remove punctuation
    cleaned = cleaned.replace('。', '').replace('，', '').replace('；', '')
    # Extract only Chinese characters (including extensions)
    chinese_pattern = r'[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df\U0002a700-\U0002b73f\U0002b740-\U0002b81f\U0002b820-\U0002ceaf\U0002ceb0-\U0002ebef\U00030000-\U0003134f]'
    chars = re.findall(chinese_pattern, cleaned)
    chars = [c for c in chars if c.strip()]
    return chars


def get_char_text(char_elem, page_extension: str, char_index: int) -> str:
    """Get character text, falling back to page extension if needed."""
    text = char_elem.text
    if text and text.strip():
        text = text.strip()
        chinese_pattern = r'^[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df]$'
        if re.fullmatch(chinese_pattern, text):
            return text
        chinese_chars = re.findall(r'[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df]', text)
        if chinese_chars:
            return chinese_chars[0]
        if text.startswith('ZHFD-'):
            pass
        else:
            pass
    
    # Fallback to page extension sequence
    chars_from_ext = extract_characters_from_extension(page_extension)
    if char_index < len(chars_from_ext):
        return chars_from_ext[char_index]
    
    return ""


def parse_xml(xml_path: str) -> Dict[str, Any]:
    """Parse XML file and return relevant data."""
    encodings = ['utf-16', 'utf-8', 'gbk', 'latin-1']
    xml_content = None
    last_error = None
    
    for encoding in encodings:
        try:
            with open(xml_path, 'r', encoding=encoding) as f:
                xml_content = f.read()
            root = ET.fromstring(xml_content)
            logger.debug(f"Successfully parsed {xml_path} with {encoding} encoding")
            break
        except (UnicodeDecodeError, ET.ParseError) as e:
            last_error = e
            continue
    else:
        logger.error(f"Failed to parse XML {xml_path} with any encoding. Last error: {last_error}")
        raise ValueError(f"Cannot parse XML file with tried encodings: {encodings}")
    
    page_elem = root
    if page_elem.tag != 'page':
        page_elem = root.find('page')
        if page_elem is None:
            raise ValueError(f"No page element found in {xml_path}")
    
    page_extension = page_elem.get('extension', '')
    
    chars = []
    char_index = 0
    for chunk in page_elem.findall('.//chunk'):
        chunk_rotation = float(chunk.get('rotation', 0))
        for char_elem in chunk.findall('char'):
            char_id = char_elem.get('id', '')
            position = char_elem.get('position', '')
            rotation = float(char_elem.get('rotation', chunk_rotation))
            threshold = char_elem.get('threshold', '-1')
            extension = char_elem.get('extension', '')
            
            char_text = get_char_text(char_elem, page_extension, char_index)
            char_index += 1
            
            chars.append({
                'id': char_id,
                'position': position,
                'rotation': rotation,
                'threshold': threshold,
                'extension': extension,
                'text': char_text
            })
    
    return {
        'page_id': page_elem.get('id', ''),
        'width': int(page_elem.get('width', 0)),
        'height': int(page_elem.get('height', 0)),
        'extension': page_extension,
        'chars': chars
    }


def process_single_image(img_path: str, xml_path: str, output_dir: str) -> Tuple[str, dict]:
    """
    处理单张图片+XML配对。**一票否决制**：但凡有一个检测框边长<10px或完全越界，整张图片直接过滤。
    
    返回 (status, info_dict)，其中 status 为：
        'success'  — 所有检测框均有效，生成标签文件
        'filtered' — 存在不合格检测框，整张图片被过滤
        'error'    — 处理异常
    info_dict 包含：
        warnings: list[str]      — 该图片的警告信息
        label_path: str          — (仅success) 标签文件路径
        num_objects: int         — (仅success) 有效检测框数量
        filter_reason: str       — (仅filtered) 过滤原因
        error_msg: str           — (仅error) 错误信息
    """
    warnings = []

    try:
        img_width, img_height = get_image_size(img_path)
        xml_data = parse_xml(xml_path)

        output_lines = []
        xml_basename = os.path.basename(xml_path)

        for char in xml_data['chars']:
            position_str = char['position']

            bbox = compute_bbox_from_position(position_str)
            if bbox is None:
                continue

            x, y, w, h = bbox

            if w <= 0 or h <= 0:
                continue

            # 检查是否完全在图片之外 → 直接过滤整张图片
            if x >= img_width or y >= img_height or x + w <= 0 or y + h <= 0:
                reason = f"检测框 char_{char['id']} 坐标完全在图片外"
                warnings.append(f"[过滤] {xml_basename}: {reason}")
                return ("filtered", {"warnings": warnings, "filter_reason": reason})

            # 裁剪到图片边界（像素级裁剪）
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(float(img_width), x + w)
            y2 = min(float(img_height), y + h)

            clipped_w = x2 - x1
            clipped_h = y2 - y1

            # 任一边长 < 7 像素 → 直接过滤整张图片
            if clipped_w < 7 or clipped_h < 7:
                reason = f"检测框 char_{char['id']} 边长过小 (w={clipped_w:.1f}, h={clipped_h:.1f})"
                warnings.append(f"[过滤] {xml_basename}: {reason}")
                return ("filtered", {"warnings": warnings, "filter_reason": reason})

            # 转换为 YOLO 检测格式（归一化）
            x_center = (x1 + clipped_w / 2.0) / img_width
            y_center = (y1 + clipped_h / 2.0) / img_height
            norm_w = clipped_w / img_width
            norm_h = clipped_h / img_height

            # 安全钳位到 [0, 1]
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            norm_w = max(0.0, min(1.0, norm_w))
            norm_h = max(0.0, min(1.0, norm_h))

            output_lines.append(
                f'{CLASS_ID} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}'
            )

        # 无有效检测框 → 过滤
        if not output_lines:
            reason = "无有效检测框"
            warnings.append(f"[过滤] {xml_basename}: {reason}")
            return ("filtered", {"warnings": warnings, "filter_reason": reason})

        # 写入标签文件
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        output_path = os.path.join(output_dir, img_name + LABEL_EXT)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(output_lines))

        return ("success", {
            "warnings": warnings,
            "label_path": output_path,
            "num_objects": len(output_lines)
        })

    except Exception as e:
        error_msg = f"Error processing {xml_path}: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        return ("error", {"warnings": warnings, "error_msg": error_msg})


def process_dataset(images_dir: str, labels_dir: str, dataset_name: str = "dataset"):
    """
    处理单个数据集（训练集或验证集），使用多线程并行加速。
    
    返回 (total, success, filtered, failed, all_warnings, filtered_files)
    """
    os.makedirs(labels_dir, exist_ok=True)

    failed_files = []
    filtered_files = []
    all_warnings = []

    # 第一步：收集所有 XML-图片配对
    xml_files = []
    for fname in os.listdir(images_dir):
        if fname.lower().endswith(XML_EXT):
            xml_path = os.path.join(images_dir, fname)
            base_name = os.path.splitext(fname)[0]
            img_path = None
            for ext in IMAGE_EXTS:
                img_name = base_name + ext
                candidate_path = os.path.join(images_dir, img_name)
                if os.path.exists(candidate_path):
                    img_path = candidate_path
                    break
            if img_path:
                xml_files.append((img_path, xml_path))
            else:
                failed_files.append((fname, f"Image file not found (tried extensions: {', '.join(IMAGE_EXTS)})"))

    total_files = len(xml_files)
    print(f"[{dataset_name}] 找到 {total_files} 个 XML 文件，开始并行处理...")

    # 第二步：多线程并行处理
    success_files = 0
    max_workers = os.cpu_count() or 4

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {
            executor.submit(process_single_image, img_path, xml_path, labels_dir): (img_path, xml_path)
            for img_path, xml_path in xml_files
        }

        with tqdm(total=total_files, desc=f"处理 {dataset_name}", unit="张") as pbar:
            for future in as_completed(future_to_file):
                img_path, xml_path = future_to_file[future]
                xml_basename = os.path.basename(xml_path)
                try:
                    status, info = future.result()
                except Exception as e:
                    status = "error"
                    info = {"warnings": [], "error_msg": f"Unhandled exception: {str(e)}"}

                # 收集警告
                all_warnings.extend(info.get("warnings", []))

                if status == "success":
                    success_files += 1
                elif status == "filtered":
                    # 删除已生成的标签文件（如果有的话）
                    label_path = info.get("label_path")
                    if label_path and os.path.exists(label_path):
                        try:
                            os.remove(label_path)
                        except Exception:
                            pass
                    filtered_files.append((xml_basename, info.get("filter_reason", "")))
                else:
                    # error
                    failed_files.append((xml_basename, info.get("error_msg", "")))

                pbar.update(1)
                pbar.set_postfix_str(f"成功: {success_files} 过滤: {len(filtered_files)}")

    return total_files, success_files, filtered_files, failed_files, all_warnings


def split_train_val(train_dir: str, val_dir: str, val_ratio: float = 0.05):
    """
    从训练集目录中随机选取 val_ratio 比例的图片和对应 XML 标注，移动到验证集目录。
    使用 os.rename（同盘移动），不会复制后再删除。
    返回 (train_count, val_count)。
    """
    import random
    
    # 获取所有图片文件
    image_exts = {'.png', '.jpg', '.jpeg', '.bmp'}
    images = [f for f in os.listdir(train_dir)
              if os.path.splitext(f)[1].lower() in image_exts]
    
    if not images:
        logger.warning(f"No images found in {train_dir} for split")
        return 0, 0
    
    random.seed(42)
    random.shuffle(images)
    
    n_val = max(1, int(len(images) * val_ratio))
    val_images = sorted(images[:n_val])
    
    os.makedirs(val_dir, exist_ok=True)
    
    import shutil
    for img_name in val_images:
        # 移动图片
        src_img = os.path.join(train_dir, img_name)
        dst_img = os.path.join(val_dir, img_name)
        if os.path.exists(src_img):
            shutil.move(src_img, dst_img)
        
        # 移动同名 XML
        base_name = os.path.splitext(img_name)[0]
        xml_name = base_name + XML_EXT
        src_xml = os.path.join(train_dir, xml_name)
        dst_xml = os.path.join(val_dir, xml_name)
        if os.path.exists(src_xml):
            shutil.move(src_xml, dst_xml)
    
    train_remaining = len(images) - n_val
    logger.info(f"训练/验证集划分完成：{train_remaining} 张训练，{n_val} 张验证（{val_ratio*100:.0f}%）")
    return train_remaining, n_val


def main():
    """Main function."""
    # ---- 第一步：划分验证集（5% 移动） ----
    if os.path.exists(IMAGES_TRAIN_DIR):
        if not os.path.exists(IMAGES_VAL_DIR) or not os.listdir(IMAGES_VAL_DIR):
            print("开始划分验证集（5% 移动到 val）...")
            split_train_val(IMAGES_TRAIN_DIR, IMAGES_VAL_DIR, val_ratio=0.05)
        else:
            print(f"验证集目录已存在且非空，跳过划分")

    datasets = [
        ("train", IMAGES_TRAIN_DIR, LABELS_TRAIN_OUTPUT_DIR),
        ("val", IMAGES_VAL_DIR, LABELS_VAL_OUTPUT_DIR)
    ]

    overall_total = 0
    overall_success = 0
    overall_filtered = []
    overall_failed = []
    overall_warnings = []

    for dataset_name, images_dir, labels_dir in datasets:
        if not os.path.exists(images_dir):
            print(f"[跳过] 源目录不存在: {images_dir}")
            continue

        print("=" * 60)
        print(f"处理 {dataset_name} 数据集")
        print(f"  图片目录: {images_dir}")
        print(f"  标签输出: {labels_dir}")

        total, success, filtered, failed, warnings = process_dataset(images_dir, labels_dir, dataset_name)

        overall_total += total
        overall_success += success
        overall_filtered.extend(filtered)
        overall_failed.extend(failed)
        overall_warnings.extend(warnings)

    # 删除被过滤图片对应的标签文件
    for xml_basename, reason in overall_filtered:
        label_name = os.path.splitext(xml_basename)[0] + LABEL_EXT
        # 尝试从 train 和 val 标签目录中删除
        for lbl_dir in [LABELS_TRAIN_OUTPUT_DIR, LABELS_VAL_OUTPUT_DIR]:
            label_path = os.path.join(lbl_dir, label_name)
            if os.path.exists(label_path):
                try:
                    os.remove(label_path)
                except Exception:
                    pass

    print("\n" + "=" * 60)
    print("=" * 60)
    print("                    转换完成 — 最终汇总")
    print("=" * 60)
    print(f"  总文件数:           {overall_total}")
    print(f"  成功生成标签:       {overall_success}")
    print(f"  过滤（标签无效）:   {len(overall_filtered)}")
    print(f"  失败（处理异常）:   {len(overall_failed)}")
    print("=" * 60)

    # 输出被过滤的文件列表
    if overall_filtered:
        print(f"\n被过滤的文件（标签已从 data/labels/det/ 删除）：")
        for fname, reason in overall_filtered:
            print(f"  - {fname}: {reason}")

    # 输出所有 WARNING（在最后）
    if overall_warnings:
        print(f"\n{'=' * 60}")
        print(f"WARNING 汇总（共 {len(overall_warnings)} 条）：")
        print(f"{'=' * 60}")
        for w in overall_warnings:
            print(f"  {w}")

    if overall_failed:
        print(f"\n处理失败的文件：")
        for fname, reason in overall_failed[:20]:
            print(f"  - {fname}: {reason[:100]}")
        if len(overall_failed) > 20:
            print(f"  ... 还有 {len(overall_failed) - 20} 条")

    # 写入汇总文件
    summary_path = SUMMARY_FILE
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"Total files: {overall_total}\n")
        f.write(f"Success: {overall_success}\n")
        f.write(f"Filtered: {len(overall_filtered)}\n")
        f.write(f"Failed: {len(overall_failed)}\n")
        if overall_filtered:
            f.write("\nFiltered files:\n")
            for fname, reason in overall_filtered:
                f.write(f"{fname}: {reason}\n")
        if overall_failed:
            f.write("\nFailed files:\n")
            for fname, reason in overall_failed:
                f.write(f"{fname}: {reason}\n")

    print(f"\n汇总文件已保存至: {summary_path}")

    if overall_success == 0:
        print("[错误] 没有成功生成任何标签文件！")
        sys.exit(1)


if __name__ == '__main__':
    main()
