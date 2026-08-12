#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主推理脚本：整合端到端古文字OCR流水线

输入：data/eval/ 目录下的图片
输出：result/prediction.json
"""

import json
import os
import sys
from pathlib import Path
import cv2

# 自动检测项目根目录（code/inference/ → project/）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# -------------------- 可配置参数（请根据需求修改）----------------------
# ---- 路径设置 ----
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "eval")       # 输入图片目录
OUTPUT_FILE = os.path.join(PROJECT_ROOT, "result", "prediction.json")  # 输出结果文件路径
DET_MODEL_PATH = os.path.join(PROJECT_ROOT, "checkpoint", "best_det.pt")  # 文本检测模型路径
REC_MODEL_PATH = os.path.join(PROJECT_ROOT, "checkpoint", "best_rec.pt")  # 文本识别模型路径

# ---- 图片格式 ----
IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg")

# ---- 文本检测参数 ----
DET_CONF_THRESHOLD = 0.3   # 检测置信度阈值
DET_IOU_THRESHOLD = 0.4    # 检测 NMS IoU 阈值
DET_IMGSZ = 1024            # 检测模型输入尺寸

# ---- 文本识别参数 ----
REC_CONF_THRESHOLD = 0.8   # 识别置信度阈值，低于此值静默丢弃
REC_TARGET_SIZE = 320       # 识别模型输入尺寸

# ----------------------------------------------------------------------

# 添加当前目录到路径，以便导入utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    load_models, detect_texts, preprocess_recognition,
    recognize_texts,
    crop_image, validate_box
)


def main():
    """主函数"""
    print("=" * 60)
    print("古文字OCR推理系统启动")
    print("=" * 60)
    
    # 设置路径
    input_dir = Path(INPUT_DIR)
    output_file = Path(OUTPUT_FILE)

    # 检查输入目录
    if not input_dir.exists():
        print(f"错误: 输入目录不存在: {input_dir}")
        sys.exit(1)

    # 查找所有常见格式图片（递归查找）
    image_paths = []
    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(input_dir.rglob(ext))
    if not image_paths:
        print(f"警告: 在 {input_dir} 中未找到图片")
        # 尝试非递归查找
        for ext in IMAGE_EXTENSIONS:
            image_paths.extend(input_dir.glob(ext))
    
    if not image_paths:
        print(f"错误: 未找到任何图片")
        sys.exit(1)
    
    print(f"找到 {len(image_paths)} 张图片")
    
    # 加载模型
    print("正在加载模型...")
    det_model_path = DET_MODEL_PATH
    rec_model_path = REC_MODEL_PATH

    if not os.path.exists(det_model_path):
        print(f"错误: 检测模型不存在: {det_model_path}")
        sys.exit(1)
    if not os.path.exists(rec_model_path):
        print(f"错误: 识别模型不存在: {rec_model_path}")
        sys.exit(1)
    
    det_model, rec_model = load_models(det_model_path, rec_model_path)

    # 存储结果
    results = {}

    # 处理每张图片
    for img_idx, img_path in enumerate(image_paths, 1):
        try:
            print(f"\n处理图片 {img_idx}/{len(image_paths)}: {img_path.name}")

            # 读取图片
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"  警告: 无法读取图片 {img_path}，跳过")
                continue

            # 转换为RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 文本检测（YOLO内部自动缩放+填充，并返回原始图像坐标）
            print("  文本检测...")
            detections = detect_texts(det_model, image_rgb, conf_threshold=DET_CONF_THRESHOLD,
                                       iou_threshold=DET_IOU_THRESHOLD, imgsz=DET_IMGSZ)

            if not detections:
                print("  未检测到中国古代文字")
                results[img_path.stem] = []
                continue

            # 提前验证检测框有效性，过滤无效框
            valid_detections = []
            for det in detections:
                if validate_box(image_rgb, det['bbox']):
                    # 使用裁剪后的图像边界固定检测框
                    x, y, w, h = det['bbox']
                    h_img, w_img = image_rgb.shape[:2]
                    det['bbox'] = [max(0, x), max(0, y), min(w, w_img - max(0, x)), min(h, h_img - max(0, y))]
                    valid_detections.append(det)

            if not valid_detections:
                print("  未检测到中国古代文字")
                results[img_path.stem] = []
                continue

            detections = valid_detections
            print(f"  检测到 {len(detections)} 个文字区域")

            # 提取检测框
            orig_boxes = [det['bbox'] for det in detections]

            # 准备识别
            print("  文字识别...")
            crops = []
            raw_boxes = []

            for i, box_orig in enumerate(orig_boxes):
                try:
                    crop_pil = crop_image(image_rgb, box_orig)
                    crop_tensor = preprocess_recognition(crop_pil, target_size=REC_TARGET_SIZE)
                    crops.append(crop_tensor)
                    raw_boxes.append(box_orig)
                except Exception as e:
                    print(f"  警告: 裁剪第 {i+1} 个检测框时出错: {e}")
                    continue

            if not crops:
                print("  无有效裁剪区域")
                results[img_path.stem] = []
                continue

            # 批量识别：每框返回最高置信度的类别索引和置信度
            pred_indices, pred_confs = recognize_texts(rec_model, crops)

            # ---- 逐框输出 Top-1 ----
            image_results = []
            rec_conf_filtered = 0
            total_boxes = len(raw_boxes)
            for i, bbox in enumerate(raw_boxes):
                if pred_confs[i] < REC_CONF_THRESHOLD:
                    rec_conf_filtered += 1
                    continue
                id_str = rec_model.model.names[pred_indices[i]]
                char = chr(int(id_str))
                if char:
                    image_results.append({"bbox": list(map(int, bbox)), "text": char})
            if rec_conf_filtered > 0:
                print(f"  REC_CONF_THRESHOLD(>={REC_CONF_THRESHOLD}) 过滤: {rec_conf_filtered}/{total_boxes} 个低置信度框")

            results[img_path.stem] = image_results
            print(f"  识别完成: {len(image_results)} 个字符")

        except Exception as e:
            print(f"处理图片 {img_path} 时发生错误: {e}")
            import traceback
            traceback.print_exc()
            results[img_path.stem] = []
    
    # 保存结果
    print(f"\n保存结果到 {output_file}...")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"完成! 共处理 {len(results)} 张图片")
    print("=" * 60)


if __name__ == '__main__':
    main()
