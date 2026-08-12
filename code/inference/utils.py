#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块：预处理、后处理、字符映射等辅助功能
"""

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from typing import List, Tuple, Dict, Any
from functools import lru_cache


def _register_training_classes():
    """
    注册训练时定义的类和函数到 __main__ 模块，使 pickle 能反序列化 checkpoint。

    训练脚本 train_det.py / train_rec.py 中定义的类/函数在训练时位于
    __main__ 模块，checkpoint pickle 反序列化时需要找到它们。
    加载时需要能在 __main__ 中找到这些类/函数。
    """
    import sys
    import random
    import cv2
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    from copy import copy
    from functools import partial
    from PIL import Image

    # ---- train_det.py & train_rec.py 共用的自定义增强函数 ----

    def add_random_scratches(image, num_lines=1, max_thickness=1, color=0, **kwargs):
        """在图像上随机添加极细的直线划痕。"""
        h, w = image.shape[:2]
        for _ in range(random.randint(1, num_lines)):
            x1, y1 = random.randint(0, w - 1), random.randint(0, h - 1)
            x2, y2 = random.randint(0, w - 1), random.randint(0, h - 1)
            thickness = random.randint(1, max_thickness)
            cv2.line(image, (x1, y1), (x2, y2), color, thickness=thickness)
        return image

    def add_irregular_blobs(image, max_blobs=2, radius_range=(4, 10), color=0, **kwargs):
        """在图像上随机绘制不规则的多边形斑点。"""
        h, w = image.shape[:2]
        for _ in range(random.randint(1, max_blobs)):
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            radius = random.randint(radius_range[0], radius_range[1])
            num_vertices = random.randint(5, 10)
            points = []
            for i in range(num_vertices):
                angle = 2 * np.pi * i / num_vertices
                r = radius + random.randint(-3, 3)
                x = int(cx + r * np.cos(angle))
                y = int(cy + r * np.sin(angle))
                x = max(0, min(w - 1, x))
                y = max(0, min(h - 1, y))
                points.append([x, y])
            points = np.array(points, dtype=np.int32)
            cv2.fillPoly(image, [points], color)
        return image

    # ---- train_rec.py 中的 LetterboxResize ----

    class LetterboxResize:
        """等比缩放 + 黑边填充到目标尺寸，避免拉伸形变。"""
        def __init__(self, size: int):
            self.size = (size, size)

        def __call__(self, img):
            w, h = img.size
            tw, th = self.size
            scale = min(tw / w, th / h)
            nw, nh = int(w * scale), int(h * scale)
            img = TF.resize(img, [nh, nw], interpolation=TF.InterpolationMode.BILINEAR)
            pad_l = (tw - nw) // 2
            pad_t = (th - nh) // 2
            pad_r = tw - nw - pad_l
            pad_b = th - nh - pad_t
            img = TF.pad(img, [pad_l, pad_t, pad_r, pad_b], fill=0)
            return img

    # ---- train_rec.py 中的 CutMixLoss ----

    class CutMixLoss(nn.Module):
        """与 train_rec.py 中的 CutMixLoss 兼容的实现。"""
        @staticmethod
        def _get_logits(preds):
            return preds[1] if isinstance(preds, (tuple, list)) else preds

        def forward(self, preds, batch):
            logits = self._get_logits(preds)
            if "cutmix_labels" in batch:
                targets, targets2, ratios = batch["cutmix_labels"]
                loss1 = F.cross_entropy(logits, targets.long(), reduction="none")
                loss2 = F.cross_entropy(logits, targets2.long(), reduction="none")
                loss = (ratios * loss1 + (1.0 - ratios) * loss2).mean()
            else:
                loss = F.cross_entropy(logits, batch["cls"], reduction="mean")
            return loss, loss.detach()

    # ---- train_rec.py 中的 CustomizedDataset / CustomizedTrainer / CustomizedValidator ----
    # 这些类仅在 checkpoint 反序列化时需要存在，推理时不实际使用，
    # 提供最小化桩（stub）即可满足 pickle 的 find_class 要求。

    from ultralytics.data.dataset import ClassificationDataset
    from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator

    class CustomizedDataset(ClassificationDataset):
        """桩：仅供 checkpoint 反序列化。"""
        pass

    class CustomizedTrainer(ClassificationTrainer):
        """桩：仅供 checkpoint 反序列化。"""
        pass

    class CustomizedValidator(ClassificationValidator):
        """桩：仅供 checkpoint 反序列化。"""
        pass

    # ---- 注册到 __main__ ----
    sys.modules['__main__'].add_random_scratches = add_random_scratches
    sys.modules['__main__'].add_irregular_blobs = add_irregular_blobs
    sys.modules['__main__'].LetterboxResize = LetterboxResize
    sys.modules['__main__'].CutMixLoss = CutMixLoss
    sys.modules['__main__'].CustomizedDataset = CustomizedDataset
    sys.modules['__main__'].CustomizedTrainer = CustomizedTrainer
    sys.modules['__main__'].CustomizedValidator = CustomizedValidator


def load_models(det_model_path: str, rec_model_path: str, device: str = None) -> Tuple[Any, Any]:
    """
    加载检测和识别模型
    
    Args:
        det_model_path: 检测模型路径 (.pt)
        rec_model_path: 识别模型路径 (.pt)
        device: 设备 ('cuda' 或 'cpu')，默认为自动检测
    
    Returns:
        tuple: (det_model, rec_model)
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"使用设备: {device}")
    
    # 注册训练时定义的类到 __main__，使 pickle 能正确反序列化 checkpoint
    _register_training_classes()
    
    # 加载检测模型 (YOLO 标准检测，非OBB)
    from ultralytics import YOLO
    det_model = YOLO(det_model_path)
    det_model.to(device)
    det_model.model.fuse()  # 先融合 Conv+BN 层（必须在 half 之前）
    det_model.model.half()  # FP16 推理加速
    
    # 加载识别模型 (YOLO26l-cls)
    from ultralytics import YOLO
    
    rec_model = YOLO(rec_model_path)
    rec_model.to(device)
    rec_model.model.fuse()  # 先融合 Conv+BN 层（必须在 half 之前）
    rec_model.model.half()  # FP16 推理加速
    rec_model.model.eval()
    
    num_classes = len(rec_model.model.names)
    print(f"识别模型类别数: {num_classes}")
    print(f"检测模型加载完成: {det_model_path}")
    print(f"识别模型加载完成: {rec_model_path}")
    
    return det_model, rec_model


def detect_texts(det_model, image: np.ndarray, conf_threshold: float = 0.5,
                 iou_threshold: float = 0.4, imgsz: int = 1024) -> List[Dict[str, Any]]:
    """
    运行文本检测，返回检测结果列表，每个结果包含水平矩形框
    
    Args:
        det_model: YOLO标准检测模型（非OBB）
        image: 输入图像 (H, W, C) RGB格式
        conf_threshold: 置信度阈值，提高此值可减少低质量检测框
        iou_threshold: YOLO内部NMS的IoU阈值，降低此值可更激进地去除重叠框
        imgsz: 检测模型输入尺寸，默认1024
    
    Returns:
        list: 检测结果列表，每个结果为字典，包含:
            'bbox': [x, y, w, h] 水平矩形框（原始图像坐标，YOLO自动还原）
            'conf': 置信度分数
            'cls': 类别索引
    """
    results = det_model(image, imgsz=imgsz, conf=conf_threshold,
                        iou=iou_threshold, verbose=False)

    detections = []
    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        if boxes.shape[0] > 0:
            # boxes.xyxy: [x1, y1, x2, y2] 左上角+右下角像素坐标
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy()

            if len(xyxy) == 0:
                return detections

            # 按置信度从高到低排序
            sorted_indices = np.argsort(-confs)

            # 自定义NMS：重叠面积不超过较小框面积的30%
            keep_indices = []
            for idx in sorted_indices:
                x1, y1, x2, y2 = xyxy[idx]
                area_a = (x2 - x1) * (y2 - y1)

                is_duplicate = False
                for kept_idx in keep_indices:
                    kx1, ky1, kx2, ky2 = xyxy[kept_idx]

                    # 计算交集
                    inter_x1 = max(x1, kx1)
                    inter_y1 = max(y1, ky1)
                    inter_x2 = min(x2, kx2)
                    inter_y2 = min(y2, ky2)

                    if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
                        area_b = (kx2 - kx1) * (ky2 - ky1)
                        smaller_area = min(area_a, area_b)
                        overlap_ratio = inter_area / smaller_area

                        # 重叠面积超过较小框的50%，视为重复
                        if overlap_ratio > 0.50:
                            is_duplicate = True
                            break

                if not is_duplicate:
                    keep_indices.append(int(idx))

            for i in keep_indices:
                x1, y1, x2, y2 = xyxy[i]
                detections.append({
                    'bbox': [
                        int(round(x1)),
                        int(round(y1)),
                        int(round(x2 - x1)),
                        int(round(y2 - y1)),
                    ],
                    'conf': float(confs[i]),
                    'cls': int(classes[i]),
                })

    return detections


def preprocess_recognition(image_pil: Image.Image, target_size: int = 320) -> torch.Tensor:
    """
    识别预处理：Letterbox（等比缩放+居中填充），与训练验证预处理对齐
    
    Args:
        image_pil: PIL Image对象
        target_size: 目标尺寸
    
    Returns:
        torch.Tensor: 预处理后的张量 (1, C, H, W)
    """
    # 转换为RGB
    if image_pil.mode != 'RGB':
        image_pil = image_pil.convert('RGB')
    
    # Letterbox: 等比缩放 + 居中填充到目标尺寸
    from torchvision.transforms import functional as TF
    w, h = image_pil.size
    scale = min(target_size / w, target_size / h)
    nw, nh = int(w * scale), int(h * scale)
    image_resized = TF.resize(image_pil, [nh, nw], interpolation=TF.InterpolationMode.BILINEAR)
    pad_l = (target_size - nw) // 2
    pad_t = (target_size - nh) // 2
    pad_r = target_size - nw - pad_l
    pad_b = target_size - nh - pad_t
    image_padded = TF.pad(image_resized, [pad_l, pad_t, pad_r, pad_b], fill=0)
    
    # 应用变换并添加批次维度，转为 FP16 与模型 dtype 匹配
    tensor = _get_recognition_transform(target_size)(image_padded).unsqueeze(0)
    return tensor.half()


@lru_cache(maxsize=4)
def _get_recognition_transform(target_size: int = 320) -> transforms.Compose:
    """缓存并返回识别预处理变换管道（YOLO分类：恒等归一化）"""
    return transforms.Compose([
        transforms.Resize((target_size, target_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])
    ])


def recognize_texts(rec_model, crops: List[torch.Tensor], device: str = None) -> tuple:
    """
    批量识别裁剪区域，返回 (类别索引列表, 置信度列表)
    
    Args:
        rec_model: 识别模型
        crops: 预处理后的裁剪区域列表，每个为 (1, C, H, W)
        device: 设备
    
    Returns:
        tuple: (labels, confidences) 类别索引列表和对应的置信度列表
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    if not crops:
        return [], []
    
    # 合并批次
    batch = torch.cat(crops, dim=0).to(device)
    
    with torch.no_grad():
        # YOLO分类模型：通过 rec_model.model 访问底层 nn.Module
        outputs = rec_model.model(batch)
        # eval 模式下可能返回 (features, logits) 元组，提取 logits
        if isinstance(outputs, (tuple, list)):
            outputs = outputs[1]
        # 使用 softmax 获取概率，取最大概率作为置信度
        probs = torch.softmax(outputs, dim=1)
        confidences, preds = torch.max(probs, 1)
    
    return preds.cpu().numpy().tolist(), confidences.cpu().numpy().tolist()


def recognize_texts_topk(rec_model, crops: List[torch.Tensor], top_k: int = 3, device: str = None) -> Tuple[List[List[int]], List[List[float]]]:
    """
    批量识别裁剪区域并返回每框 Top-K 个候选字的索引和置信度。

    与 recognize_texts 类似，但使用 torch.topk 提取每框前 top_k 个最高概率的类别。

    Args:
        rec_model: 识别模型
        crops: 预处理后的裁剪区域列表，每个为 (1, C, H, W)
        top_k: 每框返回的候选字数，默认 3
        device: 设备

    Returns:
        tuple: (topk_indices, topk_confs)
            topk_indices: List[List[int]]  每框 top_k 个类别索引
            topk_confs:    List[List[float]] 每框 top_k 个置信度
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not crops:
        return [], []

    # 合并批次
    batch = torch.cat(crops, dim=0).to(device)

    with torch.no_grad():
        outputs = rec_model.model(batch)
        if isinstance(outputs, (tuple, list)):
            outputs = outputs[1]
        probs = torch.softmax(outputs, dim=1)
        topk_confs, topk_indices = torch.topk(probs, k=min(top_k, probs.shape[1]), dim=1)

    indices_list = topk_indices.cpu().numpy().tolist()
    confs_list = topk_confs.cpu().numpy().tolist()
    return indices_list, confs_list


def map_label_to_text(label_idx: int, rec_model) -> str:
    """
    将模型输出的类别索引映射为字符文本。
    
    模型输出 class name 为 ord(ch) 的十进制 Unicode 码位值，直接反向转换即可。
    
    Args:
        label_idx: 模型输出的类别索引
        rec_model: YOLO 识别模型（用于获取 class names）
    
    Returns:
        str: 识别的字符文本
    """
    id_str = rec_model.model.names[label_idx]
    return chr(int(id_str))


def validate_box(image: np.ndarray, box: Tuple[int, int, int, int]) -> bool:
    """
    检测框在裁剪前是否可能有效（经过图像边界钳制后仍有效）
    
    Args:
        image: 原始图像 (H, W, C) RGB格式
        box: 检测框 [x, y, w, h]
    
    Returns:
        bool: 裁剪后是否可能得到有效的图像区域
    """
    x, y, w, h = box
    x = max(0, x)
    y = max(0, y)
    w = min(w, image.shape[1] - x)
    h = min(h, image.shape[0] - y)
    return w > 0 and h > 0


def crop_image(image: np.ndarray, box: Tuple[int, int, int, int]) -> Image.Image:
    """
    根据检测框裁剪图像区域（调用前需确保 box 已通过 validate_box 验证）
    
    Args:
        image: 原始图像 (H, W, C) RGB格式
        box: 检测框 [x, y, w, h]
    
    Returns:
        PIL.Image: 裁剪后的图像
    """
    x, y, w, h = box
    # 确保裁剪区域在图像范围内
    x = max(0, x)
    y = max(0, y)
    w = min(w, image.shape[1] - x)
    h = min(h, image.shape[0] - y)

    if w <= 0 or h <= 0:
        raise ValueError(f"裁剪框无效 (w={w}, h={h})，需在调用前通过 validate_box 过滤")

    crop = image[y:y+h, x:x+w]
    return Image.fromarray(crop)








