#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
古文字检测模型训练脚本
使用 YOLO26x 预训练权重，在古文字检测数据集上微调。
"""

import os
import yaml
from ultralytics import YOLO
from functools import partial
import albumentations as A
import cv2
import numpy as np
import random

# 自动检测项目根目录（code/train/ → project/）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- 路径配置 ----
MODEL_PATH = os.path.join(PROJECT_ROOT, 'checkpoint', 'yolo26x.pt')
DATA_YAML = os.path.join(PROJECT_ROOT, 'code', 'configs', 'data_det.yaml')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'checkpoint', 'runs_det')
DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')

# ---- 将本地 yolo26n.pt 复制到 ultralytics 缓存目录，避免 AMP 检查时从外网下载 ----
import shutil
from ultralytics.utils import SETTINGS

AMP_MODEL_FILE = 'yolo26n.pt'
LOCAL_AMP_SRC = os.path.join(PROJECT_ROOT, 'checkpoint', AMP_MODEL_FILE)
AMP_CACHE_DIR = SETTINGS.get('weights_dir') or os.path.join(
    os.path.expanduser('~'), '.cache', 'ultralytics', 'weights')
AMP_CACHE_DST = os.path.join(AMP_CACHE_DIR, AMP_MODEL_FILE)

if os.path.exists(LOCAL_AMP_SRC):
    os.makedirs(AMP_CACHE_DIR, exist_ok=True)
    if not os.path.exists(AMP_CACHE_DST):
        shutil.copy2(LOCAL_AMP_SRC, AMP_CACHE_DST)
        print(f"[INFO] 已将 {AMP_MODEL_FILE} 复制到 ultralytics 缓存目录: {AMP_CACHE_DST}")
    else:
        print(f"[INFO] {AMP_MODEL_FILE} 已存在于缓存目录，跳过复制")
else:
    print(f"[WARNING] 未找到本地 {AMP_MODEL_FILE}: {LOCAL_AMP_SRC}，AMP 检查可能触发外网下载")

# 修正 YAML 中的 path：ultralytics 不会基于 YAML 文件位置解析相对路径，
# 而是基于自身数据集根目录（默认 /mnt/workspace/datasets），因此注入绝对路径。
with open(DATA_YAML, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
cfg['path'] = DATA_ROOT
with open(DATA_YAML, 'w', encoding='utf-8') as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, default_flow_style=False)
print(f"[INFO] 数据集根目录已解析为: {DATA_ROOT}")


def add_random_scratches(image, num_lines=1, max_thickness=1, color=0, **kwargs):
    """
    在图像上随机添加极细的直线划痕。
    
    参数:
        image (np.ndarray): 输入图像 (H, W) 或 (H, W, C)。
        num_lines (int): 最多添加的线条数量。
        max_thickness (int): 线条的最大粗细（像素）。
        color (int or tuple): 线条颜色，0=黑色，255=白色，或对应通道数的元组。
        p (float): 该变换被执行的概率。
        
    返回:
        np.ndarray: 添加划痕后的图像。
    """

    h, w = image.shape[:2]
    for _ in range(random.randint(1, num_lines)):
        x1, y1 = random.randint(0, w-1), random.randint(0, h-1)
        x2, y2 = random.randint(0, w-1), random.randint(0, h-1)
        thickness = random.randint(1, max_thickness)
        cv2.line(image, (x1, y1), (x2, y2), color, thickness=thickness)
    return image


def add_irregular_blobs(image, max_blobs=2, radius_range=(4, 10), color=0, **kwargs):
    """
    在图像上随机绘制不规则的多边形斑点（模拟墨点或白斑）。
    
    参数:
        image (np.ndarray): 输入图像。
        max_blobs (int): 最多添加的斑点数量。
        radius_range (tuple): 斑点的平均轮廓半径范围 (min, max)，内部会随机取值。
        color (int or tuple): 填充颜色，0=黑，255=白。
        p (float): 该变换被执行的概率。
        
    返回:
        np.ndarray: 添加斑点后的图像。
    """

    h, w = image.shape[:2]
    for _ in range(random.randint(1, max_blobs)):
        cx = random.randint(0, w-1)
        cy = random.randint(0, h-1)
        # 随机半径
        radius = random.randint(radius_range[0], radius_range[1])
        # 随机顶点数，形成不规则形状
        num_vertices = random.randint(5, 10)
        points = []
        for i in range(num_vertices):
            angle = 2 * np.pi * i / num_vertices
            # 添加随机扰动
            r = radius + random.randint(-3, 3)
            x = int(cx + r * np.cos(angle))
            y = int(cy + r * np.sin(angle))
            # 裁剪到图像边界内
            x = max(0, min(w-1, x))
            y = max(0, min(h-1, y))
            points.append([x, y])
        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(image, [points], color)
    return image

# 定义自定义变换：以30%的概率进行颜色反转
custom_transforms = [
    A.InvertImg(p=0.3),
    A.SaltAndPepper(p=0.3, amount=(0.1, 0.2)),  # 模拟拓片上的噪点/盐粒噪声
    # 模拟因年代久远模糊或粗糙度增加
    A.ISONoise(p=0.3, intensity=(0.1, 0.2), color_shift=(0.0, 0.0)),

    # 黑色划痕
    A.Lambda(image=partial(add_random_scratches, num_lines=5, max_thickness=3, color=0), p=0.3),

    # 白色划痕
    A.Lambda(image=partial(add_random_scratches, num_lines=5, max_thickness=3, color=255), p=0.3),

    # 黑色不规则斑点
    A.Lambda(image=partial(add_irregular_blobs, max_blobs=5, radius_range=(5, 15), color=0), p=0.3),

    # 白色不规则斑点
    A.Lambda(image=partial(add_irregular_blobs, max_blobs=5, radius_range=(5, 15), color=255), p=0.3),
]

# 加载预训练模型（使用YOLO基础预训练权重）
model = YOLO(MODEL_PATH)

train_args = {
    'data': DATA_YAML,
    'epochs': 3,
    'box': 9.83,
    'cls': 0.5,
    'dfl': 0.96,
    'imgsz': 1024,
    'batch': 4,
    'workers': 7,
    'optimizer': 'MuSGD',
    'lr0': 0.0008,
    'lrf': 0.125,
    'cos_lr': True,
    'momentum': 0.945,
    'weight_decay': 0.0005,
    'warmup_epochs': 1,
    'patience': 10,
    'save_period': 5,
    'project': OUTPUT_DIR,
    'name': 'ancient_Chinese_character_detection',
    'exist_ok': True,
    'device': 0,
    'verbose': True,
    'close_mosaic': 0,

    # ========== 开启 YOLO 内置增强（增强泛化能力） ==========
    # 自定义变换：颜色反转
    'augmentations': custom_transforms,
    # 颜色抖动（拓片多为灰度，保留轻微亮度变化即可）
    'hsv_h': 0.01,
    'hsv_s': 0.1,
    'hsv_v': 0.3,        # 较小亮度变化，适应拓片墨色深浅

    # 几何变换
    'degrees': 180.0,    # 旋转角度
    'translate': 0.1,     # 小幅度平移
    'scale': 0.3,         # 缩放变化
    'shear': 10.0,         # 按指定的角度错切图像
    'flipud': 0,
    'fliplr': 0,
    'erasing': 0,

    # 混合增强
    'mosaic': 0,        # 小概率 Mosaic
    'mixup': 0.2,
    'cutmix': 0,

    'multi_scale': False,
}

# 开始训练
results = model.train(**train_args)
