#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
古文字识别模型训练脚本
使用 YOLO26x-cls 预训练分类模型，在单字符识别数据集上微调。
自定义 Dataset/Trainer/Validator，使用 Letterbox 替代 RandomResizedCrop。
"""

import os
from copy import copy
from functools import partial

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image

from ultralytics import YOLO
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.data.augment import classify_augmentations
from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator

import albumentations as A
import cv2
import random

# 自动检测项目根目录（code/train/ → project/）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- 路径配置 ----
MODEL_PATH = os.path.join(PROJECT_ROOT, 'checkpoint', 'yolo26x-cls.pt')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'images', 'rec')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'checkpoint', 'runs_rec')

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


def add_random_scratches(image, num_lines=1, max_thickness=1, color=0, **kwargs):
    """
    在图像上随机添加极细的直线划痕。
    
    参数:
        image (np.ndarray): 输入图像 (H, W) 或 (H, W, C)。
        num_lines (int): 最多添加的线条数量。
        max_thickness (int): 线条的最大粗细（像素）。
        color (int or tuple): 线条颜色，0=黑色，255=白色，或对应通道数的元组。
        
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


class CustomizedDataset(ClassificationDataset):
    """自定义数据集：使用官方 classify_augmentations，仅替换首部为 Letterbox + RandomAffine。"""

    def __init__(self, root: str, args, augment: bool = False, prefix: str = ""):
        super().__init__(root, args, augment, prefix)

        letterbox = LetterboxResize(args.imgsz)
        self.is_train = augment

        # 从 train_args 读取 Albumentations 自定义增强（InvertImg / SaltAndPepper / ISONoise 等）
        albu_list = getattr(args, 'augmentations', None)
        self.albumentations_pipeline = A.Compose(albu_list) if augment and albu_list else None

        if augment:
            # 以官方 classify_augmentations 为基础（含 ColorJitter / Normalize / RandomErasing）
            # 所有增强参数均从 train_args 读取
            transforms = classify_augmentations(
                size=args.imgsz,
                hflip=args.fliplr,
                vflip=0.0,
                auto_augment=None,
                hsv_h=args.hsv_h,
                hsv_s=args.hsv_s,
                hsv_v=args.hsv_v,
                erasing=args.erasing,
                mean=(0.0, 0.0, 0.0),
                std=(1.0, 1.0, 1.0),
            )
            # 替换第一个变换（RandomResizedCrop）为 Letterbox + RandomAffine
            transforms.transforms[0] = T.Compose([
                letterbox,
                T.RandomAffine(degrees=args.degrees,
                               translate=(args.translate, args.translate),
                               scale=(1 - args.scale, 1 + args.scale),
                               shear=args.shear),
            ])
            self.torch_transforms = transforms
        else:
            self.torch_transforms = T.Compose([
                letterbox,
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(0), std=torch.tensor(1)),
            ])

    def __getitem__(self, index):
        """加载图像 → Albumentations 自定义增强 → torch_transforms。"""
        f, j, _fn, _im = self.samples[index]

        # 加载图像（与官方一致：OpenCV BGR → PIL RGB）
        im = cv2.imread(f)  # BGR
        im = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))

        # 1️⃣ 先应用 Albumentations 自定义增强（train_args 中的 InvertImg / SaltAndPepper / ISONoise）
        if self.is_train and self.albumentations_pipeline is not None:
            im_np = np.array(im)
            augmented = self.albumentations_pipeline(image=im_np)
            im = Image.fromarray(augmented['image'])

        # 2️⃣ 再应用 torch_transforms（LetterboxResize → RandomAffine → ColorJitter → RandomErasing 等）
        im = self.torch_transforms(im)

        label = torch.tensor([j])
        return {"img": im, "cls": label}


class CustomizedTrainer(ClassificationTrainer):
    """自定义 Trainer，使用 CustomizedDataset。"""

    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        return CustomizedDataset(root=img_path, args=self.args, augment=mode == "train", prefix=mode)

    def setup_model(self):
        ckpt = super().setup_model()
        # 统一为 float32，避免预训练权重为 half 时验证阶段 dtype 不匹配
        self.model = self.model.float()
        return ckpt

    def get_validator(self):
        """返回 CustomizedValidator。"""
        return CustomizedValidator(
            self.test_loader, self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def preprocess_batch(self, batch: dict) -> dict:
        """预处理 batch，匹配模型权重 dtype。"""
        model_dtype = next(self.model.parameters()).dtype
        batch["img"] = batch["img"].to(self.device, dtype=model_dtype, non_blocking=self.device.type == "cuda")
        batch["cls"] = batch["cls"].squeeze(-1).to(self.device, non_blocking=self.device.type == "cuda")
        return batch


class CustomizedValidator(ClassificationValidator):
    """自定义 Validator，使用 CustomizedDataset。"""

    def build_dataset(self, img_path: str, mode: str = "train"):
        return CustomizedDataset(root=img_path, args=self.args, augment=mode == "train", prefix=self.args.split)

    def preprocess(self, batch: dict) -> dict:
        """预处理验证 batch，匹配模型 dtype。"""
        batch["cls"] = batch["cls"].squeeze(-1).to(self.device, non_blocking=self.device.type == "cuda")

        # AMP 验证时模型被转为 half，输入需同步 dtype
        dtype = torch.float16 if getattr(self.args, "half", False) else torch.float32
        batch["img"] = batch["img"].to(self.device, dtype=dtype, non_blocking=self.device.type == "cuda")
        return batch


# 定义自定义变换：以30%的概率进行颜色反转
custom_transforms = [
    A.InvertImg(p=0.3),
    A.SaltAndPepper(p=0.3, amount=(0.1, 0.2)),  # 模拟拓片上的噪点/盐粒噪声
    # 模拟因年代久远模糊或粗糙度增加
    A.ISONoise(p=0.3, intensity=(0.1, 0.2), color_shift=(0.0, 0.0)),

    # 黑色划痕
    A.Lambda(image=partial(add_random_scratches, num_lines=2, max_thickness=3, color=0), p=0.3),

    # 白色划痕
    A.Lambda(image=partial(add_random_scratches, num_lines=2, max_thickness=3, color=255), p=0.3),

    # 黑色不规则斑点
    A.Lambda(image=partial(add_irregular_blobs, max_blobs=2, radius_range=(5, 15), color=0), p=0.3),

    # 白色不规则斑点
    A.Lambda(image=partial(add_irregular_blobs, max_blobs=2, radius_range=(5, 15), color=255), p=0.3),
]

# 加载预训练分类模型
model = YOLO(MODEL_PATH)

train_args = {
    'data': DATA_DIR,
    'epochs': 3,
    'imgsz': 320,
    'batch': 64,
    'workers': 7,
    'optimizer': 'MuSGD',
    'lr0': 0.005,
    'lrf': 0.1,
    'cos_lr': True,
    'momentum': 0.940,
    'weight_decay': 0.0005,
    'warmup_epochs': 1,
    'patience': 10,
    'save_period': 5,
    'project': OUTPUT_DIR,
    'name': 'ancient_Chinese_characters_classification',
    'exist_ok': True,
    'device': 0,
    'verbose': True,
    'cls_pw': 0.3,
    'dropout': 0.1,
    'close_mosaic': 0,

    # ========== 开启 YOLO 内置增强（增强泛化能力） ==========
    # 自定义变换：颜色反转（Albumentations）
    'augmentations': custom_transforms,
    # 颜色抖动（拓片多为灰度，保留轻微亮度变化即可）
    'hsv_h': 0.01,
    'hsv_s': 0.1,
    'hsv_v': 0.3,        # 较小亮度变化，适应拓片墨色深浅

    # 几何变换
    'degrees': 180.0,    # 旋转角度
    'translate': 0,     # 小幅度平移
    'scale': 0.3,         # 缩放变化
    'shear': 10.0,        # 按指定的角度错切图像
    'fliplr': 0,

    # 随机擦除
    'erasing': 0.3,

    # 混合增强
    'mosaic': 0,        # 小概率 Mosaic
    'mixup': 0,
    'cutmix': 0,
}

# 开始训练（使用自定义 Trainer，Resize 替代 Crop）
results = model.train(trainer=CustomizedTrainer, **train_args)
