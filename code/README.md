# 古文字 OCR 系统

## 项目简介

本项目是一个基于 YOLO 的端到端古文字（甲骨文/拓片文字）OCR 系统，用于参加**第四届世界科学智能大赛古文字识别赛道：少样本跨域古文字识别**比赛。

系统采用**两阶段流水线**架构：

```
输入图片 → 文本检测(YOLO26x) → 裁剪文字区域 → 文字识别(YOLO26x-cls) → JSON输出
```

- **阶段1 - 文本检测**：使用 YOLO26x 检测模型定位图片中的古文字区域
- **阶段2 - 文字识别**：使用 YOLO26x-cls 分类模型将检测到的文字区域识别为对应的 Unicode 字符

---

## 目录结构

```
project/
├── data/                          # 训练数据（比赛官方放入，无需提交）
│   ├── images/                    # ★ 必须叫 images（YOLO自动替换为labels查找标注）
│   │   ├── det/train/             # 检测训练图片
│   │   ├── det/val/               # 检测验证图片
│   │   ├── rec/train/             # 识别训练图片（按 ord(ch) 子文件夹分类）
│   │   └── rec/val/               # 识别验证图片
│   ├── labels/                    # YOLO检测标注文件
│   │   └── det/train/, det/val/
│   └── eval/                      # 推理评测图片
├── processed_data/               # 数据处理输出示例 + 修复说明
│   ├── README.md                  # 标注坐标框手动修复详细说明
│   └── samples/                   # 裁剪输出示例
├── private_data/                  # 外部补充数据
│   ├── README.md                  # 外部数据来源和使用说明
│   └── samples/                   # 外部数据示例图片
├── code/                          # 所有源代码
│   ├── README.md                  # 本文件
│   ├── train.sh                   # 训练入口脚本
│   ├── inference.sh               # 推理入口脚本
│   ├── requirements.txt           # Python依赖列表
│   ├── configs/
│   │   └── data_det.yaml          # 检测数据集配置
│   ├── train/
│   │   ├── train_det.py           # 检测模型训练
│   │   └── train_rec.py           # 识别模型训练
│   ├── inference/
│   │   ├── run_inference.py       # 主推理脚本
│   │   └── utils.py               # 推理工具函数
│   └── scripts/
│       ├── setup_train_data.py    # 官方数据迁移（data/train/ → data/images/det/train/）
│       ├── xml_to_yolo_det.py     # XML→YOLO检测格式 + 5%验证集划分
│       ├── convert_new_det_to_yolo.py  # 殷契文渊外部JSON→YOLO格式
│       ├── create_cls_data.py     # 创建分类数据集（裁剪字符→rec/train）
│       ├── split_val.py           # 划分识别验证集（5%）
│       └── download_cropper.py    # 汉字全息资源系统下载脚本
├── checkpoint/
│   ├── best_det.pt                # 最优检测模型
│   ├── best_rec.pt                # 最优识别模型
│   ├── yolo26x.pt                 # 检测预训练基础模型
│   └── yolo26x-cls.pt             # 识别预训练基础模型
└── result/
    └── prediction.json             # 推理结果输出
```

---

## 环境依赖

训练和推理共用同一环境，请比赛官方按照以下规格准备：

| 项目 | 规格 |
|------|------|
| 云平台 | 阿里云 |
| 实例规格 | ecs.gn7i-c8g1.2xlarge |
| GPU | NVIDIA A10 × 1（24 GB 显存） |
| CPU | 8 核 |
| 内存 | 30 GiB |
| 镜像 | pytorch:2.6.0-gpu-py311-cu126-ubuntu22.04-accl |
| 操作系统 | Ubuntu 22.04 |
| Python | 3.11 |
| PyTorch | 2.6.0 |
| CUDA | 12.6 |

> 此镜像已预装 PyTorch 2.6.0、torchvision、numpy、opencv-python 等基础依赖。

### Python 依赖

| 依赖项 | 版本/说明 | 用途 |
|--------|----------|------|
| PyTorch | 2.6.0（镜像预装） | 深度学习框架 |
| torchvision | 随 PyTorch 预装 | 图像变换 |
| numpy | 随 PyTorch 预装 | 数值计算 |
| opencv-python | 随镜像预装 | 图像处理 |
| ultralytics | 8.4.51 | YOLO 训练/推理框架 |
| Pillow | 最新兼容版本 | 图像读写 |
| scikit-learn | 最新兼容版本 | 评估指标 |
| pandas | 最新兼容版本 | 数据处理 |
| tqdm | 最新兼容版本 | 进度条 |
| albumentations | 2.0.8 | 自定义数据增强 |
| playwright | 可选（仅 download_cropper.py 需要） | 浏览器自动化下载 |
| requests | 可选（仅 download_cropper.py 需要） | HTTP 图片下载 |

安装依赖：
```bash
pip install -r requirements.txt
```

---

## 模型方案

### 检测模型

| 参数 | 值 |
|------|-----|
| 架构 | YOLO26x（YOLOv8 系列检测模型） |
| 任务 | 单类别目标检测 |
| 类别 | `ancient_Chinese_characters` |
| 输入尺寸 | 1024×1024 |
| 预训练权重 | yolo26x.pt |
| 训练轮数 | 50 epochs |
| 批次大小 | 4 |
| 优化器 | MuSGD（momentum=0.945, weight_decay=0.0005） |
| 学习率 | lr0=0.0008, lrf=0.125, 余弦退火 |

### 识别模型

| 参数 | 值 |
|------|-----|
| 架构 | YOLO26x-cls（YOLOv8 系列分类模型） |
| 任务 | 单字符分类，类别名为 Unicode 十进制码位值 |
| 输入尺寸 | 320×320（Letterbox 等比缩放 + 黑边填充） |
| 预训练权重 | yolo26x-cls.pt |
| 训练轮数 | 100 epochs |
| 批次大小 | 64 |
| 优化器 | MuSGD（momentum=0.940, weight_decay=0.0005） |
| 学习率 | lr0=0.005, lrf=0.1, 余弦退火 |
| 正则化 | Dropout=0.1, 类别权重偏置=0.3 |

### 数据增强策略（检测+识别共用）

| 增强类型 | 配置 |
|----------|------|
| 颜色反转 | InvertImg（30% 概率） |
| 椒盐噪声 | SaltAndPepper（30% 概率） |
| ISO 噪声 | ISONoise（30% 概率） |
| 划痕模拟 | 黑色+白色直线划痕（30% 概率） |
| 斑点模拟 | 黑色+白色不规则斑点（30% 概率） |
| 几何变换 | 旋转 ±180°、缩放 ±30%、错切 ±10°、平移 ±10% |
| 颜色抖动 | HSV: H=0.01, S=0.1, V=0.3 |
| 混合增强 | MixUp（0.2 概率，仅检测） |
| 随机擦除 | RandomErasing（30% 概率，仅识别） |

### 数据来源

1. **比赛官方数据**（主要来源）：第四届世界科学智能大赛古文字识别赛道官方数据集
   - 格式：图片（PNG）+ XML 标注（含字符坐标框和文字内容）
   - 处理流程：`setup_train_data.py` 迁移 → `xml_to_yolo_det.py` 转换

2. **DET 外部数据 — 殷契文渊甲骨文字检测数据集**：
   - 来源：殷契文渊（Yin Qi Wen Yuan）公开甲骨文字检测数据集
   - 数据量：约 9,823 张图片，9,134 个 JSON 标注文件
   - 数据准备：下载后重命名文件夹为 `new_det`，合并原始 train/val 分区 → 仅保留 `img/`（图片）和 `label/`（JSON 标注）两个子文件夹，整体放入 `private_data/new_det/`
   - 格式：图片（JPG）+ JSON 标注（`{"img_name": "...", "ann": [[x1,y1,x2,y2,flag],...]}`）
   - 筛选条件：图片最长边 > 800px，所有标注校验位（flag）必须为 1.0（甲骨字）
   - 处理脚本：`code/scripts/convert_new_det_to_yolo.py` → 输出到 `data/images/det/train/` + `data/labels/det/train/`

3. **REC 外部数据 — 汉字全息资源应用系统**：
   - 来源：汉字全息资源应用系统（https://qxk.bnu.edu.cn）
   - 数据类型：历代汉字字形图片（含古文字阶段字形）
   - 下载方式：通过 Playwright 浏览器自动化爬取，按字符搜索并下载各类字形
   - 输出：`data/images/rec/train/{ord(ch)}/`，按 Unicode 码位分文件夹
   - 处理脚本：`code/scripts/download_cropper.py`（需安装 playwright + chromium）

---

## 使用说明

### 训练流程

完整训练流程分为数据准备、数据预处理和模型训练三个步骤：

#### 第一步：数据准备

比赛官方会将初始训练集放入 `data/train/` 目录：

```bash
# 0.1 官方数据迁移：data/train/ → data/images/det/train/
#     完成后自动删除空的 data/train/
python code/scripts/setup_train_data.py

# 0.2 (可选) DET 外部数据：殷契文渊甲骨文字检测数据集
#     将图片和 JSON 标注放入 private_data/ 目录后执行
python code/scripts/convert_new_det_to_yolo.py

# 0.3 (可选) REC 外部数据：汉字全息资源应用系统
#     需安装 playwright: pip install playwright && playwright install chromium
python code/scripts/download_cropper.py
```

#### 第二步：数据预处理

```bash
# 1. 划分 5% 验证集（move，不是 copy）+ XML标注转YOLO检测格式
#    生成 data/labels/det/ 下的 .txt 标注文件
python code/scripts/xml_to_yolo_det.py

# 2. 裁剪单字符图片创建识别数据集
#    det/train 和 det/val 的字符全部输出到 rec/train/
#    （rec/val 由下一步划分）
python code/scripts/create_cls_data.py

# 3. 划分识别验证集（从 rec/train 移动 5% 到 rec/val）
python code/scripts/split_val.py
```

#### 第三步：模型训练

```bash
# 检测模型训练
python code/train/train_det.py

# 识别模型训练
python code/train/train_rec.py
```

或者通过训练入口脚本一键执行：

```bash
bash code/train.sh
```

#### 训练完成后：手动复制最优权重

YOLO 训练完成后，最优权重自动保存在 `checkpoint/` 下的深层运行目录中：

- 检测：`checkpoint/runs_det/ancient_Chinese_character_detection/weights/best.pt`
- 识别：`checkpoint/runs_rec/ancient_Chinese_characters_classification/weights/best.pt`

但推理脚本直接从 `checkpoint/` 根目录读取固定文件名，因此需要**手动挑选并复制**你认为最优的权重：

```bash
# 将检测最优权重复制到推理所期望的位置
cp checkpoint/runs_det/ancient_Chinese_character_detection/weights/best.pt checkpoint/best_det.pt

# 将识别最优权重复制到推理所期望的位置
cp checkpoint/runs_rec/ancient_Chinese_characters_classification/weights/best.pt checkpoint/best_rec.pt
```

> **注意**：YOLO 在训练过程中会按 `save_period` 周期保存中间权重（如 `epoch10.pt`、`epoch20.pt` 等），运行时目录中还可能包含 `last.pt`（最后一轮权重）。如果某个中间 epoch 效果更好，请将那个 `.pt` 文件复制并重命名为 `best_det.pt` / `best_rec.pt`，替换掉默认的 `best.pt`。

### 推理流程

```bash
# 将待识别图片放入 data/eval/ 目录，然后执行：
python code/inference/run_inference.py

# 或使用入口脚本：
bash code/inference.sh
```

- **输入**：`data/eval/` 目录下的 PNG/JPG/JPEG 图片
- **输出**：`result/prediction.json`

### 输出格式

```json
{
  "图片文件名（不含扩展名）": [
    {
      "bbox": [x, y, w, h],
      "text": "识别的字符"
    }
  ]
}
```

### 可调推理参数

在 `code/inference/run_inference.py` 中可调整：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `DET_CONF_THRESHOLD` | 0.3 | 检测置信度阈值 |
| `DET_IOU_THRESHOLD` | 0.4 | 检测 NMS IoU 阈值 |
| `DET_IMGSZ` | 1024 | 检测模型输入尺寸 |
| `REC_CONF_THRESHOLD` | 0.8 | 识别置信度阈值 |
| `REC_TARGET_SIZE` | 320 | 识别模型输入尺寸 |

---

## 注意事项

1. **YOLO 命名约定**：`data/` 下的 `images/` 目录不能改名，YOLO 会自动将路径中的 `images` 替换为 `labels` 查找标注文件。
2. **路径**：所有代码中的路径均使用相对路径，通过脚本自身位置自动检测项目根目录。
3. **权重文件**：训练完成后必须手动将最优权重复制并重命名为 `checkpoint/best_det.pt` 和 `checkpoint/best_rec.pt`，详见上方"训练完成后：手动复制最优权重"一节。
4. **数据修复**：训练数据中部分 XML 标注的坐标框已手动修复，详见 `processed_data/README.md`。
5. **外部数据**：外部补充数据的说明和示例见 `private_data/README.md`。
