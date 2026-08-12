# 古文字 OCR 系统

> 基于 YOLO 的端到端古文字（甲骨文/拓片文字）OCR 系统  
> 参赛项目：**第四届世界科学智能大赛 — 古文字识别赛道：少样本跨域古文字识别**

---

## 项目简介

本项目实现了一个针对古文字（甲骨文、拓片文字等）的端到端光学字符识别（OCR）系统。系统采用**两阶段流水线（Two-Stage Pipeline）**架构，先定位后识别：

```
输入图片 → 文本检测 (YOLO26x) → 裁剪文字区域 → 文字识别 (YOLO26x-cls) → JSON 输出
```

- **阶段1 — 文本检测（Detection）**：使用 YOLO26x 检测模型定位图片中所有古文字区域，输出包围盒坐标 `[x, y, w, h]`
- **阶段2 — 文字识别（Recognition）**：使用 YOLO26x-cls 分类模型将裁剪出的文字区域识别为对应的 Unicode 字符

### 核心特点

| 维度 | 说明 |
|------|------|
| **三方数据融合** | 比赛官方数据 + 殷契文渊甲骨文检测数据集 + 汉字全息资源系统字形数据 |
| **自定义数据增强** | 针对拓片/甲骨文特点设计颜色反转、划痕、斑点、椒盐/ISO 噪声等增强 |
| **Letterbox 预处理** | 识别模型采用等比缩放+黑边填充，避免字符拉伸形变 |
| **自定义 NMS** | 推理阶段使用基于重叠面积比的二次 NMS 过滤重复检测框 |
| **FP16 推理** | 模型融合 Conv+BN 层后转半精度，加速推理 |
| **跨模型 pickle 兼容** | 推理时自动注册训练阶段的自定义类，确保 checkpoint 正常加载 |

---

## 目录结构

```
project/
├── README.md                          # ← 本文件（项目总说明）
├── data/                              # 训练与评测数据（比赛官方数据放入此处）
│   ├── images/                        # ★ 目录名固定（YOLO 自动替换 images→labels 查找标注）
│   │   ├── det/train/                 # 检测训练图片 + XML 标注
│   │   ├── det/val/                   # 检测验证图片（从 train 中划分 5%）
│   │   ├── rec/train/                 # 识别训练图片（按 ord(ch) 子文件夹分类）
│   │   └── rec/val/                   # 识别验证图片（从 train 中划分 5%）
│   ├── labels/                        # YOLO 检测标注文件（.txt 格式）
│   │   ├── det/train/
│   │   └── det/val/
│   └── eval/                          # 推理评测图片
│
├── processed_data/                    # 数据处理输出示例 + 坐标修复说明
│   ├── README.md                      # 标注坐标框手动修复详细说明
│   └── samples/                       # 裁剪字符示例图片
│
├── private_data/                      # 外部补充数据（不随提交上传）
│   ├── README.md                      # 外部数据来源和使用说明
│   └── samples/                       # 外部数据示例图片
│
├── code/                              # 所有源代码
│   ├── README.md                      # 代码模块详细说明
│   ├── train.sh                       # 训练入口脚本（一键执行全流程）
│   ├── inference.sh                   # 推理入口脚本
│   ├── requirements.txt               # Python 依赖列表
│   ├── configs/
│   │   └── data_det.yaml              # 检测数据集 YOLO 配置
│   ├── train/
│   │   ├── train_det.py               # 检测模型训练
│   │   └── train_rec.py               # 识别模型训练（含自定义 Dataset/Trainer/Validator）
│   ├── inference/
│   │   ├── run_inference.py           # 主推理脚本
│   │   └── utils.py                   # 推理工具函数（预处理、后处理、模型加载）
│   └── scripts/
│       ├── setup_train_data.py        # 官方数据迁移（data/train/ → data/images/det/train/）
│       ├── xml_to_yolo_det.py         # XML 标注 → YOLO 检测格式 + 5% 验证集划分
│       ├── convert_new_det_to_yolo.py # 殷契文渊外部 JSON → YOLO 格式
│       ├── create_cls_data.py         # 创建识别分类数据集（裁剪字符 → rec/train）
│       ├── split_val.py               # 划分识别验证集（5%）
│       ├── download_cropper.py        # 汉字全息资源系统字形下载脚本
│       └── rec_train_char_map.json    # 识别训练字符映射表
│
├── checkpoint/                        # 模型权重文件
│   ├── best_det.pt                    # ★ 最优检测模型（训练后手动复制至此）
│   ├── best_rec.pt                    # ★ 最优识别模型（训练后手动复制至此）
│   ├── yolo26x.pt                     # YOLO26x 检测预训练基础权重
│   ├── yolo26x-cls.pt                 # YOLO26x-cls 识别预训练基础权重
│   └── yolo26n.pt                     # AMP 检查用轻量模型（防外网下载）
│
└── result/                            # 推理结果输出
    └── prediction.json                # 最终识别结果
```

---

## 环境依赖

### 硬件与系统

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

> 该镜像已预装 PyTorch 2.6.0、torchvision、numpy、opencv-python 等基础依赖。

### Python 依赖

| 依赖项 | 版本 | 用途 |
|--------|------|------|
| `ultralytics` | 8.4.51 | YOLO 训练/推理框架 |
| `Pillow` | latest | 图像读写 |
| `scikit-learn` | latest | 评估指标 |
| `pandas` | latest | 数据处理 |
| `tqdm` | latest | 进度条 |
| `albumentations` | 2.0.8 | 自定义数据增强 |
| `playwright` | 可选 | 浏览器自动化（仅 `download_cropper.py` 需要） |
| `requests` | 可选 | HTTP 下载（仅 `download_cropper.py` 需要） |

**安装命令：**

```bash
pip install -r code/requirements.txt
```

---

## 模型方案

### 检测模型

| 参数 | 值 | 说明 |
|------|-----|------|
| 架构 | YOLO26x（YOLOv8 检测分支） | 高精度大模型 |
| 任务类型 | 单类别目标检测 | 仅 `ancient_Chinese_characters` 一类 |
| 输入尺寸 | 1024 × 1024 | 大尺寸保留古文细节 |
| 预训练权重 | `yolo26x.pt` | ImageNet 预训练 |
| 训练轮数 | 50 epochs | — |
| 批次大小 | 4 | 受限于 24GB 显存 + 1024 尺寸 |
| 优化器 | MuSGD | momentum=0.945, weight_decay=0.0005 |
| 学习率 | lr0=0.0008, lrf=0.125 | 余弦退火调度 |
| Early Stopping | patience=10 | — |
| 损失权重 | box=9.83, cls=0.5, dfl=0.96 | — |

### 识别模型

| 参数 | 值 | 说明 |
|------|-----|------|
| 架构 | YOLO26x-cls（YOLOv8 分类分支） | 高精度大模型 |
| 任务类型 | 单字符分类 | 类别名为 Unicode 十进制码位值 |
| 输入尺寸 | 320 × 320 | Letterbox 等比缩放 + 黑边填充 |
| 预训练权重 | `yolo26x-cls.pt` | ImageNet 预训练 |
| 训练轮数 | 100 epochs | — |
| 批次大小 | 64 | — |
| 优化器 | MuSGD | momentum=0.940, weight_decay=0.0005 |
| 学习率 | lr0=0.005, lrf=0.1 | 余弦退火调度 |
| 正则化 | Dropout=0.1, cls_pw=0.3 | 类别权重偏置 |
| Early Stopping | patience=10 | — |

### 自定义识别预处理（Letterbox）

与 YOLO 默认的 `RandomResizedCrop` 不同，本方案自定义了 `LetterboxResize` 预处理类：

1. **等比缩放**：保持字符宽高比，避免拉伸形变
2. **黑边填充**：居中放置，四周补 0
3. 训练时在 Letterbox 后接 `RandomAffine`（旋转 ±180°、缩放 ±30%、错切 ±10°）
4. 推理时仅做 Letterbox + Normalize

---

## 数据增强策略

针对古文字拓片/甲骨文图片的特点（墨迹深浅不一、年代久远损伤、噪点多），设计了多层次数据增强：

### 检测模型增强

| 增强类型 | 配置 | 概率 |
|----------|------|------|
| **颜色反转（InvertImg）** | 黑白反转，模拟拓片阴阳文 | 30% |
| **椒盐噪声（SaltAndPepper）** | amount=(0.1, 0.2)，模拟拓片噪点 | 30% |
| **ISO 噪声（ISONoise）** | intensity=(0.1, 0.2)，模拟年代模糊 | 30% |
| **黑色划痕** | 1~5 条随机直线，thickness≤3px | 30% |
| **白色划痕** | 同上，白色 | 30% |
| **黑色斑点** | 1~5 个不规则多边形斑点 | 30% |
| **白色斑点** | 同上，白色 | 30% |
| **旋转** | ±180° | — |
| **缩放** | 0.7× ~ 1.3× | — |
| **错切** | ±10° | — |
| **平移** | ±10% | — |
| **颜色抖动** | H=0.01, S=0.1, V=0.3 | — |
| **MixUp** | 混合两张图 | 20% |

### 识别模型增强

| 增强类型 | 配置 | 概率 |
|----------|------|------|
| 同上所有 Albumentations 增强 | 划痕/斑点线数减为 2 | 30% |
| **随机擦除（RandomErasing）** | 模拟文字局部缺失 | 30% |
| **几何变换** | Letterbox + RandomAffine（±180°旋转等） | — |

---

## 数据来源

### 1. 比赛官方数据（主要来源）

- **来源**：第四届世界科学智能大赛古文字识别赛道官方数据集
- **格式**：PNG 图片 + UTF-16 编码 XML 标注（含字符坐标框 `position` 和文字内容）
- **处理**：`setup_train_data.py` 迁移 → `xml_to_yolo_det.py` 转为 YOLO 格式

### 2. 殷契文渊甲骨文字检测数据集（DET 外部数据）

- **来源**：殷契文渊（Yin Qi Wen Yuan）公开数据集
- **数据量**：约 9,823 张 JPG 图片 + 9,134 个 JSON 标注
- **格式**：`{"img_name": "...", "ann": [[x1, y1, x2, y2, flag], ...]}`
- **筛选条件**：图片最长边 > 800px，flag 全部为 1.0（甲骨字）
- **处理脚本**：`code/scripts/convert_new_det_to_yolo.py`

### 3. 汉字全息资源应用系统（REC 外部数据）

- **来源**：[汉字全息资源应用系统](https://qxk.bnu.edu.cn)
- **内容**：历代汉字字形图片（含古文字阶段字形）
- **下载方式**：`download_cropper.py` 通过 Playwright 浏览器自动化爬取
- **输出**：按 `ord(ch)` 码位值分文件夹存入 `data/images/rec/train/`

### 标注数据修复

原始训练数据中部分 XML 标注的坐标框存在偏移/比例问题（不同分辨率下标注导致），已手动修复：

- 通过坐标可视化排查偏移图片
- 计算缩放比例（一般为 1.43x）校正坐标
- 回写 UTF-16 编码的 XML 文件
- 详见 `processed_data/README.md`

---

## 使用说明

### 训练流程

完整训练流程分为 **数据准备 → 数据预处理 → 模型训练 → 手动复制权重** 四个步骤。

#### 第一步：数据准备

```bash
# 1. 官方数据迁移：data/train/ → data/images/det/train/
python code/scripts/setup_train_data.py

# 2. （可选）DET 外部数据：殷契文渊甲骨文字检测数据集
#     先将数据放入 private_data/new_det/，然后执行：
python code/scripts/convert_new_det_to_yolo.py

# 3. （可选）REC 外部数据：汉字全息资源应用系统
#     需要先安装 playwright: pip install playwright && playwright install chromium
python code/scripts/download_cropper.py
```

#### 第二步：数据预处理

```bash
# 1. 划分 5% 检测验证集 + XML → YOLO 标注格式
python code/scripts/xml_to_yolo_det.py

# 2. 裁剪单字符创建识别分类数据集（det/train + det/val → rec/train）
python code/scripts/create_cls_data.py

# 3. 划分 5% 识别验证集
python code/scripts/split_val.py
```

#### 第三步：模型训练

```bash
# 检测模型训练
python code/train/train_det.py

# 识别模型训练
python code/train/train_rec.py
```

或者一键执行：

```bash
bash code/train.sh
```

#### 第四步：手动复制最优权重

YOLO 训练完成后，最优权重保存在深层目录中，需手动复制到 `checkpoint/` 根目录：

```bash
# 检测模型
cp checkpoint/runs_det/ancient_Chinese_character_detection/weights/best.pt checkpoint/best_det.pt

# 识别模型
cp checkpoint/runs_rec/ancient_Chinese_characters_classification/weights/best.pt checkpoint/best_rec.pt
```

> **注意**：YOLO 会按 `save_period=5` 周期保存中间权重（`epoch5.pt`、`epoch10.pt` 等）和 `last.pt`。如果中间某个 epoch 效果更好，请选择该 `.pt` 文件重命名为 `best_det.pt` / `best_rec.pt`。

### 推理流程

```bash
# 将待识别图片放入 data/eval/ 目录
bash code/inference.sh

# 或直接运行 Python 脚本
python code/inference/run_inference.py
```

- **输入**：`data/eval/` 目录下的 PNG / JPG / JPEG 图片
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

- `bbox`：水平矩形框，格式为 `[左上x, 左上y, 宽度, 高度]`，均为原始图像像素坐标
- `text`：识别出的单个 Unicode 古文字字符

### 可调推理参数

在 `code/inference/run_inference.py` 中可调整以下参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `DET_CONF_THRESHOLD` | 0.3 | 检测置信度阈值 |
| `DET_IOU_THRESHOLD` | 0.4 | 检测 NMS IoU 阈值 |
| `DET_IMGSZ` | 1024 | 检测模型输入尺寸 |
| `REC_CONF_THRESHOLD` | 0.8 | 识别置信度阈值，低于此值静默丢弃 |
| `REC_TARGET_SIZE` | 320 | 识别模型输入尺寸 |

---

## 推理管线详解

```
┌──────────────────────────────────────────────────────────────┐
│                      run_inference.py                        │
├──────────────────────────────────────────────────────────────┤
│  1. 加载图片 (data/eval/)                                    │
│         ↓                                                    │
│  2. 检测模型 (YOLO26x, imgsz=1024, conf≥0.3)               │
│     · YOLO 内置 NMS (IoU≥0.4)                               │
│     · 自定义二次 NMS (重叠面积 > 较小框 50% 则去重)          │
│         ↓                                                    │
│  3. 检测框有效性验证 (validate_box)                          │
│     · 边界钳制到图片范围内                                    │
│     · 过滤 w≤0 或 h≤0 的无效框                               │
│         ↓                                                    │
│  4. 裁剪文字区域 (crop_image)                                │
│     · 根据 bbox 从原图裁剪                                    │
│     · 转为 PIL Image (RGB)                                   │
│         ↓                                                    │
│  5. 识别预处理 (Letterbox → 320×320)                        │
│     · 等比缩放 + 黑边居中填充                                 │
│     · 归一化 mean=0, std=1                                   │
│         ↓                                                    │
│  6. 识别模型 (YOLO26x-cls, FP16)                            │
│     · 批量推理，softmax + argmax 取 Top-1                    │
│     · conf < 0.8 的低置信度框静默丢弃                        │
│         ↓                                                    │
│  7. 类别索引 → Unicode 字符                                  │
│     · model.names[idx] = Unicode 十进制码位                   │
│     · chr(int(id_str)) → 实际字符                            │
│         ↓                                                    │
│  8. 输出 prediction.json                                     │
└──────────────────────────────────────────────────────────────┘
```

---

## 技术细节与设计决策

### 为什么选择 YOLO 做分类识别？

1. **统一框架**：检测和识别共用 ultralytics 生态，降低工程复杂度
2. **YOLO26x-cls 的泛化能力**：大模型参数量充足，适合少样本古文字场景
3. **类别名即 Unicode 码位**：`model.names[idx] = str(ord(ch))`，字符映射无需额外查表

### 为什么自定义 Letterbox 替代 RandomResizedCrop？

YOLO 分类默认使用 `RandomResizedCrop`，会随机裁剪+拉伸到固定尺寸。但古文字笔画精细，拉伸会造成严重形变。`LetterboxResize` 等比缩放后居中填充黑边，保留字符原始宽高比。

### 自定义 NMS 策略

YOLO 内置 NMS 后额外增加一轮基于重叠面积比的过滤：两框重叠面积超过较小框面积的 50% 时，保留置信度更高的框，丢弃低置信度框。这有效去除了同一字符的重复检测。

### FP16 推理加速

加载模型后先 `model.fuse()` 融合 Conv+BN 层，再 `model.half()` 将权重转为 FP16。在 A10 GPU 上推理速度提升约 2×，精度损失可忽略。

### Checkpoint 反序列化兼容

训练脚本中定义了自定义类（`CustomizedDataset`、`LetterboxResize` 等）。推理时 `utils.py` 的 `_register_training_classes()` 将这些类注册到 `__main__` 模块，确保 `pickle` 能正确反序列化训练保存的 checkpoint。

---

## 注意事项

1. **YOLO 目录命名约定**：`data/` 下的 `images/` 不能改名，YOLO 自动将路径中的 `images` 替换为 `labels` 查找标注文件
2. **路径自动检测**：所有脚本通过 `__file__` 自动定位项目根目录，无需手动配置绝对路径
3. **权重文件**：训练完成后必须手动将最优权重复制到 `checkpoint/best_det.pt` 和 `checkpoint/best_rec.pt`
4. **数据修复**：部分 XML 标注的坐标框已手动修复，详见 `processed_data/README.md`
5. **外部数据**：外部补充数据的来源和使用说明见 `private_data/README.md`
6. **运行顺序**：脚本按依赖顺序执行，`xml_to_yolo_det.py` 必须在 `create_cls_data.py` 之前运行
7. **验证集划分**：使用 `move` 而非 `copy`，避免训练时验证数据泄漏（小样本类别除外）

---

## 文件清单与依赖关系

```
训练数据流:
  setup_train_data.py          ← 第1步：数据迁移
       ↓
  (convert_new_det_to_yolo.py) ← 可选：殷契文渊外部数据
       ↓
  xml_to_yolo_det.py           ← 第2步：XML→YOLO + 划分验证集
       ↓
  create_cls_data.py           ← 第3步：裁剪字符 → rec/train
       ↓
  split_val.py                 ← 第4步：划分识别验证集
       ↓
  train_det.py + train_rec.py ← 第5步：模型训练

推理数据流:
  run_inference.py
       ├─ utils.py (load_models → detect_texts → crop_image → preprocess_recognition → recognize_texts)
       ├─ checkpoint/best_det.pt
       └─ checkpoint/best_rec.pt
            ↓
       result/prediction.json
```

---

## 许可与声明

- 本项目为学术竞赛参赛方案，仅供研究和学习参考
- 外部数据（殷契文渊、汉字全息资源系统）的使用遵循相关版权和学术研究规范
- 比赛官方数据的版权归第四届世界科学智能大赛组委会所有
