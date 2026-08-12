# 外部补充数据说明 - private_data/

## 概述

除了比赛官方提供的训练数据外，本方案使用了以下外部补充数据来增强模型训练效果。

---

## 数据来源一：汉字全息资源应用系统

### 来源
- 网站：https://qxk.bnu.edu.cn
- 数据内容：历代字形图片（jw-cropper / tp-zb-cropper）

### 数据总量
- 下载脚本：`code/scripts/download_cropper.py`
- 每个字符每种类型最多下载 3 张
- 下载的图片按 Unicode 码位值的子文件夹分类存储

### 使用策略
- 图片作为识别模型的补充训练数据
- 直接放入 `data/images/rec/train/{ord(ch)}/` 对应子文件夹中

### 数据示例
- 见 `samples/` 目录下的图片示例

---

## 数据来源二：殷契文渊甲骨文字检测数据集

### 来源
- 殷契文渊（Yin Qi Wen Yuan）公开甲骨文字检测数据集
- 包含 9,823 张 JPG 图片和 9,134 个 JSON 标注文件
- 用于增强检测模型对甲骨文字区域的定位能力

### 数据准备
1. 从殷契文渊下载甲骨文字检测数据集
2. 将下载的文件夹重命名为 `new_det`
3. 原始数据集分 train/val 子文件夹，需将二者合并：
   - 所有 JPG 图片 → `new_det/img/`
   - 所有 JSON 标注 → `new_det/label/`
4. 将整个 `new_det/` 文件夹放入 `private_data/` 下
5. 最终结构：
   ```
   private_data/
   └── new_det/
       ├── img/       ← 9,823 张 JPG 图片
       └── label/     ← 9,134 个 JSON 标注
   ```

### 数据格式
- **图片**：JPG 格式的古文字图像
- **标注**：JSON 格式，每张图片对应一个 JSON 文件
  ```json
  {
    "img_name": "图像文件名",
    "ann": [[x1, y1, x2, y2, flag], ...]
  }
  ```
  其中 `flag` 字段表示字符类型（1.0 = 甲骨字）

### 使用策略
- 通过 `code/scripts/convert_new_det_to_yolo.py` 脚本处理
- 筛选条件：
  - 图片最长边 > 800 像素
  - 仅使用标注校验位全部为 1.0（甲骨字）的数据
- 转换后的标注为 YOLO 检测格式，直接放入 `data/labels/det/train/`
- 对应图片复制到 `data/images/det/train/`

### 数据示例
- 见 `samples/` 目录下的图片示例

---

## 注意事项

- 由于外部数据量较大（new_det 近万张图片），本提交仅提供少量示例和数据说明文档
- 完整的外部数据可在实际训练环境中通过对应脚本重新处理
- 所有外部数据的使用均遵循相关版权和学术研究规范
