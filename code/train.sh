#!/bin/bash
# ============================================================
# 古文字OCR系统 - 训练入口脚本
# 
# 使用方式：bash code/train.sh
# 工作目录：project/
#
# 流程：
#   0. 将比赛官方数据从 data/train/ 迁移到 data/images/det/train/
#      （可选）DET外部数据：殷契文渊甲骨文字检测数据集 → convert_new_det_to_yolo.py
#      （可选）REC外部数据：汉字全息资源应用系统 → download_cropper.py
#   1. 划分 5% 检测验证集 + XML标注转YOLO检测格式
#   2. 裁剪单字符创建识别分类数据集（全部入 rec/train）
#   3. 划分 5% 识别验证集
#   4. 训练检测模型
#   5. 训练识别模型
# ============================================================

set -e  # 遇到错误立即退出

# 获取脚本所在目录，确定项目根目录
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "============================================"
echo "古文字OCR系统 - 训练流水线"
echo "项目根目录: $PROJECT_ROOT"
echo "============================================"

cd "$PROJECT_ROOT"

# 预建必要目录结构（防止 data/ 被清空后下游脚本找不到父目录）
mkdir -p data/images/det/train \
         data/images/det/val \
         data/images/rec/train \
         data/images/rec/val \
         data/labels/det/train \
         data/labels/det/val

# ---- 阶段0：数据准备 ----
echo ""
echo "[阶段0/3] 数据准备与外部数据处理"

# 0.1 将比赛官方数据从 data/train/ 迁移到 data/images/det/train/
echo ""
echo "--- [0.1] 官方数据迁移: data/train/ → data/images/det/train/ ---"
python code/scripts/setup_train_data.py

# 0.2 (可选) DET 外部数据：殷契文渊甲骨文字检测数据集
# 数据来源：殷契文渊（Yin Qi Wen Yuan）公开甲骨文字检测数据集
# 数据格式：JPG图片 + JSON标注（{"img_name": "...", "ann": [[x1,y1,x2,y2,flag],...]}）
# 准备步骤：下载后重命名为 new_det/ → 合并原始 train/val → 保留 img/ 和 label/ 子文件夹 → 放入 private_data/new_det/
# 使用方法：完成上述准备后，取消下面注释执行
# echo ""
# echo "--- [0.2] DET外部数据: 殷契文渊 → YOLO格式 ---"
# python code/scripts/convert_new_det_to_yolo.py

# 0.3 (可选) REC 外部数据：汉字全息资源应用系统
# 数据来源：汉字全息资源应用系统（https://qxk.bnu.edu.cn）
# 下载方式：通过 playwright 浏览器自动化爬取历代字形图片
# 输出位置：data/images/rec/train/{ord(ch)}/
# 注意：需要先安装 playwright 并执行 playwright install chromium
# echo ""
# echo "--- [0.3] REC外部数据: 汉字全息资源应用系统 ---"
# python code/scripts/download_cropper.py

# ---- 阶段1：数据预处理 ----
echo ""
echo "[阶段1/3] 数据预处理"

# 1.1 划分 5% 验证集 + XML标注转YOLO检测格式
# 检测模型的验证集是从 det/train 中移动 5%（不是复制）到 det/val
echo ""
echo "--- [1.1] 划分验证集 + XML → YOLO 检测格式 ---"
python code/scripts/xml_to_yolo_det.py

# 1.2 裁剪单字符创建识别数据集
# det/train 和 det/val 的字符图片全部输出到 rec/train/
# rec/val 由后续 split_val.py 统一划分
echo ""
echo "--- [1.2] 创建识别分类数据集（全部入 rec/train） ---"
python code/scripts/create_cls_data.py

# 1.3 划分识别验证集（从 rec/train 中随机选 5% 移到 rec/val）
echo ""
echo "--- [1.3] 划分识别验证集（5%） ---"
python code/scripts/split_val.py

echo ""
echo "[数据预处理完成]"

# ---- 阶段2：模型训练 ----
echo ""
echo "[阶段2/3] 模型训练 - 检测"

# 2.1 训练检测模型（YOLO26x）
echo ""
echo "--- [2.1] 训练检测模型 ---"
python code/train/train_det.py

echo ""
echo "[阶段3/3] 模型训练 - 识别"

# 2.2 训练识别模型（YOLO26x-cls）
echo ""
echo "--- [2.2] 训练识别模型 ---"
python code/train/train_rec.py

echo ""
echo "============================================"
echo "训练流水线全部完成！"
echo "检测模型输出: output_det/runs/"
echo "识别模型输出: output_rec/runs/"
echo "============================================"
