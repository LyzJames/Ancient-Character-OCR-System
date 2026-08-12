#!/bin/bash
# ============================================================
# 古文字OCR系统 - 推理入口脚本
# 
# 使用方式：bash code/inference.sh
# 工作目录：project/
#
# 输入：data/eval/ 目录下的图片
# 输出：result/prediction.json
# ============================================================

set -e  # 遇到错误立即退出

# 获取脚本所在目录，确定项目根目录
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "============================================"
echo "古文字OCR系统 - 推理流水线"
echo "项目根目录: $PROJECT_ROOT"
echo "============================================"

cd "$PROJECT_ROOT"

# 检查输入目录
if [ ! -d "data/eval" ]; then
    echo "错误: 输入目录 data/eval/ 不存在"
    exit 1
fi

# 检查模型
if [ ! -f "checkpoint/best_det.pt" ]; then
    echo "错误: 检测模型 checkpoint/best_det.pt 不存在"
    exit 1
fi
if [ ! -f "checkpoint/best_rec.pt" ]; then
    echo "错误: 识别模型 checkpoint/best_rec.pt 不存在"
    exit 1
fi

echo ""
echo "开始推理..."
echo "输入目录: data/eval/"
echo "输出文件: result/prediction.json"

# 运行推理
python code/inference/run_inference.py

# 检查输出
if [ -f "result/prediction.json" ]; then
    echo ""
    echo "推理完成！结果已保存到 result/prediction.json"
else
    echo "错误: 推理输出文件 result/prediction.json 未生成"
    exit 1
fi

echo "============================================"
