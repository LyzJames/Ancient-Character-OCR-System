# data/

训练与评测数据目录。

## 目录结构

```
data/
├── images/
│   ├── det/train/    # 检测训练图片 + XML 标注
│   ├── det/val/      # 检测验证图片（从 train 划分 5%）
│   ├── rec/train/    # 识别训练图片（按 ord(ch) 子文件夹分类）
│   └── rec/val/      # 识别验证图片（从 train 划分 5%）
├── labels/           # YOLO 检测标注文件（.txt，自动从 images/ 对应）
│   ├── det/train/
│   └── det/val/
└── eval/             # 推理评测图片（待识别）
```

## 重要约定

- `images/` 目录名**不可修改**，YOLO 自动将路径中的 `images` 替换为 `labels` 定位标注文件
- 检测验证集从 `det/train` 中 `move` 5% 产生（非复制，避免数据泄漏）
- 识别类别子文件夹名 = `ord(ch)`（Unicode 十进制码位值）
- 比赛官方原始数据放入后方可执行训练流程
