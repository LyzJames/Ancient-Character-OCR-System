# checkpoint/

模型权重存储目录。

## 文件说明

| 文件 | 类型 | 说明 |
|------|------|------|
| `yolo26x.pt` | 预训练权重 | YOLO26x 检测基础模型 |
| `yolo26x-cls.pt` | 预训练权重 | YOLO26x-cls 分类基础模型 |
| `yolo26n.pt` | 辅助权重 | AMP 检查用轻量模型（防外网下载） |
| `best_det.pt` | ★ 推理权重 | 最优检测模型（训练后手动复制） |
| `best_rec.pt` | ★ 推理权重 | 最优识别模型（训练后手动复制） |
| `runs_det/` | 训练输出 | 检测训练运行时目录（自动生成） |
| `runs_rec/` | 训练输出 | 识别训练运行时目录（自动生成） |

## 训练后操作

YOLO 训练结束后，最优权重位于深层目录中，需手动复制：

```bash
# 检测模型
cp checkpoint/runs_det/ancient_Chinese_character_detection/weights/best.pt checkpoint/best_det.pt

# 识别模型
cp checkpoint/runs_rec/ancient_Chinese_characters_classification/weights/best.pt checkpoint/best_rec.pt
```

> 训练过程中会按 `save_period=5` 保存中间权重（如 `epoch10.pt`）。如果中间 epoch 效果更优，可选择对应文件重命名为 `best_det.pt` / `best_rec.pt`。
