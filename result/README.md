# result/

推理结果输出目录。

## 内容

| 文件 | 说明 |
|------|------|
| `prediction.json` | 最终识别结果，由 `code/inference/run_inference.py` 生成 |

## 输出格式

```json
{
  "图片文件名（不含扩展名）": [
    { "bbox": [x, y, w, h], "text": "识别字符" }
  ]
}
```

## 生成方式

```bash
bash code/inference.sh
# 或
python code/inference/run_inference.py
```

> 每次推理会覆盖 `prediction.json`，如需保留历史结果请手动备份。
