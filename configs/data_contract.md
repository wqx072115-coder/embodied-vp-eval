# 全组数据与模块接口契约（Data Contract）

为确保 4 位成员在不同 GPU 机器上完全并行开发、最终零障碍合并，请严格遵守以下文件命名与 JSON 字段协议。

---

## 1. 主样本索引：`configs/samples.json`（提交至 GitHub）

由 `scripts/data/download_erqa.py` 生成。所有下游脚本**必须且仅从该文件读取样本列表**。

```json
[
  {
    "question_id": "erqa_0001",
    "question_type": "Trajectory Reasoning",
    "question": "Which trajectory safely reaches the red mug? A. ... B. ... C. ... D. ...",
    "answer": "B",
    "num_images": 1,
    "image_paths": [
      "raw_images/erqa_0001_0.jpg"
    ],
    "visual_indices": [0]
  }
]
```

> **路径规范**：`image_paths` 统一存储相对于 `${PROJ_DATA_DIR}` 的相对路径，禁止写入个人机器的绝对路径。

---

## 2. 语义分割输出契约（`scripts/seg/`）

### 2.1 渲染图缓存目录（不提交 Git，存放在 `${PROJ_DATA_DIR}/cache/seg/`）
- 全图稀疏 SoM：`cache/seg/som_sparse/{question_id}_{img_idx}.jpg`
- 全图密集 SoM：`cache/seg/som_dense/{question_id}_{img_idx}.jpg`
- 定位引导局部 SoM：`cache/seg/local_som/{question_id}_{img_idx}.jpg`

### 2.2 轻量元数据索引（可提交 Git：`results/meta/seg_meta_{mode}.json`）
```json
{
  "erqa_0001": {
    "mode": "som_dense",
    "images": [
      {
        "img_idx": 0,
        "output_rel_path": "cache/seg/som_dense/erqa_0001_0.jpg",
        "num_masks": 28,
        "coverage_ratio": 0.84,
        "mask_summary": "Detected 28 labeled regions covering 84% of frame."
      }
    ]
  }
}
```

---

## 3. 视觉定位输出契约（`scripts/grounding/`）

### 3.1 渲染图缓存目录（存放在 `${PROJ_DATA_DIR}/cache/grounding/`）
- 带定位框原图：`cache/grounding/boxed/{question_id}_{img_idx}.jpg`
- 目标局部放大图（Top-1 最高置信度目标）：`cache/grounding/crops/{question_id}_{img_idx}_top1.jpg`

### 3.2 轻量坐标索引（**必须提交 Git**：`results/meta/grounding_boxes.json`）
供语义分割模块生成 `local_som` 以及 VLM 推理注入文本坐标提示：
```json
{
  "erqa_0001": {
    "query_phrases": ["red mug", "robot gripper"],
    "images": [
      {
        "img_idx": 0,
        "boxed_rel_path": "cache/grounding/boxed/erqa_0001_0.jpg",
        "crop_rel_path": "cache/grounding/crops/erqa_0001_0_top1.jpg",
        "width": 640,
        "height": 480,
        "detections": [
          {
            "label": "red mug",
            "score": 0.78,
            "bbox_xyxy_norm": [0.42, 0.51, 0.58, 0.73]
          }
        ]
      }
    ]
  }
}
```

> **坐标规范**：`bbox_xyxy_norm` 统一为归一化坐标 `[x1, y1, x2, y2]`（范围 `[0.0, 1.0]`），与图片分辨率解耦。

---

## 4. VLM 评测预测结果契约（`results/preds_{model_tag}_{mode}.jsonl`）

每行一条 JSON 记录（支持断点续跑，轻量文本可直接提交 Git）：
```json
{
  "question_id": "erqa_0001",
  "question_type": "Trajectory Reasoning",
  "mode": "local_som",
  "model_tag": "qwen25-vl-7b",
  "gt_answer": "B",
  "pred_answer": "B",
  "is_correct": true,
  "raw_response": "Step 1: ... Final Answer: B",
  "latency_sec": 1.42
}
```
