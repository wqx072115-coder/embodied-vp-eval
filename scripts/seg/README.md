# 语义分割模块（SAM 2.1 / SoM 视觉提示）

## 模块职责
1. 生成两档掩码数量的全图 Set-of-Mark（`som_sparse` / `som_dense`），用于研究**全图掩码过载诱发视觉混淆幻觉**；
2. 结合 `results/meta/grounding_boxes.json` 生成只在目标框 ROI 内叠加掩码的 `local_som`。

## 实验定义（S1 起）

- **共享候选池**：每张图只跑一次 SAM2 自动分割（`points_per_crop` 固定），`som_sparse`、`som_dense`、`local_som` 都从同一个池子取掩码。
- **稀疏/密集只差“保留数量”**：排序规则统一为 `面积降序 → 左上角 y → x → 原始顺序`；
  - `som_sparse` 最多 **12** 个；
  - `som_dense` 最多 **35** 个；
  - 12/35 是上限，不足不补；面积 < 32 px 的掩码不渲染、不计数。
- **`local_som`**：全图池 → 保留与 ROI 重叠面积 ≥ 掩码面积 25% 的掩码 → 裁剪到 ROI；标签也限制在所属 ROI 框内。
- **SAM2 参数显式记录**：`points_per_crop`（默认 32，有效网格点为 `points_per_crop²`，单 crop）、`points_per_batch`、`pred_iou_thresh`、`stability_score_thresh` 全部可由 CLI 指定并写入审计文件。
  旧代码里的 `points_per_side` 在 transformers mask-generation pipeline 中**不存在**，只被打印，已移除。

## 三种输出

| 模式 | 内容 | 需要 grounding JSON |
|---|---|---|
| `som_sparse` | 全图，≤12 掩码 | 否 |
| `som_dense` | 全图，≤35 掩码 | 否 |
| `local_som` | ROI 内掩码 | 是 |
| `both` | **一次池子同时产出 sparse + dense** | 否 |
| `all` | 一次池子产出三种模式 | 是 |

`both` 用于正式全图实验：无需等定位同学，也不会有 synthetic 数据混入。

## 候选池持久化

- `--save_pools DIR`：每张图存一个 `.npz`（打包位 + 形状 + 参数签名 + 图像 sha256）。实测 320×256、10 个掩码约 **4 KB/图**，362 图约 1.5 MB。
- `--use_pools DIR`：直接复用池子，**不加载 SAM2 模型**（`model_load_sec=0`），供 Local SoM 在真实 grounding 到位后单独重跑。
- 参数或图像不匹配会直接报错，避免用错池子。

## 无静默回退

| 情况 | 行为 |
|---|---|
| 缺 grounding JSON | 直接报错 |
| grounding 文件标记 `synthetic` | 直接报错；仅机制测试可加 `--allow_synthetic_grounding` |
| 缺样本 / 缺图像 / `img_idx` 不匹配 | 直接报错并带上 ID |
| grounding 有框但没检测（合法零结果） | `status=no_detection`，输出原图，`num_masks=0` |
| 有框但没有掩码过阈值 | `status=no_valid_mask`，输出原图，**不伪造矩形掩码** |
| SAM2 池为空 | `status=empty_pool`，输出原图并记录 |
| 零掩码输出 | JPEG 原图**按字节拷贝**（不再二次压缩）；其他格式才重编码 |

所有状态写入审计 JSON（默认 `${PROJ_DATA_DIR}/cache/seg/audit/seg_audit_<mode>.json`），不污染下游契约字段。

## 运行

```bash
# 小批量（CPU；务必显式 --cpu 且 CUDA_VISIBLE_DEVICES=""）
CUDA_VISIBLE_DEVICES="" python scripts/seg/run_sam2_som.py --mode both --cpu --limit 1

# 指定样本
CUDA_VISIBLE_DEVICES="" python scripts/seg/run_sam2_som.py --mode both --cpu \
  --sample_ids_file ids.json --pred_iou_thresh 0.75 --stability_score_thresh 0.85

# 全量 362 图（共享池，推荐；断点续跑用 --resume）
CUDA_VISIBLE_DEVICES="" python scripts/seg/run_sam2_som.py --mode both --cpu --resume \
  --pred_iou_thresh 0.75 --stability_score_thresh 0.85 \
  --points_per_crop 32 --points_per_batch 64 --crops_n_layers 0 \
  --save_pools /media/DATA3/lwz/S1/pools_full

# CUDA（需授权且显存≥4GB；float32 规避 torchvision NMS fp16 bug）
CUDA_VISIBLE_DEVICES=0 python scripts/seg/run_sam2_som.py --mode both --device cuda --dtype float32

# Local SoM（真实 grounding 到位后，可复用已有池子）
CUDA_VISIBLE_DEVICES="" python scripts/seg/run_sam2_som.py --mode local_som --cpu \
  --use_pools pools/ --grounding_meta results/meta/grounding_boxes.json
```

`--meta_out` / `--audit_json` 可用于 pilot，避免覆盖正式结果。

## 测试

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.seg.test_som_core -v   # 23 个 CPU 单元测试
```

## 交付验收清单
- [ ] `results/meta/seg_meta_som_dense.json`（及 `som_sparse` / `local_som`）提交至 GitHub；
- [ ] 筛选 2~3 张“全图密集掩码遮挡关键细节”的典型失败原图与叠加图；
- [ ] 如主评测机不重跑 SAM 2，将 `${PROJ_DATA_DIR}/cache/seg/` 打包上传。
