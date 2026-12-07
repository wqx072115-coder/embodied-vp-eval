# 语义分割模块（SAM 2 / SoM 视觉提示）

## 模块职责
1. 生成两档密度的全图 Set-of-Mark（SoM）语义分割掩码图（`som_sparse` 与 `som_dense`），用于验证**全图掩码过载诱发视觉混淆幻觉**的现象；
2. 结合视觉定位模块产出的 `results/meta/grounding_boxes.json`，生成仅在目标框 ROI 内部叠加边界的**定位引导局部精细掩码**（`local_som`）。

## 运行方式
```bash
# 安装本模块独立依赖（建议使用单独 conda 环境）
pip install -r requirements/seg.txt

# 1. 冒烟测试（无卡验证输入输出格式）
python scripts/seg/run_sam2_som.py --mode som_dense --mock

# 2. GPU 真实运行：全图疏/密两档 SoM
python scripts/seg/run_sam2_som.py --mode som_sparse
python scripts/seg/run_sam2_som.py --mode som_dense

# 3. GPU 真实运行：定位引导局部掩码（需先拉取 results/meta/grounding_boxes.json）
python scripts/seg/run_sam2_som.py --mode local_som
```

## 交付验收清单
- [ ] `results/meta/seg_meta_som_dense.json`（及 `som_sparse` / `local_som`）提交至 GitHub；
- [ ] 筛选 2~3 张“全图密集掩码遮挡关键细节”的典型失败原图与叠加图供报告和 PPT 使用；
- [ ] 如主评测机不重跑 SAM 2，将 `${PROJ_DATA_DIR}/cache/seg/` 打包上传至 GitHub Releases。
