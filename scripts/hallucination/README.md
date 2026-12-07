# 多模态幻觉分析与纠偏模块

## 模块职责
1. 维护 5 组递进消融实验的 Prompt 模板（`prompts.py`），重点设计 **Exp-5 一致性自检 Prompt（`self_check`）**，引导 VLM 将初步推断与外部定位/分割视觉证据交叉核验；
2. 对比 `raw` vs. `som_full` vs. `grounding` vs. `local_som` vs. `self_check` 的预测结果，运行 `analyze_hallucination.py` 定量统计：
   - **负迁移率（对 → 错）**：量化全图提示过载诱发视觉混淆幻觉的比例；
   - **正迁移率（错 → 对）**：量化局部提示与自检机制的真实纠偏收益；
   - 自动导出最适合放进报告和 7 分钟 PPT 的 Top-K 对比 Case 清单。

## 运行方式
```bash
python scripts/hallucination/analyze_hallucination.py --model_tag qwen25-vl-7b
```

## 交付验收清单
- [ ] 迭代打磨 `prompts.py` 中的 `self_check` 提示词并验证纠偏涨点；
- [ ] 输出 `results/hallucination_report_{model_tag}.json` 与典型翻车/纠偏 Case 清单；
- [ ] 对 20~30 条负迁移样本做人工错误归因分类（遮挡混淆 / 坐标误读 / 空间方位幻觉）。
