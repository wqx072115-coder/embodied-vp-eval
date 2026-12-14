# 多模态幻觉分析与纠偏模块

## 模块职责
1. 维护 5 组递进消融实验的 Prompt 模板（`prompts.py`），重点设计 **Exp-5 一致性自检 Prompt（`self_check`）**，引导 VLM 将初步推断与外部定位/分割视觉证据交叉核验；
2. 对比 `raw` vs. `som_full` vs. `grounding` vs. `local_som` vs. `self_check` 的预测结果，运行 `analyze_hallucination.py` 定量统计：
   - **负迁移率（对 → 错）** 统计提示变化后失分的题目比例，发生幻觉与否还需核对画面和原文。
   - **正迁移率（错 → 对）** 统计改对的比例，结合负迁移计算净收益。
   - 自动导出最适合放进报告和 7 分钟 PPT 的 Top-K 对比 Case 清单。

## 运行方式
```bash
python scripts/hallucination/analyze_hallucination.py --model_tag qwen25-vl-7b
```

## 交付验收清单
- [x] 完成直答尾缀清洗和三步自检，使用正式预测量化纠偏与退化。
- [x] 导出原始迁移报告和案例清单，并复核生成文本末尾的有效选项。
- [x] 完成 28 道负迁移题的人工复核，覆盖原抽样 25 题和补充 3 题。4 题证据不足，保留为未能归因。

## 复现任务卡 3 的补充结果

在仓库根目录使用已提交的五组预测和稀疏对照运行以下命令，无需原图或 GPU。

```bash
python scripts/hallucination/audit_card3.py
```

脚本核对冻结题号、标准答案、原解析和对错字段，读取[原图标记初筛](../../results/hallucination_native_cues.json)与[人工复核表](../../results/hallucination_review_qwen25-vl-7b.csv)，仅重新生成[补充统计](../../results/hallucination_audit_qwen25-vl-7b.json)。原图标记和错因分类是独立输入，脚本不会自动从预测推断它们。

[报告第 3 章](../../results/hallucination_chapter3.md)区分团队主表和严格复核。若需要引用自动案例列表，请先查看最终答案。ERQA_13 和 ERQA_126 的自检原文以 N/A 结束，ERQA_187 没有最终选项。建议用 ERQA_18、ERQA_358 和 ERQA_260 分别展示编号遮挡、自检纠偏和选对但数错。

第 3.3 节取自 `dense_loss_categories_human_reviewed`。脚本按 `human_category` 汇总人工分类，核验 `review_status` 和抽样范围。未确认或未填类别的记录会中断复算。原抽样 25 题计入 `template`，全部 28 题计入 `all`。AI 初审建议和画面依据保留在 `error_category` 与 `visual_evidence`，初审统计单独写入 `dense_loss_categories_ai_preliminary`。

## 读报告与人工复核

`local_som_to_self_check` 按共同 question_id 比较自检前后的预测。正、负迁移率均以配对题数为分母，净收益以准确率百分点表示。先检查 common_samples 和 missing_modes，部分运行可能只覆盖部分题目。

脚本从 raw 对、som_full 错的题目中以种子 42 抽取最多 25 条，写入 hallucination_review_template_{model_tag}.csv。另存一份后填写，以保留人工标注。按 question_id 从 configs/samples.json 查题干和原图，结合全图掩码图与报告 case_evidence 中的模型回答，填写遮挡混淆、坐标误读、空间方位幻觉、其他或证据不足，并记录可复核的画面细节。仅凭答案翻转无法确认错误成因。mock 输出仅用于流程验证。
