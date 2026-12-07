# 统一 VLM 评测与主实验汇总模块

## 模块职责
1. 提供统一的多模型推理入口 `run_vlm_eval.py`，支持 5 组消融模式、单卡 24GB 友好推理（支持 BF16 与 `--load_in_4bit`）、以及断点续跑（`--resume`）；
2. 提供一键统计与绘图脚本 `summarize_table1.py`，读取 `results/preds_*.jsonl` 自动生成 Markdown / LaTeX 格式的 **Table 1 主消融总表** 与 **分题型（含轨迹/动作推理）对比图**。

## 运行方式
```bash
# 安装 VLM 推理环境
pip install -r requirements/vlm.txt

# 跑通 5 组消融（以 Qwen2.5-VL-7B 为例；若显存 < 20GB 请追加 --load_in_4bit）
for mode in raw som_full grounding local_som self_check; do
  python scripts/eval/run_vlm_eval.py --model qwen25_vl_7b --mode $mode --resume
done

# 一键汇总 Table 1 与对比图
python scripts/eval/summarize_table1.py --model_tag qwen25-vl-7b
```
