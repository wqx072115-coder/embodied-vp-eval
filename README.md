# Embodied-VP-Eval：具身多模态空间推理的“语义分割-视觉定位”视觉提示与抗幻觉实证研究

> **课程项目**：《高级人工智能》课程汇报（方案一）  
> **核心研究问题**：为开源轻量 VLM（7B~8B）外挂语义分割（SoM）与视觉定位（Grounding）视觉提示，是否“越多越好”？如何识别提示过载引发的负迁移幻觉，并通过定位引导的局部掩码与一致性自检实现稳健涨点？

---

## 1. 协作原则（GitHub 纯代码同步 + 各自 GPU 独立检验）

- **GitHub 仅同步代码与轻量文本**：`scripts/`、`configs/`、`results/`（纯文本 JSON/表格，总计 < 5 MB）；**严禁提交大图片、模型权重与视频缓存**。
- **各自 GPU 独立拉数与验模**：无需在群里拷贝数据集或权重；每位成员在自己 GPU 机器配置好 `.env` 后，执行同一条脚本即可还原**完全一致的样本集**。
- **各模块环境独立解耦**：`SAM 2`、`GroundingDINO` 与 `Qwen2.5-VL` 依赖版本容易冲突，各成员只需在自己机器安装对应 `requirements/<module>.txt`，通过统一 JSON 与缓存路径契约对接。
- **双档交付兼容**：在 `configs/eval_config.yaml` 中可自由切换样本规模与模型数量：
  - **标准稳过版（默认推荐）**：1 个主力模型（`Qwen2.5-VL-7B-Instruct`）+ 150~200 条样本 + 5 组核心消融；
  - **进阶高分版（可选）**：2 个开源模型横评（增加 `InternVL2.5-8B`）+ 250~400 条样本。

---

## 2. 仓库目录结构

```text
embodied-vp-eval/
├── README.md                          # 本说明文档
├── .gitignore                         # 忽略大文件、本地 .env、缓存与模型权重
├── .env.example                       # 本地路径与镜像配置模板（复制为 .env 后修改）
├── configs/
│   ├── eval_config.yaml               # 统一超参（seed=42、确定性解码、5组消融配置）
│   ├── data_contract.md               # 全组唯一数据与缓存接口契约（必读）
│   └── samples.json                   # [运行 download_erqa.py 后生成并提交] 统一样本索引
├── requirements/
│   ├── base.txt                       # 数据下载、评测统计与绘图公共依赖
│   ├── seg.txt                        # 语义分割模块（SAM 2）参考依赖
│   ├── grounding.txt                  # 视觉定位模块（GroundingDINO）参考依赖
│   └── vlm.txt                        # VLM 推理模块（Qwen2.5-VL 等）参考依赖
├── scripts/
│   ├── common/
│   │   ├── io_utils.py                # 路径解析、JSON/JSONL 读写、随机种子工具
│   │   └── metrics.py                 # 多选题答案解析、分题型准确率、正/负迁移统计
│   ├── data/
│   │   └── download_erqa.py           # 从 HF/hf-mirror 拉取 FlagEval/ERQA 并生成统一样本索引
│   ├── seg/                           # 【语义分割模块】专属开发目录
│   │   ├── README.md
│   │   └── run_sam2_som.py            # 生成全图 SoM（疏/密两档）及定位引导局部 SoM 掩码
│   ├── grounding/                     # 【视觉定位模块】专属开发目录
│   │   ├── README.md
│   │   └── run_grounding.py           # 提取题干目标 BBox、画框图与局部放大裁剪图
│   ├── hallucination/                 # 【多模态幻觉模块】专属开发目录
│   │   ├── README.md
│   │   ├── prompts.py                 # 5 组消融 Prompt 与一致性自检 Prompt 模板
│   │   └── analyze_hallucination.py   # 统计提示过载负迁移（对→错）与纠偏（错→对）及典型 Case
│   └── eval/                          # 【统一评测与规划子任务分析】目录
│       ├── README.md
│       ├── run_vlm_eval.py            # 统一 VLM 推理入口（支持 5 种模式、4bit 省显存与断点续跑）
│       └── summarize_table1.py        # 一键生成 Markdown/LaTeX 主消融表与对比图
└── results/                           # 轻量级预测 jsonl、消融汇总表与导出统计图
```

---

## 3. 五组递进消融实验设计（Table 1 核心框架）

| 实验编号 | `--mode` 参数 | 视觉与提示输入 | 对应验证目的 |
| :---: | :--- | :--- | :--- |
| **Exp-1** | `raw` | 原始具身图像 + 基础多选 Prompt | 开源轻量 VLM 的原生空间推理基线 |
| **Exp-2** | `som_full` | 原图叠加全图语义分割编号掩码（可对比 `sparse` / `dense`） | 验证全图分割提示的增益及**过度遮挡诱发的负迁移幻觉** |
| **Exp-3** | `grounding` | 原图叠加目标定位框 + 归一化坐标文本（可选局部放大图） | 验证视觉定位聚焦关键区域的独立贡献 |
| **Exp-4** | `local_som` | 仅在定位框 ROI 内部叠加精细分割掩码（定位引导局部分割） | 验证“先定位、再局部分割”能否避免全图视觉污染 |
| **Exp-5** | `self_check` | `local_som` + 视觉证据一致性自检 Prompt | 验证推理期自检对剩余空间/对象幻觉的进一步纠偏效果 |

---

## 4. 快速开始（每位成员在各自 GPU 上执行）

### Step 1：克隆仓库并配置本地 `.env`
```bash
git clone <你的GitHub仓库URL>
cd embodied-vp-eval
cp .env.example .env
# 编辑 .env，将 PROJ_DATA_DIR 改为你本机/服务器用于存放图片和缓存的目录
```

### Step 2：拉取完全一致的 ERQA 样本集
- **首次建库时（仅需执行一次并提交 `configs/samples.json`）**：
```bash
pip install -r requirements/base.txt
python scripts/data/download_erqa.py --num_samples 250 --seed 42
git add configs/samples.json && git commit -m "chore: freeze ERQA stratified samples manifest" && git push
```
- **其他成员在自己 GPU 上同步（确保与组内样本 100% 一致）**：
```bash
pip install -r requirements/base.txt
python scripts/data/download_erqa.py --use_existing_manifest
```

### Step 3：各模块独立运行与无卡冒烟测试
每个脚本均内置 `--mock` 模式，在下载大模型权重前即可用 5 秒钟跑通全链路格式校验：
```bash
# 0) 离线生成 12 条模拟样本用于无卡全链路冒烟测试
python scripts/data/download_erqa.py --mock

# 1) 语义分割模块冒烟 / 实跑
python scripts/seg/run_sam2_som.py --mode som_dense --mock

# 2) 视觉定位模块冒烟 / 实跑
python scripts/grounding/run_grounding.py --mock

# 3) 定位引导局部掩码（依赖定位 JSON）
python scripts/seg/run_sam2_som.py --mode local_som --mock

# 4) VLM 统一评测（去掉 --mock 即在 GPU 上真实推理，24G 显存可加 --load_in_4bit）
python scripts/eval/run_vlm_eval.py --mode raw --mock
python scripts/eval/run_vlm_eval.py --mode som_full --mock
python scripts/eval/run_vlm_eval.py --mode grounding --mock
python scripts/eval/run_vlm_eval.py --mode local_som --mock
python scripts/eval/run_vlm_eval.py --mode self_check --mock

# 5) 幻觉负迁移分析 & 自动生成 Table 1 汇总表与图表
python scripts/hallucination/analyze_hallucination.py --model_tag mock-vlm
python scripts/eval/summarize_table1.py --model_tag mock-vlm
```

---

## 5. Git 协作约定（避免合并冲突）

1. **只改自己目录**：语义分割改 `scripts/seg/`，视觉定位改 `scripts/grounding/`，多模态幻觉改 `scripts/hallucination/`，评测汇总改 `scripts/eval/`。
2. **先 `git pull` 再 `git push`**：若修改 `configs/` 或 `scripts/common/` 公共接口，请先在群里同步说明。
3. **中间渲染图同步方式**（若不想在主评测机重跑分割/定位模型）：将 `${PROJ_DATA_DIR}/cache/` 下生成的 JPG 成品图压缩（约 20~40 MB）上传至本仓库 **GitHub Releases** 或私有 Hugging Face Dataset，其余成员解压至各自 `${PROJ_DATA_DIR}/cache/` 即可。
