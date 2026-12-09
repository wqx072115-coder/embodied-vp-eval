# Embodied-VP-Eval 项目架构与成员任务详情说明书

> **课程项目**：《高级人工智能》课程汇报（方案一 · ERQA 通用具身视觉提示与抗幻觉实证研究）  
> **GitHub 仓库**：`https://github.com/wqx072115-coder/embodied-vp-eval.git`  
> **基准快照**：Commit `eca5b67`（已冻结 250 条分层样本清单 `configs/samples.json` 与 `run_grounding.py` 正则对齐）  
> **汇报日期**：2026 年 12 月 24 日（1 名代表演讲，约 7 分钟；书面提交标准实验报告并标注分工）

---

## 一、项目当前进展与冻结数据全景

当前仓库基础架构与统一评测脚手架已搭建完毕，并已完成 **ERQA 统一样本清单冻结**（`configs/samples.json`），确保四位成员在各自 GPU 机器上拉取到的图像与评测样本 **100% 一致**。

### 1.1 冻结样本清单统计（`configs/samples.json`）

- **总样本数**：**250 条**（严格过滤单题图像数 `<= 4`，兼顾多图覆盖与单卡 24GB 显存安全）
- **总图像数**：**362 张**（单图 181 条 / 72.4%；2 图 43 条 / 17.2%；3 图 9 条 / 3.6%；4 图 17 条 / 6.8%，共 69 条多图样本）
- **真值答案分布**：`A`: 75、`B`: 53、`C`: 73、`D`: 49（四选项分布均衡，无明显偏置）

| 具身推理题型 (`question_type`) | 样本数 | 占比 | 平均图像数 | 多图样本数 | 典型考察能力 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Spatial Reasoning** | 53 | 21.2% | 1.51 | 20 | 物体空间位置、旋转与相对几何关系 |
| **Action Reasoning** | 46 | 18.4% | 1.17 | 5 | 机械臂/具身操作动作决策 |
| **Trajectory Reasoning** | 42 | 16.8% | 1.00 | 0 | 跟随指定彩色轨迹/箭头后的结果预测 |
| **State Estimation** | 35 | 14.0% | 1.11 | 4 | 抽屉开关、容器状态与物体属性估计 |
| **Task Reasoning** | 23 | 9.2% | 2.52 | 13 | 多帧任务执行成功与否判断 |
| **Multi-view Reasoning** | 22 | 8.8% | 2.14 | 22 | 跨视角对应区域匹配 |
| **Pointing** | 22 | 8.8% | 1.14 | 1 | 图像标点 A/B/C/D 精确定位辨识 |
| **Other** | 7 | 2.8% | 2.43 | 4 | 综合多视角物体一致性判断 |
| **合计** | **250** | **100%** | **1.45** | **69** | 覆盖完整具身感知、空间与规划谱系 |

### 1.2 基于真实冻结样本发现的 2 个关键技术洞察（全员必读）

1. **【工程避坑】100% 样本题干自带“禁止解释”尾部指令**  
   冻结清单中 **250 / 250 条** 样本的 `question` 字段末尾均附带：  
   > `Please answer directly with only the letter of the correct option and nothing else.`  
   - **影响**：在 `raw` 基线模式下可直接保留；但在 **`self_check`（三步一致性自检）** 模式下，该尾缀会与“分步校验后再给 `Final Answer: X`”冲突，导致 VLM 跳过自检步骤！  
   - **对策**：由多模态幻觉模块在 `scripts/hallucination/prompts.py` 中增加尾缀清洗逻辑（在 `self_check` 模式下剥离该句，再追加自检协议）。

2. **【项目意义与核心目标】为什么做这个项目，最终要证明什么？**  
   开源 7B~8B 轻量多模态模型在具身空间推理中普遍存在感知模糊与空间幻觉。本项目旨在直击一个反直觉的核心问题——**“外挂视觉提示是否越多越好？”**：  
   - 我们在冻结样本中实测发现，至少 **45 条以上（≥18%）** 样本（集中于 `Trajectory`、`Pointing`、`Multi-view`）原图本身已画有彩色轨迹、箭头、红圈或标点 A–D；盲目叠加全图密集语义掩码（`som_dense`）会直接遮挡干扰原生标记，诱发**视觉过载负迁移幻觉（原本做对 → 提示后做错）**；  
   - 本项目的核心目标是**定量揭示这一“提示过载边界”**，并通过四位成员协同构建**“视觉定位聚焦 ROI → 局部精细分割 → 视觉证据一致性自检”**的免训练轻量化方案，实现稳健防幻觉与准确率净提升，沉淀一套清晰可复现的具身视觉提示实践准则。

---

## 二、项目整体系统架构与数据流

本项目采用 **“GitHub 同步纯代码与轻量 JSON + 各自 GPU 独立拉数并部署检验”** 的松耦合模块化架构。四位成员拥有独立的代码目录与独立 Python 依赖清单，通过唯一接口契约（`configs/data_contract.md`）串联。

### 2.1 端到端系统架构图

```mermaid
flowchart LR
    subgraph S0["阶段 0：统一样本同步（各自 GPU 执行）"]
        HF["FlagEval/ERQA<br/>(HF / hf-mirror)"] --> DL["scripts/data/download_erqa.py<br/>--use_existing_manifest"]
        MF["configs/samples.json<br/>(已冻结 250 条 · Git 同步)"] --> DL
        DL --> RAW["${PROJ_DATA_DIR}/raw_images/<br/>(362 张统一原图)"]
    end

    subgraph S1["阶段 1：并行离线视觉提示预处理（各模块独立 GPU）"]
        RAW --> GD["视觉定位模块<br/>scripts/grounding/run_grounding.py<br/>(GroundingDINO-Tiny)"]
        GD --> GJSON["results/meta/grounding_boxes.json<br/>(归一化 BBox · Git 同步)"]
        GD --> GCACHE["cache/grounding/{boxed,crops}/"]

        RAW --> SEG1["语义分割模块（全图）<br/>scripts/seg/run_sam2_som.py<br/>(som_sparse / som_dense)"]
        RAW --> SEG2["语义分割模块（局部）<br/>run_sam2_som.py --mode local_som"]
        GJSON --> SEG2
        SEG1 --> SCACHE["cache/seg/{som_sparse,som_dense,local_som}/<br/>+ results/meta/seg_meta_*.json"]
        SEG2 --> SCACHE
    end

    subgraph S2["阶段 2：提示设计、统一 VLM 评测与幻觉归因"]
        PM["多模态幻觉模块<br/>scripts/hallucination/prompts.py<br/>(5 组模板 + 尾缀清洗 + 3 步自检)"] --> EVAL["统一 VLM 评测引擎<br/>scripts/eval/run_vlm_eval.py<br/>(Qwen2.5-VL-7B / 可选 InternVL2.5-8B)"]
        RAW --> EVAL
        GCACHE --> EVAL
        SCACHE --> EVAL
        GJSON --> EVAL
        EVAL --> PREDS["results/preds_{model}_{mode}.jsonl<br/>(5 份轻量预测结果 · Git 同步)"]
    end

    subgraph S3["阶段 3：定量汇总与报告/PPT 素材导出"]
        PREDS --> HA["analyze_hallucination.py<br/>正/负迁移统计 & 黄金 Case 清单"]
        PREDS --> T1["summarize_table1.py<br/>Table 1 (MD/LaTeX) & 消融对比图"]
    end
```

### 2.2 五组递进消融实验协议（Exp-1 → Exp-5）

| 实验编号 | `--mode` | 任务所属成员 | 输入图像来源 | 文本提示特征 | 核心验证假设 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Exp-1** | `raw` | **无人机导航方向**<br>（统一评测与基线） | `raw_images/` 原图 | 原始题干（基线） | 确立开源 7B VLM 的原生具身空间推理基线 |
| **Exp-2** | `som_full` | **语义分割方向**<br>（产掩码 + 评测执行） | `cache/seg/som_dense/`（可对比 `som_sparse/`） | 原图 + 全图 SoM 掩码说明 | 验证全图分割掩码的收益及**过载遮挡诱发的负迁移幻觉** |
| **Exp-3** | `grounding` | **视觉定位方向**<br>（产 BBox/裁剪 + 评测） | `cache/grounding/boxed/`（可选拼接 `crops/`） | 题干 + 归一化坐标 `[x1,y1,x2,y2]` | 验证视觉定位聚焦关键区域的独立贡献 |
| **Exp-4** | `local_som` | **视觉定位 + 语义分割协同**<br>（BBox 引导局部分割） | `cache/seg/local_som/`（ROI 内部局部分割） | 题干 + 坐标 + 局部掩码摘要 | 验证“定位引导局部分割”能否规避全图视觉污染 |
| **Exp-5** | `self_check` | **多模态幻觉方向**<br>（自检提示与归因 + 评测） | `cache/seg/local_som/` | **剥离直答尾缀** + 3 步一致性自检协议 | 验证推理期视觉证据交叉核验对剩余幻觉的纠偏增益 |

### 2.3 跨 GPU 零冲突协作与数据同步规则

| 资产类型 | 同步方式 | 关键防坑要求 |
| :--- | :--- | :--- |
| **代码、配置与轻量 JSON**（`scripts/`、`configs/samples.json`、`results/meta/*.json`、`results/preds_*.jsonl`） | **直接 GitHub `git pull / push`** | 各成员仅编辑自己专属子目录；修改 `scripts/common/` 或 `configs/` 前群内同步。 |
| **362 张原始图像**（`${PROJ_DATA_DIR}/raw_images/`） | **各自 GPU 一行命令本地同步** | 复制 `.env.example` 为 `.env`，运行 `python scripts/data/download_erqa.py --use_existing_manifest`，绝不互传。 |
| **模型权重**（SAM2 / GroundingDINO / Qwen2.5-VL） | **各自按需下载或挂载服务器本地缓存** | 通过 `.env` 环境变量（如 `QWEN_VL_MODEL_PATH`）指向本机路径，允许各模块使用独立 conda 环境。 |
| **中间渲染 JPG 图**（`cache/seg/`、`cache/grounding/`，每套 362 张约 20~35 MB） | **二选一**：① 打包上传至 GitHub Releases 供主评测机解压；② 主评测机 `git pull` 代码直接顺跑一遍（每套仅约 3~5 分钟） | 代码严禁写死绝对路径，统一通过 `PROJ_DATA_DIR` 拼接相对路径。 |

---

## 三、四位成员任务详情手册

> **分工配平原则**：下面四张任务卡按**专业研究方向**严格切分技术职责；公共交付职责（组长集成、实验报告统稿、PPT 汇总与 7 分钟现场汇报）**不预设固定人选**，结合各人期末排期与技术模块耗时动态配平——若某方向纯技术工时偏轻（如语义分割批处理），建议优先搭配 PPT 汇总/现场汇报或等量文档任务，保证全组综合工时均衡。

---

### 任务卡 1：视觉定位模块（Visual Grounding）—— ⭐ 关键路径最优先

- **专属目录**：`scripts/grounding/`（核心脚本：`run_grounding.py`）
- **独立环境**：`requirements/grounding.txt`（基于 HF 原生 `AutoModelForZeroShotObjectDetection`，免 CUDA C++ 编译）
- **上下游依赖**：**零前置阻塞（立即可开跑）**；产出 `results/meta/grounding_boxes.json` 后第一时间推送 GitHub，即可解锁语义分割的 `local_som` 与 VLM 的 Exp-3/4/5。
- **具体执行步骤**：
  1. **拉取统一原图**：配置 `.env` 后执行 `python scripts/data/download_erqa.py --use_existing_manifest`，确认本地生成 362 张 `raw_images/*.jpg`。
  2. **优化题干目标抽词**：当前提交 `eca5b67` 已支持按 `Choices:` 切分题干；请抽查 20~30 条代表性样本（尤其是 `Spatial Reasoning`、`Pointing`、`Multi-view Reasoning`）的 `query_phrases`，补充常见具身停用词（如 `robot` 泛指词、标点字母干扰等），提升召回精准度。
  3. **GPU 实跑定位**：
     ```bash
     python scripts/grounding/run_grounding.py --box_threshold 0.30 --text_threshold 0.25
     ```
     抽查 20 张 `cache/grounding/boxed/` 出框图，必要时微调 `box_threshold`（如 `0.25~0.35`）以平衡漏框与误框；检查多图样本（69 条）每张图是否均有合理输出。
  4. **推送与交接**：将轻量坐标索引 `results/meta/grounding_boxes.json` 提交并 `git push`；将 `cache/grounding/`（约 25~35 MB）打包上传至 GitHub Releases（或通知主评测机复跑）。
- **交付物与验收标准（DoD）**：
  - [ ] `results/meta/grounding_boxes.json` 完整覆盖 250 条样本 / 362 张图像，格式符合 `configs/data_contract.md`；
  - [ ] 统计并记录检出率（至少检出 1 个目标的图像占比、平均每图框数、单图推理耗时）；
  - [ ] 挑选 2~3 组“定位框精准锚定关键交互物体/局部放大看清细节”的高清对比图供报告与 PPT 使用。
- **预估纯技术工时**：约 **5~7 小时**（标准版） / **6~7 小时**（进阶版）。

---

### 任务卡 2：语义分割模块（Semantic Segmentation / SoM）

- **专属目录**：`scripts/seg/`（核心脚本：`run_sam2_som.py`）
- **独立环境**：`requirements/seg.txt`（SAM 2：`facebook/sam2.1-hiera-small`，单卡显存占用仅 ~3–4 GB）
- **上下游依赖**：
  - `som_sparse` 与 `som_dense`：**零前置阻塞，立即可开跑**；
  - `local_som`：需等待 `results/meta/grounding_boxes.json` 推送至 GitHub 后 `git pull` 运行。
- **具体执行步骤**：
  1. **拉取统一原图**：配置 `.env` 后执行 `python scripts/data/download_erqa.py --use_existing_manifest`。
  2. **检查 SAM 2 密度区分度**：在 `run_sam2_som.py` 中核对 `som_sparse`（少掩码/低遮挡，如 `max_m=10~12`）与 `som_dense`（高密度掩码，如 `max_m=30~40`、`alpha=0.35~0.45`）的实际视觉差异；确保两档覆盖率有明显梯度，以验证“掩码过载诱发负迁移”的核心假设。
  3. **GPU 分两批运行**：
     ```bash
     # 批次 A（立即可跑）：全图稀疏与密集 SoM
     python scripts/seg/run_sam2_som.py --mode som_sparse
     python scripts/seg/run_sam2_som.py --mode som_dense

     # 批次 B（git pull 拿到 grounding_boxes.json 后跑）：定位引导局部掩码
     python scripts/seg/run_sam2_som.py --mode local_som
     ```
  4. **推送与交接**：将 3 份轻量统计文件 `results/meta/seg_meta_{som_sparse,som_dense,local_som}.json` 提交并 `git push`；将 `cache/seg/` 渲染图打包上传至 GitHub Releases（或供主评测机复跑）。
- **交付物与验收标准（DoD）**：
  - [ ] 3 份 `results/meta/seg_meta_*.json` 完整覆盖 250 条样本 / 362 张图，含平均掩码数与画面覆盖率统计；
  - [ ] **重点素材**：专门从 `Trajectory Reasoning` / `Pointing` 中挑选 2~3 组**“全图 `som_dense` 掩码遮挡原图箭头/标点 → `local_som` 保持清晰无污染”**的高对比度可视化样例，直接支撑报告与 7 分钟 PPT 核心反转论点！
- **预估纯技术工时**：约 **4.5~6 小时**（标准版） / **5~6 小时**（进阶版，相对偏轻，适合搭配 PPT 汇总/现场汇报或等量文档职责实现工时配平）。

---

### 任务卡 3：多模态幻觉分析与纠偏模块（Hallucination & Prompting）

- **专属目录**：`scripts/hallucination/`（核心脚本：`prompts.py`、`analyze_hallucination.py`）
- **独立环境**：`requirements/base.txt`（轻量纯 Python 即可完成开发与统计分析，无需重型 GPU 环境；也可在有卡时小样本直调检验 Prompt）
- **上下游依赖**：
  - **Phase A（立即可做）**：先优化 `prompts.py`，在 VLM 跑 Exp-5 前推送到 GitHub；
  - **Phase B（待 5 份 `results/preds_*.jsonl` 推送后）**：运行 `analyze_hallucination.py` 做定量归因与黄金案例筛选。
- **具体执行步骤**：
  1. **【首要修复】解决 ERQA 原生尾缀指令冲突**：在 `scripts/hallucination/prompts.py` 中编写清洗函数，在 `self_check`（以及需要分步思考的模式）中自动剥离题干末尾的 `"Please answer directly with only the letter of the correct option and nothing else."`，确保 VLM 真正输出 3 步视觉证据校验推理链并以 `Final Answer: X` 结尾；同时保证 `scripts/common/metrics.py` 中的 `extract_choice_letter` 解析准确率接近 100%（`unknown ≈ 0`）。
  2. **打磨 `self_check` 自检提示词**：针对 ERQA 特点（含 69 条多图题与 45+ 条自带标记题），在 3 步自检中明确提示模型：**“优先核对原图已有标记/箭头与定位坐标是否一致，忽略无关的半透明掩码色块干扰”**；可在 20 条小样本（`--limit 20`）上验证 Prompt 有效性后定版 `git push`。
  3. **定量归因与负迁移统计**：待主评测推送全部 `preds_*.jsonl` 后执行：
     ```bash
     python scripts/hallucination/analyze_hallucination.py --model_tag qwen25-vl-7b
     ```
     进一步拓展统计维度（如按“是否含原生视觉标记”分组，对比 `som_dense` 的负迁移率差异——如果含原生标记组的负迁移率显著高于无标记组，将是极硬核的实验发现！）。
  4. **人工错误归因分类**：从负迁移样本（`raw ✓ → som_full ✗`）中抽查 20~30 条，人工归类为 3 类典型错误（① 掩码遮挡原生标记/小目标；② 编号/颜色混淆幻觉；③ 空间方位误读），产出饼图或分类统计表。
- **交付物与验收标准（DoD）**：
  - [ ] 更新并验证通过的 `scripts/hallucination/prompts.py`（已处理尾缀冲突）；
  - [ ] 推送 `results/hallucination_report_{model_tag}.json` 与 `results/hallucination_cases_{model_tag}.md`；
  - [ ] 产出 20~30 条负迁移样本的错误归因统计，并锁定 **2~3 个贯穿全局的“黄金反转 Case”（`raw ✓ → som_dense ✗ → local_som/self_check ✓`）**。
- **预估纯技术工时**：约 **6~7 小时**（标准版） / **7~8 小时**（进阶版）。

---

### 任务卡 4：统一 VLM 评测与具身规划分析模块（Evaluation & Integration）

- **专属目录**：`scripts/eval/`（核心脚本：`run_vlm_eval.py`、`summarize_table1.py`）及 `scripts/common/`
- **独立环境**：`requirements/vlm.txt`（单卡 24GB 4090 运行 `Qwen2.5-VL-7B-Instruct`）
- **上下游依赖**：
  - **Exp-1 (`raw` 基线)**：**零前置阻塞，今晚即可直接跑完**，率先确立全组基准线！
  - **Exp-2 ~ Exp-5**：待分割与定位模块交付缓存图及 `prompts.py` 定版后依次跑完（全套 5 组累计单卡推理仅约 1~1.5 小时）。
- **具体执行步骤**：
  1. **拉取统一原图并测试多图显存峰值**：配置 `.env`，运行 `download_erqa.py --use_existing_manifest`；先用 `--limit 20` 抽测含 4 图的样本（如 17 条 4 图题），确认单卡 24GB 在 BF16 下是否显存安全——若 4 图高分辨率触发 OOM，在 `Qwen25VLRunner` 的 `AutoProcessor.from_pretrained(..., max_pixels=512*28*28)` 限制单图最大像素或开启 `--load_in_4bit` 兜底。
  2. **率先跑通 Exp-1 基线并推送**：
     ```bash
     python scripts/eval/run_vlm_eval.py --model qwen25_vl_7b --mode raw --resume
     ```
     核查 `unknown` 计数（若 > 2%，及时联动幻觉模块微调正则或 Prompt），并将 `results/preds_qwen25-vl-7b_raw.jsonl` 推送至 GitHub。
  3. **依次跑完 Exp-2 ~ Exp-5 消融**：
     ```bash
     for mode in som_full grounding local_som self_check; do
       python scripts/eval/run_vlm_eval.py --model qwen25_vl_7b --mode $mode --resume
     done
     ```
     *(注：可额外补跑 `--mode som_full --som_density sparse --model_tag qwen25-vl-7b-sparse` 以对比疏/密两档掩码影响；若团队选择“进阶高分版”，可增测 `InternVL2.5-8B` 做跨模型验证。)*
  4. **一键出表与具身规划子类深度剖析**：执行 `python scripts/eval/summarize_table1.py --model_tag qwen25-vl-7b` 生成 Table 1 与双联消融柱状图；重点分析 **Trajectory Reasoning（42 条）、Action Reasoning（46 条）与 Spatial Reasoning（53 条）** 三大核心具身规划/空间子类的涨跌差异。
- **交付物与验收标准（DoD）**：
  - [ ] 5 份完整预测文件 `results/preds_{model_tag}_{mode}.jsonl`（每份 250 条、`unknown` 率 < 1%）提交至 GitHub；
  - [ ] 产出 `results/table1_{model_tag}.md`（及 `.tex`）主消融总表与 `results/figures/ablation_{model_tag}.png` 高清统计图；
  - [ ] 输出 8 类题型（重点突出轨迹、动作、空间与多视角推理）的分维度对比结论。
- **预估纯技术工时**：约 **6~7 小时**（标准版） / **7~8 小时**（进阶版）。

---

## 四、跨模块并行依赖与推进节点（12.8 → 12.24）

为了充分利用期末周零碎时间、杜绝互相干等，按下图分 **两波并行推进**：

| 阶段与时间 | 可立即并行开展的工作（互不阻塞） | 阶段交付里程碑 |
| :--- | :--- | :--- |
| **第一波：各自独立启动**<br>（12.8 – 12.12） | • **定位成员**：跑通 `run_grounding.py`（⭐最高优先级）<br>• **分割成员**：同步跑通 `som_sparse` 与 `som_dense`<br>• **幻觉成员**：修复 `prompts.py` 尾缀冲突并打磨 `self_check`<br>• **评测成员**：跑通 `raw` 基线（250 条）验证显存与解析率 | 12.12 晚前：<br>`grounding_boxes.json`、`prompts.py`、`preds_*_raw.jsonl` 及全图 SoM 全部入库。 |
| **第二波：局部串联与全量消融**<br>（12.13 – 12.17） | • **分割成员**：拉取 `grounding_boxes.json` 跑通 `local_som`<br>• **评测成员**：跑完 `som_full` / `grounding` / `local_som` / `self_check` 并一键出 Table 1 与消融图<br>• **幻觉成员**：跑 `analyze_hallucination.py` 并完成 20~30 条负迁移归因 | 12.17 晚（20分钟短会）：<br>全组看齐 Table 1 真数字，锁定 2~3 组黄金对比 Case 图与分工表。 |
| **第三波：报告合稿与演练**<br>（12.18 – 12.24） | • 在线协同完成**标准实验报告**（飞书/Word，或进阶版 Overleaf）与 **8~9 页 PPT**<br>• 12.22 晚材料封板；12.23 汇报人限时 7 分钟模拟演练 2 遍 | 12.24 正式汇报并提交实验报告（含清晰分工标注）。 |

---

## 五、交付标准双档与最终报告/PPT 素材映射

### 5.1 交付标准确认（供组内按期末负担选择）
- **档位 A · 标准稳过实验报告版（默认推荐）**：主测 1 个 7B 开源模型（`Qwen2.5-VL-7B-Instruct`）在冻结 250 条（或前 200 条）样本上的 5 组完整消融；采用飞书文档 / Word 在线合稿导出清晰 PDF，详尽写明实验配置、消融数字、2~3 组案例与分工表即可。
- **档位 B · 进阶高分版（可选）**：在档位 A 基础上增加第 2 个对比模型（如 `InternVL2.5-8B`）及 `som_sparse` vs. `som_dense` 密度对照表，采用双栏学术模板排版。

### 5.2 各成员产出 → 报告与 7 分钟 PPT 映射表

| 成员模块 | 对应实验报告章节与核心图表 | 对应 7 分钟 PPT 页码（约 9 页） |
| :--- | :--- | :--- |
| **全体对齐** | 第 1 章 引言与问题定义（ERQA 250 条样本分布表） | 第 1–2 页：反直觉问题引入（0:00–1:00） |
| **语义分割 + 视觉定位** | 第 2 章 视觉提示方法设计（系统架构图 + 定位精度/掩码覆盖统计） | 第 3–4 页：四向协同架构与定位/局部分割设计（1:00–2:30） |
| **多模态幻觉** | 第 3 章 负迁移幻觉归因与自检纠偏（负迁移统计图 + 错误分类 + 反转 Case） | 第 5–6 页：关键反转发现“全图提示过载致幻觉”与自检机理（2:30–4:15） |
| **统一评测与规划分析** | 第 4 章 消融实验结果（Table 1 主消融总表 + 8 类题型对比 + 轨迹/动作剖析） | 第 7–8 页：主消融数据与分题型涨点验证（4:15–6:15） |
| **全体收口** | 第 5 章 结论、局限性与**成员分工说明表** | 第 9 页：3 条视觉提示实践准则与展望（6:15–7:00） |
