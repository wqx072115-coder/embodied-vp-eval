# 视觉定位模块（Visual Grounding）

## 模块职责
1. 从 ERQA 题干中自动提取待定位的关键具身目标短语（可迭代优化关键词抽取规则或用轻量 LLM 辅助）；
2. 使用 HuggingFace 原生 `GroundingDINO`（免 CUDA C++ 编译）离线提取目标 BBox，保存：
   - 归一化坐标与置信度索引 `results/meta/grounding_boxes.json`（**提交至 GitHub**，供分割模块与 VLM 推理共享）；
   - 带框原图 `${PROJ_DATA_DIR}/cache/grounding/boxed/` 与 Top-1 局部高分辨放大图 `crops/`。

## 运行方式
```bash
# 安装本模块独立依赖
pip install -r requirements/grounding.txt

# 1. 使用三道指定的真实题目和模拟检测框进行冒烟测试
python scripts/grounding/run_grounding.py --mock --question_ids ERQA_12 ERQA_79 ERQA_90 --run_name smoke_example

# 2. 使用 CUDA 对冻结清单开头的两题进行独立实验
python scripts/grounding/run_grounding.py --limit 2 --run_name cuda_example
python scripts/grounding/review_run.py cuda_example
```

`--question_ids` 接受一个或多个以空格分隔的题号，按冻结清单顺序运行。`--limit` 在题号筛选后生效。指定任一筛选参数或 `--mock` 时必须提供 `--run_name`。同名目录已存在时脚本会报错，重试请使用新名称。

独立实验输出位于 `${PROJ_DATA_DIR}/cache/grounding_runs/<run_name>/`。每次运行记录 `sample_ids.json`、`grounding_boxes.json`、`summary.json` 以及 `boxed/` 和 `crops/`，图片路径相对于 `PROJ_DATA_DIR`。真实运行需要 CUDA。全量真实运行省略这三个参数时使用上述正式输出路径。

检出率和平均框数以处理的所有图像为分母。裁剪率同时提供全图像分母和有框图像分母。推理计时包含处理器预处理、设备传输、前向计算和后处理，并在 CUDA 同步后结束。模型加载、首图预热和 JPEG 渲染单独计时，峰值分别记录 PyTorch CUDA 已分配与已保留字节。

`pilot_subset/sample_ids.json` 保存 Phase 3 固定题目，`pilot_subset/selection.json` 保存抽样方法。后续对比实验可从同一清单读取全部题号，并传给 `--question_ids`。

## 短语策略对照

`--phrase_strategy` 支持默认的 `baseline` 和规则版 `improved`。`--model_revision` 可将处理器和权重固定到同一个 Hugging Face commit。改进版按选项标记截取题干，识别坐标说明、视角引用和标注语境，再将相邻名词与颜色、材质等修饰词组合成候选。候选按具体程度、复合名称和交互动词提示排名，去重后保留最多五条。规则使用 Python 标准库。

空短语的图片保留原图字节作为 `boxed`，并在 `summary.json` 的 `skipped_image_details` 记录原因。对照统计提供全图像检出率、实际推理图像检出率和双方都推理的图像子集。大框和候选重复框按固定面积和 IoU 统计，用于核查图像。

```bash
python scripts/grounding/compare_runs.py pilot_baseline pilot_phrase_v2 \
  --references data/cache/grounding_runs/pilot_phrase_v2/stem_references.json
```

`stem_references.json` 按题号保存三元组 `[候选参考短语列表, 失败模式, 基线分析]`。人工审核表按图片填写，候选参考短语来自题干。打开对应五栏对比图后填写相关短语精确率、关键目标召回率、参考物遗漏、原生标记遮挡和方法优劣等字段。

`--phrase_strategy option_aware` 保留题干短语的优先级。题干无短语，或题目要求识别、比较或排序实体时，从全部选项补充未覆盖的物体。每个选项对同一短语最多计一次，按出现的选项数、短语词数降序及字典序分配剩余名额。`option_phrase_audit.json` 记录候选来源以及因预算或策略未纳入的短语。

```bash
python scripts/grounding/compare_option_runs.py \
  --skip-notes data/cache/grounding_runs/pilot_phrase_v3/skip_observations.json
```

三组对照读取同一固定子集。盲审图按图排列 A、B、C，使用固定种子打乱方法顺序。填写 `blind_manual_review.csv` 后，可通过独立的 `blind_method_mapping.csv` 还原每图的方法身份。

## 检测阈值、同类 NMS 和渲染

`--nms_iou 0.80` 在最终 `--max_boxes` 截断前抑制同标签的高重叠框。候选按置信度排序。标签仅做 Unicode、大小写、空格、连字符和边缘标点规范化。`nms_audit.json` 记录截断前的候选、被抑制的框、保留框和匹配 IoU。省略参数时不启用 NMS。

`--render_style low_clutter` 画随图像尺寸变化的 1–2 像素框线，类别、置信度和坐标保存在定位 JSON 中。默认值 `original` 使用原有的带标签框。对已完成的固定子集实验，可在 CPU 上生成统计、逐图框变化和同一检测结果的渲染对照。

```bash
python scripts/grounding/review_detection_runs.py --report_name pilot_v3_phase5
```

报告读取 `pilot_v3_threshold025`、`pilot_phrase_v3`、`pilot_v3_threshold035` 和 `pilot_v3_nms`。低干扰图复用 0.30 的框和 Top-1 裁剪，输出在新报告目录内。

## 正式交付与复现

正式运行使用 Python 3.10.22、PyTorch 2.7.1+cu118、Transformers 5.20.2、Pillow 12.3.0、Hugging Face Hub 2.6.0 和 CUDA Runtime 11.8，模型运行在 RTX 4090 的 `cuda:0`。模型及处理器使用 `IDEA-Research/grounding-dino-tiny` 的修订版 `a2bb814dd30d776dcf7e30523b00659f4f141c71`，随机种子从公共配置读取为 42。

取得仓库代码后，按项目数据说明准备 `.env`、CUDA 环境与冻结 ERQA 原图。如果原图缺失，先运行 `python scripts/data/download_erqa.py --use_existing_manifest`。核对 `configs/samples.json` 的 SHA256 为 `657dfe62eda1a44f994565a86196d0871ed84ec43d8fd00d6df7820f3c5c8f75`。若本地已有正式定位输出，先备份 `${PROJ_DATA_DIR}/cache/grounding` 和 `results/meta/` 下旧的 `grounding_boxes.json`、`grounding_summary.json`、`grounding_run_config.json`，再把这些旧输出移出正式路径。

```bash
python scripts/grounding/run_grounding.py \
  --model_id IDEA-Research/grounding-dino-tiny \
  --model_revision a2bb814dd30d776dcf7e30523b00659f4f141c71 \
  --phrase_strategy option_aware \
  --box_threshold 0.30 --text_threshold 0.25 --max_boxes 5 \
  --nms_iou 0.80 --render_style low_clutter
python scripts/grounding/verify_delivery.py
```

`option_aware` 优先保留题干名词短语，并为目标不足的题按选项支持数、短语词数和字典序补齐。模型后处理使用归一化坐标。高置信度优先的同类 NMS 在五框截断前执行，细框版在原图尺寸上绘制 1–2 像素边线。Top-1 以最高分框为基础，从原图按公共配置的 0.12 比例扩展裁剪。空短语跳过模型。跳过与实际推理后无框均逐字节保留原图，定位 JSON 中的 `detections` 为空，`crop_rel_path` 为 `null`。验证脚本在统计中区分两种原因。

正式元数据位于 `results/meta/grounding_boxes.json`、`grounding_summary.json` 和 `grounding_run_config.json`。带框图和裁剪分别位于 `${PROJ_DATA_DIR}/cache/grounding/boxed/` 和 `crops/`。共享压缩包 `grounding_cache.tar.gz` 只包含这两个图片目录。收到压缩包后先核对附带 SHA256，再将其解压到 `PROJ_DATA_DIR`。仓库同步使用轻量 JSON 和代码，图片、模型权重、原始数据与压缩包通过数据目录分发。

固定诊断子集和抽样规则保存在 `results/meta/grounding_diagnostic_subset.json`。题号按冻结清单排序。

> ERQA_12、ERQA_14、ERQA_15、ERQA_26、ERQA_77、ERQA_79、ERQA_80、ERQA_90、ERQA_98、ERQA_119、ERQA_126、ERQA_138、ERQA_164、ERQA_165、ERQA_216、ERQA_217、ERQA_252、ERQA_262、ERQA_299、ERQA_326、ERQA_352、ERQA_371、ERQA_391、ERQA_397

对各题型按题号排序后，使用同一个 `random.Random(42)` 按记录的配额无放回抽样。若当次抽样没有四图题，则继续抽样，最后恢复冻结清单的题目顺序。诊断子集含 24 题、47 图。统计中其余 226 题来自同一冻结数据，用于区分未参与策略开发的样本。

默认的图像统计以各组全部图像为分母。实际推理检出率以调用模型的图为分母，有框图裁剪率以有框图为分母。大框图指至少有一个面积达到画面 50% 的框。高重叠图指至少存在一对 IoU ≥ 0.80 的框，同类口径另要求规范化标签一致。绘制像素比例使用 JPEG 编码前被绘制改变的像素数除以原图像素总数。子集推理耗时由已同步的逐图检测耗时累加，端到端时间和显存峰值按完整进程记录。检出率与裁剪率衡量产物覆盖。

固定子集的历史消融和最终组合记录见 `results/meta/grounding_pilot_metrics.json`。历史缓存齐备时，可运行 `python scripts/grounding/build_delivery_review.py` 生成课程对照图、抽查索引和抽样规则。
