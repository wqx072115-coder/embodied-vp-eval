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

## 交付验收清单
- [ ] 提交 `results/meta/grounding_boxes.json` 至 GitHub（第一时间 unblock 局部掩码与主评测）；
- [ ] 抽查 20~30 张框选质量，调优 `box_threshold` 与目标短语抽取规则，减少明显漏框/误框；
- [ ] 挑选 2~3 组“定位框精准锁定小目标/关键交互区域”的对比 Case 图。
