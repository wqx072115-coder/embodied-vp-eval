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

# 1. 冒烟测试
python scripts/grounding/run_grounding.py --mock

# 2. GPU 真实运行
python scripts/grounding/run_grounding.py --box_threshold 0.30 --text_threshold 0.25
```

## 交付验收清单
- [ ] 提交 `results/meta/grounding_boxes.json` 至 GitHub（第一时间 unblock 局部掩码与主评测）；
- [ ] 抽查 20~30 张框选质量，调优 `box_threshold` 与目标短语抽取规则，减少明显漏框/误框；
- [ ] 挑选 2~3 组“定位框精准锁定小目标/关键交互区域”的对比 Case 图。
