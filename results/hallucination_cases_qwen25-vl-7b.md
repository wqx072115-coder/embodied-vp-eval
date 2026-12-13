# Hallucination & Visual-Prompt Transfer Report (`qwen25-vl-7b`)

## 1. Transfer Analysis vs. Raw Baseline
| Mode | Acc (%) | Pos Transfer (W→R) | Neg Transfer (R→W) | Net Gain (%) |
| :--- | :---: | :---: | :---: | :---: |
| `raw` | 38.00 | - | - | - |
| `som_full` | 39.20 | 31 (12.4%) | 28 (11.2%) | +1.20 |
| `grounding` | 36.80 | 24 (9.6%) | 27 (10.8%) | -1.20 |
| `local_som` | 36.40 | 28 (11.2%) | 32 (12.8%) | -1.60 |
| `self_check` | 34.80 | 37 (14.8%) | 45 (18.0%) | -3.20 |

## 2. Highlighted Qualitative Case IDs (for Report & 7-Min PPT)
- **Overload Hallucination → Recovered (`raw` ✓ → `som_full` ✗ → `local_som/self_check` ✓)**: `['ERQA_13', 'ERQA_180', 'ERQA_260', 'ERQA_261', 'ERQA_274', 'ERQA_286', 'ERQA_314', 'ERQA_358', 'ERQA_372', 'ERQA_391']`
- **Baseline Error → Recovered (`raw` ✗ → `local_som/self_check` ✓)**: `['ERQA_110', 'ERQA_126', 'ERQA_15', 'ERQA_155', 'ERQA_163', 'ERQA_165', 'ERQA_183', 'ERQA_191', 'ERQA_202', 'ERQA_207']`

## Self-check vs. local SoM
Paired questions: 250. Corrected: 34. Regressed: 38. Accuracy change: -1.60 percentage points.
