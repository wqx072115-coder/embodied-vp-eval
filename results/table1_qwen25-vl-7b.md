# Table 1: ERQA Visual Prompting Ablation (`qwen25-vl-7b`)

| Method | Overall Acc (%) | Action Reasoning | Multi-view Reasoning | Other | Pointing | Spatial Reasoning | State Estimation | Task Reasoning | Trajectory Reasoning | Neg Transfer (%) | Delta vs Raw |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Image (Baseline) | **38.00** | 39.1 | 9.1 | 0.0 | 50.0 | 39.6 | 54.3 | 52.2 | 28.6 | - | - |
| + Full-Image SoM | **39.20** | 39.1 | 18.2 | 14.3 | 27.3 | 35.9 | 54.3 | 60.9 | 40.5 | 11.20 | +1.20 |
| + Grounding Box & Coords | **36.80** | 30.4 | 9.1 | 14.3 | 40.9 | 35.9 | 48.6 | 69.6 | 33.3 | 10.80 | -1.20 |
| + Grounding-Guided Local SoM | **36.40** | 32.6 | 4.5 | 14.3 | 36.4 | 39.6 | 45.7 | 52.2 | 40.5 | 12.80 | -1.60 |
| + Local SoM & Self-Check (Ours) | **34.80** | 37.0 | 13.6 | 0.0 | 22.7 | 34.0 | 40.0 | 39.1 | 50.0 | 18.00 | -3.20 |
