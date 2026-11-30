# GeoRL-TPU Before vs. After Evaluation Report

- **Base Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`
- **GRPO Checkpoint:** `results/checkpoints/qwen25_coder_1_5b_grpo_tpu/best`
- **Validation Tasks:** 20

## Overall Comparison

| Metric | Base Model | GRPO-Tuned | Delta |
| :--- | :---: | :---: | :---: |
| **Pass@1 (Reward == 1.0)** | 0.0% | 0.0% | **+0.0 pp** |
| **Mean Reward** | 0.485 | 0.575 | **+0.090** |
| Tier 1: Format (`+0.1`) | 0.0% | 0.0% | +0.0 pp |
| Tier 2: Syntax & API (`+0.2`) | 95.0% | 80.0% | -15.0 pp |
| Tier 3: Execution (`+0.3`) | 45.0% | 65.0% | +20.0 pp |
| Tier 4: Correctness (`+0.4`) | 40.0% | 55.0% | +15.0 pp |

## Breakdown by Geospatial Category

| Category | Tasks | Base Pass@1 | GRPO Pass@1 | Base Mean Reward | GRPO Mean Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `crs_metric` | 6 | 0.0% | 0.0% | 0.400 | 0.600 |
| `postgis_sql` | 2 | 0.0% | 0.0% | 0.200 | 0.150 |
| `raster_spectral` | 6 | 0.0% | 0.0% | 0.600 | 0.717 |
| `vector_ops` | 6 | 0.0% | 0.0% | 0.550 | 0.550 |
