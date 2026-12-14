# STDDN Task 1

This repository tracks the recovery and deepening of the STDDN on-demand inference work.

## V6 training and cross-model experiments

- [任务一实验报告与图表](docs/TASK1_V6.md) · [STDDN 计时和训练记录](docs/measured_results/v6/) · [SPDiff 跨模型对照](docs/measured_results/spdiff/)
- Run `python scripts/verify_v6.py` for the offline audit. Training optimizations are opt-in via `training_reuse` (`original`, `direct`, `grid`).
- [STDDN training reproduction](scripts/reproduce_training.sh) · [STDDN time budgets](scripts/check_tradeoff.sh) · [SPDiff reproduction](scripts/reproduce_spdiff.sh)

## Previous inference candidate

The `fast` variant retains the archived risk-budget schedule and trained weights. It replays the causal simulation step, reconstructs history at refresh time, skips unused terminal EGNN coordinate outputs and short-circuits decisions already determined by cache age. The original `risk` path remains available for paired verification.

- [研究进展与实验边界](docs/DEPTH_ROUTE.md)
- [四场景结果及消融](docs/measured_results/v5/RESULTS.md)
- [复现实验](scripts/reproduce_depth.sh) and [offline evidence checks](scripts/verify_depth.py)

## Repository layout

- `archive/original_source` contains the original source snapshot used for recovery.
- `src/stddn` contains the recovered risk-budget project source.
- `src/depth_exploration` contains the earlier edge interaction-state exploration.
- `docs` contains restoration notes, experiment protocols, and measured results.
- Large datasets, checkpoints, generated caches, and logs are intentionally excluded from Git.

## Evidence rules

Every performance claim must identify the method version, dataset, checkpoint, timing boundary, warmup, seed, and output artifact. Smoke tests and compilation checks are engineering evidence only.
