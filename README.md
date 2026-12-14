# STDDN Task 1

This repository tracks the recovery and deepening of the STDDN on-demand inference work.

## Scope

The current task keeps the original cache/on-demand refresh method as the baseline. The active research route is depth. The planned change is to connect edge-level interaction-state prediction to the STDDN interaction-feature refresh decision, so the learned state is used inside the core refresh path and can decide which interaction features need recomputation.

## Repository layout

- `archive/original_source` contains the original source snapshot used for recovery.
- `src/stddn` contains the recovered risk-budget project source.
- `src/depth_exploration` contains the earlier edge interaction-state exploration.
- `docs` contains restoration notes, experiment protocols, and measured results.
- Large datasets, checkpoints, generated caches, and logs are intentionally excluded from Git.

## Evidence rules

Every performance claim must identify the method version, dataset, checkpoint, timing boundary, warmup, seed, and output artifact. Smoke tests and compilation checks are engineering evidence only.
