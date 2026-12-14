# GC edge-state depth experiment

## Research question

Can the learned edge interaction-state predictor be used to update only the dependency-closed local interaction subgraph, while preserving cached interaction states for unaffected pedestrians?

This test separates the architectural change from a simple refresh-frequency change. The candidate modifies the core cached interaction path in `models/st_model.py` and re-encodes selected targets through the original STDDN interaction encoder.

## Candidate method

`learned_edge_interaction_state_local` uses the recovered edge-state checkpoint and the following configuration.

| Setting | Value |
|---|---:|
| dataset | GC |
| checkpoint | `edge_interaction_state_error_risk_v4_e025.pth` |
| uncertainty threshold | 0.95 |
| risk fraction | 0.20 |
| maximum cache age | 128 |
| interaction-state check interval | 16 |
| topology-triggered refresh | disabled for this controlled comparison |
| local dependency layers | 2 |
| seed | 777 and 778 |

At a refresh event, the candidate builds a compact subgraph around selected targets, runs the original encoder only on that subgraph, and merges the refreshed target rows back into the full cache. At a local refresh, unselected rows retain the previous cached representation. This historical experiment used a finite-pair MAE. See the [current protocol](../DEPTH_ROUTE.md) for the full-label comparison.

## Measured comparison

The numbers below come from two independent processes with the same dataset, checkpoint, and configuration. The baseline and global edge method were executed in the same process as each candidate for direct timing context.

| Method | Time in seconds | MAE | FDE | Collision count | Model calls | Local refresh steps | Risk refresh steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| STDDN baseline, seed 777 | 17.852 | 1.118242 | 1.132650 | 746 | 725 | 0 | 0 |
| Global edge state, seed 777 | 4.668 | 1.110787 | 1.128797 | 732 | 118 | 0 | 0 |
| Local edge state, seed 777 | 4.863 | 1.089037 | 1.115273 | 758 | 123 | 122 | 8 |
| STDDN baseline, seed 778 | 17.828 | 1.118242 | 1.132650 | 746 | 725 | 0 | 0 |
| Global edge state, seed 778 | 4.651 | 1.110787 | 1.128797 | 732 | 118 | 0 | 0 |
| Local edge state, seed 778 | 4.802 | 1.089037 | 1.115273 | 758 | 123 | 122 | 8 |

Relative to the paired baseline, the local candidate reduced simulation time by approximately 3.67 times on seed 777 and 3.71 times on seed 778. Its runtime was close to the global edge-state variant while using 690 effective source-node updates in the reported run. The candidate reduced MAE by approximately 2.61 percent relative to the baseline and reduced FDE by approximately 1.54 percent. Collision count increased from 746 to 758, so the candidate does not satisfy every safety metric yet.

## Evidence limits

The evaluation reports metrics only on finite prediction and label pairs. The valid-label fraction is about 0.127 in this recovered evaluation path, and thousands of label positions remain outside that mask. These results are development evidence for the core-module route. They are not a four-dataset or publication-ready claim.

The earlier local-refresh settings are retained as negative evidence. Enabling topology-triggered local refresh produced 9.35 to 9.79 seconds on GC because the topology detector generated too many local encoder calls. The selected configuration disables that trigger for this controlled test and retains new-entry events, calibrated risk events, and the cache-age mechanism.

## Evidence files

- `gc_edge_local_refresh_thr95_i128_rf20_no_topology_check16.log`
- `gc_edge_local_refresh_thr95_i128_rf20_no_topology_check16_seed778.log`
- `gc_edge_local_refresh_thr95_i128_no_topology_check16.log`
- `gc_edge_local_refresh_thr80_i16_rf80_check8.log`
- `gc_edge_local_refresh_thr95_i32_rf80_top110_pat3.log`
- `gc_edge_local_refresh_thr95_i64_no_topology.log`
- `gc_edge_global_depth_thr80_i16_rf80_check8.log`
