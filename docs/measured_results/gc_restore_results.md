# GC restoration measurements

These are recovery measurements on the server at `GPU-host`, using the recovered GC validation cache and the checkpoint at `experiments/gc_10/train/best_model.pth`.

| Method | Model calls | Simulate seconds | Relative speed vs baseline |
|---|---:|---:|---:|
| baseline | 725 | 17.86658100131899 | 1.00x |
| paper_feature_sparse | 87 | 2.0887639727443457 | 8.55x |

The timing boundary is the `model.simulate` call with CUDA synchronization before and after. This is a recovery smoke benchmark for method identity and runtime. It is not yet the final multi-seed publication table.
| risk_budget_global_feature_sparse | 285 | 4.114382963627577 | 4.34x | 0.0944 |

This recovered risk-budget run is an engineering comparison. Its reported risk counters were zero in this configuration, so it does not yet establish calibrated risk behavior. The depth work therefore starts from the restored original method and will instrument the actual interaction refresh path before claiming a risk-controlled method.
