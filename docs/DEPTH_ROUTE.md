# Depth route

The active route is a core interaction-module refinement for STDDN.

## Implemented mechanism

`st_model.py` loads the recovered `EdgeInteractionStateUpdater` checkpoint inside the cached pedestrian interaction path. The updater predicts the next interaction state and a calibrated risk value from the cached node state, edge features, neighbor states, self features, and cache age.

The new local branch adds a second mechanism. When a selected target requires a refresh, it builds a dependency-closed local subgraph, runs the original STDDN interaction encoder on that subgraph, and merges only the refreshed target rows into the full cache. Unselected rows continue through the learned interaction-state update path.

This changes the core interaction representation update. It is deeper than changing only the outer simulation schedule, while preserving the original STDDN encoder and decoder.

## Current evidence

The GC controlled comparison uses threshold 0.95, risk fraction 0.20, check interval 16, maximum cache age 128, and two local dependency layers. Two independent processes measured 4.863 and 4.802 seconds for the local method. The paired baseline measured 17.852 and 17.828 seconds. MAE was 1.089037 for the local method and 1.118242 for the baseline.

The local method currently has a higher collision count than the baseline in this recovered evaluation path. The metric coverage is also incomplete because the evaluator reports only finite prediction and label pairs. The result therefore supports continued development of the core-module route, but it does not establish a final publication claim.

## Next technical gate

The next gate is a controlled safety-aware refresh study. It should compare risk-only local refresh, risk plus topology refresh, and the original global edge refresh on the same valid evaluation subset. The comparison must report finite-label coverage, collision count, MAE, FDE, refresh calls, effective source nodes, and the exact checkpoint hash.
