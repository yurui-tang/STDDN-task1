# Depth route

The active route is the recovered edge-aware interaction-state refresh branch.

`st_model.py` now loads an optional `EdgeInteractionStateUpdater` checkpoint and uses it inside the cached interaction-feature path. The controller combines predicted interaction-state risk, topology turnover, new-entry events, and cache age to decide whether to refresh the interaction context. The branch remains an experimental candidate until the checkpoint identity, runtime configuration, and four-dataset measurements are verified.
