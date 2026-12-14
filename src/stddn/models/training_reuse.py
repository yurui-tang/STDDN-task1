"""Optional per-forward reuse in the STDDN training ODE. No state survives the call."""

from contextlib import contextmanager
from models.depth import SingleFramePedestrians


@contextmanager
def reuse_training_state(model, mode="grid"):
    """Wrap one forward on a non-shared model, before backward. No detached features.

    The cache key includes object identity and the version counter. Keeping a reference
    to each input prevents id reuse. Temperatures and grid geometry must be constant
    within the single forward. This is not a cache across optimizer updates.
    """
    if mode not in ("original", "direct", "grid"):
        raise ValueError(mode)
    ode = model.odefunc
    names = ("get_heading_direction", "position_to_grid_probs")
    old = {k: vars(ode)[k] for k in names if k in vars(ode)}
    project = ode.position_to_grid_probs
    cache = {}
    counts = dict(requests=0, projections=0)

    def memo(coords):
        counts["requests"] += 1
        key = (id(coords), coords._version)
        if key in cache:
            return cache[key][1]
        counts["projections"] += 1
        grid = project(coords)
        cache[key] = (coords, grid)
        return grid

    try:
        if mode != "original":
            ode.get_heading_direction = SingleFramePedestrians.get_heading_direction
        if mode == "grid":
            ode.position_to_grid_probs = memo
        yield counts if mode == "grid" else None
    finally:
        cache.clear()
        for k in names:
            if k in old:
                setattr(ode, k, old[k])
            elif k in vars(ode):
                delattr(ode, k)
