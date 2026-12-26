"""Field snapshots from one host Data frame."""

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="batch_state_view",
    summary="Copy selected Data fields for chosen environment rows in request order.",
    reference=("batch_state_view",),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def batch_state_view(data, *fields, nenv, env_ids=None):
    """Read independent arrays in request order, preserving duplicate rows.

    Pass the logical nenv before padding. None selects all real rows, []
    selects none. As in Sim.read, repeated names give one dictionary entry.
    """
    if isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)):
        raise TypeError("nenv must be an integer")
    if not 0 <= nenv <= data.nenv:
        raise ValueError("nenv outside stored batch")
    ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise TypeError("env_ids must be a one-dimensional integer sequence")
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError("env_ids out of range")
    ids = ids.astype(np.intp, copy=False)

    snapshot = {}
    for name in fields:
        if not isinstance(name, str) or name not in data.__dataclass_fields__ or name in ("nenv", "dtype"):
            raise ValueError(f"unknown field {name!r}")
        snapshot[name] = getattr(data, name)[ids]
    return snapshot
