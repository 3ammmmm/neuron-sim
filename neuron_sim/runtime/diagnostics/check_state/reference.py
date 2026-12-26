"""Flag bad state per environment using MuJoCo's mju_isBad predicate."""

import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.diagnostics.check_state.static import BINDING as BINDING
from neuron_sim.types import Data, EnableBit, Model


def run(m: Model, d: Data) -> Data:
    """OR BAD_STATE into flags without modifying or resetting input state."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("check_state: enableflags SLEEP (awake-DoF filtering)")

    maxval = np.asarray(1e10, dtype=d.dtype)
    bad = (
        np.any(~np.isfinite(d.qpos) | (np.abs(d.qpos) > maxval), axis=1)
        | np.any(~np.isfinite(d.qvel) | (np.abs(d.qvel) > maxval), axis=1)
        | np.any(~np.isfinite(d.qacc) | (np.abs(d.qacc) > maxval), axis=1)
    )
    mask = np.asarray(1 << bit("BAD_STATE"), dtype=d.flags.dtype)
    return d.replace(flags=d.flags | (bad.astype(d.flags.dtype) * mask))
