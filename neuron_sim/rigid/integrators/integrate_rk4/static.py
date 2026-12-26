# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: cached servo projection.
"""Static RK4 integration and rotational setpoint metadata."""

from dataclasses import replace

import numpy as np

from neuron_sim.actuation.core.actuation.static import tables as actuator_tables
from neuron_sim.types import BiasType, Binding, DisableBit

BINDING = Binding(
    segment="integrate_rk4",
    reads=("qpos", "qvel", "qacc", "act", "act_dot", "time", "actuator_length", "qacc_warmstart",
           "ctrl", "qfrc_applied", "xfrc_applied", "sensordata", "cacc", "cfrc_int", "cfrc_ext",
           "subtree_linvel", "subtree_angmom"),
    writes=("qpos", "qvel", "act", "time", "qacc", "qacc_warmstart"),
    calls=("forward",),
)


def stage_model(m):
    """Match mj_forwardSkip(..., skipsensor=1) without changing the caller's model."""
    if not m.nsensor or m.opt.disableflags & DisableBit.SENSOR:
        return m

    def build():
        options = replace(m.opt, disableflags=m.opt.disableflags | DisableBit.SENSOR)
        return replace(m, opt=options)

    return m.cache(("integrate_rk4", "stage_model"), build)


def advance_tables(m):
    """Separate Euler's scalar advance from RK4's stage-zero servo projection."""
    def build():
        if getattr(m, "nplastic", 0):
            raise NotImplementedError("integrate_rk4: plasticity")
        if not m.na or m.opt.disableflags & DisableBit.ACTUATION:
            return m, None
        period = actuator_tables(m)["period"]
        wrapped = np.flatnonzero((period > 0) & (m.actuator_actadr >= 0))
        if not wrapped.size:
            return m, None
        bias = m.actuator_biastype.copy()
        bias[wrapped] = BiasType.NONE
        scalar = replace(m, arrays={**m.arrays, "actuator_biastype": bias})
        projection = (m.actuator_actadr[wrapped], m.actuator_outadr[wrapped], period[wrapped])
        for array in projection:
            array.flags.writeable = False
        return scalar, projection

    return m.cache(("integrate_rk4", "advance"), build)
