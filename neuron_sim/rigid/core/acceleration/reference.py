# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/forward.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Non-constraint forces and accelerations using the factored mass matrix."""

from neuron_sim.rigid.core.acceleration.static import BINDING
from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.core.solve_m import reference as solve_m
from neuron_sim.types import Data, EnableBit, IntegratorType, Model

__all__ = ["BINDING", "run"]


def run(m: Model, d: Data) -> Data:
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("acceleration: enableflags SLEEP (awake-DoF filtering)")
    if m.opt.integrator == IntegratorType.DISCRETE:
        raise NotImplementedError("acceleration: DISCRETE integrator (implicit effective metric)")
    qfrc_smooth = d.qfrc_passive - d.qfrc_bias + d.qfrc_applied + d.qfrc_actuator
    qfrc_smooth += _support.xfrc_accumulate(m, d)
    qacc_smooth = solve_m.solve(m, d.qLD, d.qLDiagInv, qfrc_smooth)
    return d.replace(qfrc_smooth=qfrc_smooth, qacc_smooth=qacc_smooth)
