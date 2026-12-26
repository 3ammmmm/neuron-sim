# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Recursive Newton-Euler forces, without tendon-armature bias."""

import numpy as np

from neuron_sim.rigid.core.rne.static import BINDING as BINDING
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.primitives import scan as _scan
from neuron_sim.types import Data, DisableBit, EnableBit, Model


def rne(m: Model, d: Data, flg_acc: bool = False) -> Data:
    """Compute bias forces, optionally including the mass-times-qacc term."""
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("rne: enableflags SLEEP (awake-body filtering)")

    loc_cacc = np.zeros((m.nbody, d.nenv, 6), dtype=d.dtype)
    np.add.at(loc_cacc, m.dof_bodyid, (d.cdof_dot * d.qvel[..., None]).swapaxes(0, 1))
    if flg_acc:
        np.add.at(loc_cacc, m.dof_bodyid, (d.cdof * d.qacc[..., None]).swapaxes(0, 1))
    if not m.opt.disableflags & DisableBit.GRAVITY:
        loc_cacc[0, :, 3:] = -m.opt.gravity

    def cacc_fn(body_ids, carry):
        return loc_cacc[body_ids] if carry is None else loc_cacc[body_ids] + carry

    cacc = _scan.sweep_down(m, cacc_fn).swapaxes(0, 1)
    loc_cfrc = _math.inert_mul(d.cinert, cacc)
    loc_cfrc += _math.motion_cross_force(d.cvel, _math.inert_mul(d.cinert, d.cvel))
    loc_cfrc = loc_cfrc.swapaxes(0, 1)
    loc_cfrc[0] = 0

    def cfrc_fn(body_ids, carry):
        return loc_cfrc[body_ids] if carry is None else loc_cfrc[body_ids] + carry

    cfrc = _scan.sweep_up(m, cfrc_fn).swapaxes(0, 1)
    qfrc_bias = np.sum(d.cdof * cfrc[:, m.dof_bodyid], axis=-1)
    return d.replace(qfrc_bias=qfrc_bias)


def run(m: Model, d: Data) -> Data:
    """Segment entry point: mj_rne(flg_acc=0)."""
    return rne(m, d, flg_acc=False)
