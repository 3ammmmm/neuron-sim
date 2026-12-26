# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/passive.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops, per-environment body mass.
"""Body-level gravity compensation on all generalized coordinates."""

import numpy as np

from neuron_sim.rigid.core.passive_gravcomp.static import BINDING as BINDING
from neuron_sim.rigid.core.passive_gravcomp.static import body_ids
from neuron_sim.primitives.support import reference as _support
from neuron_sim.types import Data, DisableBit, EnableBit, Model


def run(m: Model, d: Data, body_mass=None) -> Data:
    """Gravity compensation ``qfrc_gravcomp``, applied at ``xipos``.

    ``body_mass`` is the per-environment body mass record ``(nenv, nbody)`` the step uses
    (``body_override_com_pos.static.records``); None (default) takes the model's ``body_mass``.
    """
    if m.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("passive_gravcomp: enableflags SLEEP")
    disabled = m.opt.disableflags
    passive_disabled = (disabled & DisableBit.SPRING) and (disabled & DisableBit.DAMPER)
    bodies = body_ids(m)
    if passive_disabled or disabled & DisableBit.GRAVITY or not bodies.size or not np.any(m.opt.gravity):
        return d.replace(qfrc_gravcomp=np.zeros((d.nenv, m.nv), dtype=d.dtype))
    if body_mass is None:
        force = -m.opt.gravity * (m.body_mass[bodies] * m.body_gravcomp[bodies])[:, None]
        force = np.broadcast_to(force, (d.nenv, bodies.size, 3))
    else:
        mass = np.asarray(body_mass)[:, bodies]
        force = -m.opt.gravity * (mass * m.body_gravcomp[bodies])[..., None]
        force = np.broadcast_to(force, (d.nenv, bodies.size, 3)).astype(d.dtype)
    qfrc_gravcomp = _support.apply_ft(m, d, force, np.zeros_like(force), d.xipos[:, bodies], bodies)
    return d.replace(qfrc_gravcomp=qfrc_gravcomp)
