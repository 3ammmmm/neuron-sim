# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched cacc scan.
"""Rebuildable MuJoCo C references for the acceleration part of post-constraint RNE."""

from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc
from neuron_sim.types import DisableBit

_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass
class AccCase:
    integration: np.ndarray
    qacc: np.ndarray
    body_ids: np.ndarray
    cacc: np.ndarray


def integration_state(mjm, source):
    state = np.empty(mujoco.mj_stateSize(mjm, _STATE))
    mujoco.mj_getState(mjm, source, state, _STATE)
    return state


def _forward_state(mjm, state):
    source = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, source, state, _STATE)
    mujoco.mj_forward(mjm, source)
    return source


def make_cases(mjm, source, dof, delta):
    """Evaluate each prescribed qacc on an independent double-precision C state."""
    state = integration_state(mjm, source)
    original = _forward_state(mjm, state).qacc.copy()
    changed = original.copy()
    changed[dof] += delta
    cases = []
    for qacc in (original, changed):
        prepared = _forward_state(mjm, state)
        prepared.qacc[:] = qacc
        mujoco.mj_rnePostConstraint(mjm, prepared)
        cases.append(AccCase(state.copy(), qacc, np.arange(mjm.nbody), prepared.cacc.copy()))
    return cases


def prepare_case(mjm, case):
    """Rebuild the segment input in fresh MjData, without reading the C answer."""
    source = _forward_state(mjm, case.integration)
    source.qacc[:] = case.qacc
    return source


def replay(mjm, cases, dtype=np.float64):
    """Replay the acceleration pass of mj_rnePostConstraint in the requested precision."""
    model = put_model(mjm)
    sources = [prepare_case(mjm, case) for case in cases]
    inputs = [np.stack([getattr(source, field) for source in sources], dtype=dtype)
              for field in ("cdof", "cdof_dot", "qvel", "qacc")]
    assert all(field.dtype == dtype for field in inputs)
    local = postconstraint_dof_acc(model, *inputs)
    assert local.dtype == dtype
    cacc = np.zeros_like(local)
    if not model.opt.disableflags & DisableBit.GRAVITY:
        cacc[:, 0, 3:] = -model.opt.gravity.astype(dtype)
    for body in range(1, model.nbody):
        cacc[:, body] = cacc[:, model.body_parentid[body]] + local[:, body]
    assert cacc.dtype == dtype
    return {"cacc": np.stack([row[case.body_ids] for row, case in zip(cacc, cases, strict=True)])}
