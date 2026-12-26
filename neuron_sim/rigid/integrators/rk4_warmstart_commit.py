# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
"""Adapted from MuJoCo 4.1.0 engine_forward.c: mj_RungeKutta and mj_advance.

The inline commit is independent of contact geometry. The fused driver uses
the transient contact velocity's normal motion, invariant dynamics and single symmetric CG direction.
"""

from dataclasses import replace

import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.integrators import (
    rk4_finish_state as _rk4_finish_state,
    rk4_stage_contact_accel,
    rk4_transient_contact_velocity,
)
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
from neuron_sim.solver.core import warmstart_writeback
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="rk4_warmstart_commit",
    summary="Four contact RK4 stages of a free sphere, the committed state and the warm-start acceleration.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('rk4_warmstart_commit', rk4_transient_contact_velocity.BINDING.reads,
                  ('qpos', 'qvel', 'qacc_warmstart'))


def emit(cx, model, stage_qacc):
    """Snapshot F[3] into a fresh row, keeping the four acceleration rows live."""
    if stage_qacc.shape != (4, model.nv):
        raise ValueError('expected four RK4 acceleration rows of width nv')
    result = cx.temp(1, model.nv)
    warmstart_writeback.emit(cx, stage_qacc.rows(3, 1), result)
    return result


def _build(model, group):
    model = model.cast(np.float32)
    if (model.nmocap or model.nu or any(model.dof_damping) or any(model.jnt_stiffness)
            or any(model.body_ipos.flat) or any(model.geom_pos[model.geom_bodyid != 0].flat)):
        raise NotImplementedError('expected a centered undamped free sphere without actuators')
    model = replace(model, opt=replace(model.opt, ls_iterations=min(model.opt.ls_iterations, 2)))
    cx = _conv.Context(group)
    ports = dict(qpos=cx.temp(1, model.nq), qvel=cx.temp(1, model.nv), time=cx.temp(1, 1))
    ports.update(rk4_stage_contact_accel.dynamics(cx, model))
    cx.fields.update(ports)
    values = []
    constants, bounds = rk4_stage_contact_accel.parameters(cx, model, values)
    empty = cx.temp(1, 0)
    initial = ports['qpos'], ports['qvel'], empty, ports['time']
    velocities, accelerations = cx.temp(4, model.nv), cx.temp(4, model.nv)
    counts = cx.temp(4, 1, nl.int32)
    for stage, fraction in enumerate((0., .5, .5, 1.)):
        if stage:
            position, velocity, act, time = _rk4_stage_state.emit(
                cx, model, *initial, velocities.rows(stage - 1, 1), accelerations.rows(stage - 1, 1),
                empty, fraction * model.opt.timestep)
            cx.fields.update(qpos=position, qvel=velocity)
            cx.release(act)
            cx.release(time)
        cx.issue('copy', velocities.rows(stage, 1), cx.fields['qvel'])
        active, jacobian, qacc = rk4_stage_contact_accel.emit(cx, model, constants, bounds)
        cx.issue('copy', counts.rows(stage, 1), active.rows(0, 1))
        rate = rk4_stage_contact_accel._reshape(cx, qacc, 1, model.nv)
        cx.issue('copy', accelerations.rows(stage, 1), rate)
        for tile in (active, jacobian, qacc, rate):
            cx.release(tile)
        if stage:
            cx.release(position)
            cx.release(velocity)

    position, velocity, _ = _rk4_finish_state.emit(cx, model, *initial[:3], velocities, accelerations, cx.temp(4, 0))
    warmstart = emit(cx, model, accelerations)
    outputs = position, velocity, warmstart, accelerations, counts
    kernel = rk4_stage_contact_accel.wrap(cx, BINDING, ports, values, tuple(tile.slot for tile in outputs))
    return replace(kernel, output_names=(*BINDING.writes, 'stage_qacc', 'stage_ncon'))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))
