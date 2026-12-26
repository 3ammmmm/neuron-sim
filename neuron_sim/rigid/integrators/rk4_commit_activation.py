# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c, src/engine/engine_support.c (MuJoCo 4.1.0).
# Changes: batched, step-scaled increments; grouped mj_nextActivation.
"""NKI writeback of the RK4 activation increment to the step-start state."""

import math
from itertools import groupby

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators.integrate_euler.static import integration_tables
from neuron_sim.types import DynType

OPERATOR = Operator(
    name="rk4_commit_activation",
    summary="Add the RK4 activation increment to the step-start activations and clamp the limited ones.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _rules(model):
    _, groups, _ = integration_tables(model)
    rules = [(None, ())] * model.na
    for kind, limited, disabled, addresses, owners in groups:
        for address, owner in zip(addresses, owners, strict=True):
            scale = None if disabled else 1.0
            if not disabled and kind == DynType.FILTEREXACT:
                tau = max(float(model.actuator_dynprm[owner, 0]), 1e-15)
                ratio = float(model.opt.timestep) / tau
                scale = -math.expm1(-ratio) / ratio
            bounds = tuple(map(float, model.actuator_actrange[owner])) if limited else ()
            rules[address] = scale, bounds
    return rules


def emit(cx, model, act, act_increment):
    """Return a new resident [128,G,1,na] tile; both inputs remain caller-owned."""
    if act.shape != (1, model.na) or act_increment.shape != act.shape:
        raise ValueError('expected activation and increment tiles with shape (1, na)')
    result = cx.temp(1, model.na)
    start = 0
    for (scale, bounds), run in groupby(_rules(model)):
        width = sum(1 for _ in run)
        old = act.cols(start, width)
        delta = act_increment.cols(start, width)
        value = result.cols(start, width)
        if scale is None:
            cx.issue('copy', value, old)
        else:
            if scale != 1.0:
                cx.issue('scale', value, delta, scale)
                delta = value
            cx.issue('add', value, old, delta)
        for op, bound in zip(('lt', 'ge'), bounds, strict=False):
            mask = cx.binary(op, value, bound)
            limit = cx.binary('fill', value, bound)
            cx.issue('copy_if', value, limit, mask)
            cx.release(limit)
            cx.release(mask)
        start += width
    return result
