"""Re-evaluate activation dynamics at one resident RK4 stage."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.actuation.core import muscle as _muscle
from neuron_sim.actuation.core.actuation import kernel as actuation
from neuron_sim.rigid.integrators.rk4_stage_state.kernel import _advance
from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.types import DisableBit, DynType

OPERATOR = Operator(
    name="rk4_stage_actdot",
    summary="Activation rates at one resident RK4 stage from the step-start activation.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, model, act, previous_dot, stage_step):
    """Return a fresh act_dot tile in actuation layout [128,G,na,1].

    act is always the step-start activation; stage_step includes the timestep.
    The caller owns both inputs and the unchanged ctrl field [128,G,nu,1].
    """
    if act.shape != (model.na, 1) or previous_dot.shape != act.shape:
        raise ValueError('expected activation and rate tiles of shape (na, 1)')
    result = cx.temp(*act.shape)
    if not model.na:
        return result
    if model.opt.disableflags & DisableBit.ACTUATION:
        cx.issue('copy', result, previous_dot)
        return result
    if cx.fields['ctrl'].shape != (model.nu, 1):
        raise ValueError('expected ctrl of shape (nu, 1)')
    model = model.cast(np.float32)
    groups = tables(model)
    state = cx.temp(*act.shape)
    _advance(cx, state, act, previous_dot, float(stage_step))
    control = actuation._control(cx, model, groups)
    for kind, indices in groups['dyn']:
        if kind == DynType.NONE:
            continue
        if kind == DynType.MUSCLE:
            plans = _muscle.coefficients(model, {'dyn': ((kind, indices),), 'gain': (), 'bias': ()})
            fields = cx.fields
            try:
                cx.fields = dict(fields, act=state, act_dot=result)
                _muscle.emit(cx, model, control, plans, ())
            finally:
                cx.fields = fields
            continue
        for idx in indices:
            adr = int(model.actuator_actadr[idx])
            dst = result.rows(adr, 1)
            cx.issue('copy', dst, control.rows(int(model.actuator_ctrladr[idx]), 1))
            if kind in (DynType.FILTER, DynType.FILTEREXACT):
                activation = state.rows(adr, 1)
                actuation._wrap(cx, dst, activation, float(groups['period'][idx]))
                cx.issue('sub', dst, dst, activation)
                cx.issue('scale', dst, dst, 1. / max(float(model.actuator_dynprm[idx, 0]), 1e-15))
            elif kind != DynType.INTEGRATOR:
                raise NotImplementedError(f'unsupported RK4 activation dynamics: {kind}')
    cx.release(control)
    cx.release(state)
    return result
