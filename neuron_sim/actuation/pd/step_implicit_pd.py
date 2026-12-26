"""Opt-in implicit feedback after ordinary actuation, before acceleration."""

from dataclasses import replace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan, step_extension
from neuron_sim.actuation.pd.implicit_pd_loaded_step.static import BINDING, fields

OPERATOR = Operator(
    name="step_implicit_pd",
    summary="Opt-in implicit feedback after ordinary actuation, before acceleration.",
    reference=(),
    kernel=(),
    static=(),
    host=("extension", "enable", "set_inputs"),
    device_entry=None,
    status="chip",
    internal=False,
)


def extension(model):
    """Declare only PD ports not already supplied by the rigid-body plan."""
    base = layout.table(model)
    state = tuple(layout.FieldSpec(name, shape, 'bool' if dtype == np.bool_ else 'real',
                                   'post_actuation', name)
                  for name, (shape, dtype) in fields(model).items() if name not in base)
    return step_extension.StepExtension(BINDING, 'post_actuation', state)


def enable(sim, *, mass_response, pd_speed=None, pd_drive=None, pd_brake=None, **initial):
    """Bind per-environment inverse inertia, targets, gains, masks and optional history.

    Both selection and enable masks default to false. Supply a fresh response
    with set_inputs when inertia changes. Use Sim.write for ctrl and qfrc_applied.
    Supply all three optional (nout, nk) envelope tables once, in output order.
    """
    model = sim._model
    curves = dict(pd_speed=pd_speed, pd_drive=pd_drive, pd_brake=pd_brake)
    if any(value is not None for value in curves.values()):
        if any(value is None for value in curves.values()):
            raise ValueError('Expected pd_speed, pd_drive and pd_brake together')
        tables = {name: np.array(value, dtype=model.dtype) for name, value in curves.items()}
        sim._model = replace(model, arrays={**model.arrays, **tables})
    try:
        step_extension.enable(sim, extension(sim._model), mass_response=mass_response, **initial)
    except Exception:
        sim._model = model
        raise


def set_inputs(sim, env_ids=None, **inputs):
    """Update PD inputs without replacing committed history or reset defaults."""
    drive = next((item for item in plan.declarations(sim._model)
                  if isinstance(item, plan.StepExtension) and item.binding == BINDING), None)
    if drive is None:
        raise ValueError('implicit PD is not enabled')
    allowed = {spec.name for spec in drive.state} - set(BINDING.writes)
    if inputs.keys() - allowed:
        raise ValueError(f'not PD inputs: {sorted(inputs.keys() - allowed)}')
    if sim._adapter:
        sim.write(env_ids, **inputs)
        return
    ids = sim._env_ids(env_ids)
    updates = {}
    for name, value in inputs.items():
        target = getattr(sim._data, name)
        shape = (len(ids), *target.shape[1:])
        if not isinstance(value, np.ndarray) or value.dtype != target.dtype or value.shape != shape:
            raise ValueError(f'{name}: expected shape {shape} and dtype {target.dtype}')
        updates[name] = value.copy()
    for name, value in updates.items():
        getattr(sim._data, name)[ids] = value
