"""Opt-in sample-and-hold. Configure seconds per sensor; reset through this module."""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime import launcher, plan, step_extension
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.step_extension import read_state as read_state
from neuron_sim.runtime.step_extension import reset as reset
from neuron_sim.sensors.core.sensor_schedule.static import BINDING, KEY, channels, fields


def configure(model, *, interval=None, delay=None, before=()):
    """Build a new model. Scalars broadcast; omitted settings use model seconds.

    ``before`` holds step extensions declared ahead of the schedule; they run on ``sensor_raw`` before it.
    """
    specs = channels(model, interval, delay)
    if interval is None and np.any(model.sensor_interval[:, 1]):
        raise NotImplementedError('sensor schedule requires zero initial phase')
    names = ('sensor_interval', 'sensor_delay', 'sensor_history')
    arrays = {name: np.zeros_like(getattr(model, name)) for name in names}
    arrays['sensor_historyadr'] = np.full_like(model.sensor_historyadr, -1)
    samples = model.sensor_history[:, 0].astype(np.int64)
    reserved = np.where(samples > 0, 2 + samples * (1 + model.sensor_dim), 0).sum()
    sizes = {**model.sizes, 'nhistory': model.nhistory - int(reserved)}
    raw = replace(model, sizes=sizes, arrays={**model.arrays, **arrays})
    state = tuple(FieldSpec(name, shape, kind, 'advance', name, zero=zero)
                  for name, (shape, kind, zero) in fields(raw, specs).items())
    extension = plan.StepExtension(BINDING, 'advance', state, static_config=((KEY, specs),))
    return step_extension.with_extensions(raw, *before, extension)


def enable(sim, *, interval=None, delay=None):
    """Enable once before stepping. Frame zero samples all channels, including after reset."""
    if plan.declarations(sim._model):
        raise ValueError('extensions already enabled')
    model = configure(sim._model, interval=interval, delay=delay)
    plan.build_plan(model)
    if sim._device == 'trn':
        launcher.set_recorder(sim._recorder)
    sim._model, sim._data = model, launcher.bind_batch(model, sim._data)
    if sim._device != 'trn':
        sim._step_initial = {spec.name: spec.zero for spec in plan.declarations(model)[0].state}
