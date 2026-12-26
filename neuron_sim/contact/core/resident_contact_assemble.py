"""Bind formal collision leaves to stage-local versions of physical fields."""

from functools import partial

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
from neuron_sim.runtime.resident_plan import Plan, Stage

OPERATOR = Operator(
    name="resident_contact_assemble",
    summary="Resident plan that binds the contact assembly leaves to stage-local versions of the fields.",
    reference=(),
    kernel=("build",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
    pattern="resident",
)


def _leaves(model):
    return model.cache((__name__, 'leaves'), lambda: contact_assemble._build(
        model.cast(np.float32), 1, resident=True).steps)


def _leaf(index, model):
    return _leaves(model)[index]


def build(model, G=1):
    if G != 1:
        raise ValueError('resident contact assembly requires G=1')
    inputs, values, latest, steps = {}, {}, {}, []
    for index, leaf in enumerate(_leaves(model)):
        sources = {}
        for name in leaf.input_names:
            if name not in latest:
                inputs[name] = name
            sources[name] = latest.get(name, name)
        targets = {name: f'{name}_{index}' for name in leaf.output_names}
        values.update((version, name) for name, version in targets.items())
        latest.update(targets)
        steps.append(Stage(f'contact_{index}', partial(_leaf, index), sources, targets))
    return Plan(inputs, values, tuple(steps), latest)
