"""Continuous elastic FEM inputs and device-independent frame references."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from tests.fem.core.test_fem_step_state import _case


@dataclass(frozen=True)
class Frame:
    reset: np.ndarray
    before: state.FemData
    after: state.FemData


def replay(mesh, entry):
    """Evaluate one frame from the supplied entry, including its current load."""
    step = fem_elastic_step(**state.elastic_inputs(mesh, entry))
    return state.elastic_outputs(entry, step)


def prepare(initial, previous, reset, acceleration):
    """Restore selected FEM rows before applying the new load to the whole batch."""
    fields = {}
    for spec in state.FIELDS:
        value = getattr(previous, spec.name).copy()
        value[reset] = getattr(initial, spec.name)[reset]
        fields[spec.name] = value
    fields['acceleration'] = acceleration.copy()
    return previous.replace(**fields)


def frames(count=7):
    """Return mesh, unloaded seed and a self-contained trajectory in logical row order.

    The first pulse targets one tet per environment through an exclusive node.
    After free recovery, even rows restart with the other tet loaded.
    """
    mesh, initial = _case(count)
    initial.valid.fill(True)
    initial.acceleration.fill(0)
    rows = np.arange(count)
    exclusive = np.array([4, 0])
    direction = np.array([2, -4, 8], initial.dtype)
    previous = initial
    result = []
    for index in range(11):
        reset = (index == 7) & (rows % 2 == 0)
        restarted = (index >= 7) & (rows % 2 == 0)
        age = np.where(restarted, index - 7, index - rows % 3)
        scale = np.select([age == 0, age == 1, age == 2], [1, 2, -2], default=0)
        load = np.zeros_like(initial.acceleration)
        target = (rows % 2 + restarted) % 2
        load[rows, exclusive[target]] = scale[:, None] * direction
        before = prepare(initial, previous, reset, load)
        previous = replay(mesh, before)
        result.append(Frame(reset, before, previous))
    return mesh, initial, tuple(result)
