"""Buoyancy switched on as a cable term: its nodal force reaches the external force of the bound frame."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from neuron_sim import ops
from tests.cable.core import test_cable_step_entry as cases

COUNT = 7
WATER = dict(water_level=0.75, gravity=(0, 0, -9.75), density=2.5, area=0.0625)


def attached(*terms, count=COUNT):
    """A Sim on the simulator with the first frame of the step entry cases and ``terms`` switched on."""
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    sim = Sim(XML, count, 'sim')
    target, controls = cases.inputs(count, 0, None)
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls, terms=terms))
    return sim, target


def placed(snapshot, call, nodes=(), segments=()):
    """The named node and segment outputs of ``call(chains)`` over the live chains, on the cable grid."""
    from neuron_sim.cable.solver import chains

    out = {}
    grid = snapshot['position'].shape[:-1]
    for group in chains(snapshot):
        if not len(group.edges):
            continue
        result = call(group)._asdict()
        for name in (*nodes, *segments):
            value = np.asarray(result[name])
            group.place(out.setdefault(name, np.zeros(grid + value.shape[2:], value.dtype)), value,
                        segment=name in segments)
    return out


def close(actual, expected):
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    assert actual.shape == expected.shape
    bound = 64 * np.finfo(np.float32).eps * (1 + np.abs(expected).max(initial=0))
    assert np.abs(actual - expected).max(initial=0) <= bound


@pytest.mark.simulator
def test_buoyancy_term():
    sim, target = attached(ops.Use('cable_buoyancy', **WATER))
    bound = sim._data.controls.copy()
    reference = ops.reference('cable_buoyancy')
    expected = placed(target, lambda group: reference(
        group.nodes(target['position']), group.edges, WATER['water_level'], WATER['gravity'], WATER['density'],
        WATER['area'], group.nodes(target['fixed'])), nodes=('node_force',))['node_force']
    assert np.any(expected != 0)
    sim.step()
    controls = sim._data.controls
    close(controls[..., 1:4], bound[..., 1:4] + expected)
    equal(controls[..., 0], bound[..., 0])
    equal(controls[..., 4:], bound[..., 4:])
