"""The cable term constants have the shapes the wirings document: scalars shared by all cables, (3,) vectors.

The wirings run each operator once per chain group, so a value given per environment or per edge would be
broadcast over the chains of a group and fail (or be applied per chain) at the first step. It is refused when the
term is attached and when Sim.configure changes it.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable import solver as cable
from neuron_sim.errors import OptionsError

SIM = SimpleNamespace(_data=SimpleNamespace(nenv=3, dtype=np.float32))
CHECKS = cable.Solver.CONSTANT_CHECKS


@pytest.mark.parametrize('term, constants', [
    ('cable_drag', dict(flow=(0.25, 0, -0.125), axial_drag=0.5, transverse_drag=2)),
    ('cable_drag', dict(flow=0.0, axial_drag=np.float32(0.5), transverse_drag=np.array(2.))),
    ('cable_buoyancy', dict(water_level=0.75, gravity=(0, 0, -9.75), density=2.5, area=0.0625)),
    ('cable_heat', dict(area=0.0625, conductivity=0.5, heat_capacity=4, transfer=0.25, ambient=290, edge_source=2)),
])
def test_documented_shapes_pass(term, constants):
    CHECKS[term](SIM, None, constants)


@pytest.mark.parametrize('term, constants, match', [
    ('cable_drag', dict(flow=(np.nan, 0, 0)), r'cable_drag flow: expected finite values; entry \(0,\) is nan'),
    ('cable_drag', dict(flow=np.zeros((3, 3))), r'cable_drag flow: expected a value broadcastable to \(3,\)'),
    ('cable_drag', dict(flow=(1, 0)), r'cable_drag flow: expected a value broadcastable to \(3,\)'),
    ('cable_drag', dict(axial_drag=np.full(3, .5)), r'cable_drag axial_drag: expected a value broadcastable to \(\)'),
    ('cable_drag', dict(transverse_drag=[2.]), r'cable_drag transverse_drag: expected a value broadcastable to \(\)'),
    ('cable_buoyancy', dict(water_level=np.zeros(3)), 'cable_buoyancy water_level: expected a value broadcastable'),
    ('cable_buoyancy', dict(gravity=np.zeros((3, 3))), r'cable_buoyancy gravity: .*broadcastable to \(3,\)'),
    ('cable_buoyancy', dict(density=np.ones(3)), 'cable_buoyancy density: expected a value broadcastable'),
    ('cable_buoyancy', dict(area=np.ones(4)), 'cable_buoyancy area: expected a value broadcastable'),
    ('cable_heat', dict(area=np.ones(3)), 'cable_heat area: expected a value broadcastable'),
    ('cable_heat', dict(conductivity=np.ones(3)), 'cable_heat conductivity: expected a value broadcastable'),
    ('cable_heat', dict(heat_capacity=np.ones(3)), 'cable_heat heat_capacity: expected a value broadcastable'),
    ('cable_heat', dict(transfer=np.ones(3)), 'cable_heat transfer: expected a value broadcastable'),
    ('cable_heat', dict(ambient=np.ones(3)), 'cable_heat ambient: expected a value broadcastable'),
    ('cable_heat', dict(edge_source=np.ones(3)), 'cable_heat edge_source: expected a value broadcastable'),
])
def test_other_shapes_and_a_nan_flow_are_refused(term, constants, match):
    with pytest.raises(OptionsError, match=match):
        CHECKS[term](SIM, None, constants)
