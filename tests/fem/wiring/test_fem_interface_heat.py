import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.fem.wiring import fem_interface_heat as glue
from tests.fem.core.test_fem_step_state import _case
from tests.fem.wiring.test_fem_aniso_conduction import _stepped


def _constants(**extra):
    mesh, _ = _case()
    faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
    face_a, face_b = np.array([0]), np.array([len(faces) - 1])
    return mesh, dict(points_a=mesh.reference[faces[face_a]].mean(axis=1).astype(np.float32), face_a=face_a,
                      points_b=mesh.reference[faces[face_b]].mean(axis=1).astype(np.float32), face_b=face_b,
                      capacity=np.float32(2), resistance=np.float32(.5), active=True, **extra)


def _expected(mesh, constants, entry, fraction_a=None, fraction_b=None):
    side = ops.reference('fem_interface_heat', 'InterfaceSide')
    temperature, capacity = entry['temperature'], constants['capacity']
    expected = ops.reference('fem_interface_heat')(
        side(mesh.reference, mesh.tets, constants['points_a'], constants['face_a'], entry['position'], temperature,
             capacity, fraction_a),
        side(mesh.reference, mesh.tets, constants['points_b'], constants['face_b'], entry['position'], temperature,
             capacity, fraction_b),
        constants['resistance'], entry['dt'][:, 0])
    assert np.any(expected.pair_heat != 0)
    return temperature + (expected.temperature_a - temperature) + (expected.temperature_b - temperature)


def test_fem_interface_heat_after_step():
    mesh, constants = _constants(fraction=None)
    entry = _stepped()
    state = _stepped(ops.Use('fem_interface_heat', **constants))
    assert_array_equal(state['temperature'], _expected(mesh, constants, entry))


def test_fem_interface_heat_fraction_defaults_to_none():
    mesh, constants = _constants()
    entry = _stepped()
    state = _stepped(ops.Use('fem_interface_heat', **constants))
    assert_array_equal(state['temperature'], _expected(mesh, constants, entry))


def test_fem_interface_heat_one_fraction_array_serves_both_sides():
    fraction = np.array([.5], np.float32)
    mesh, constants = _constants(fraction=fraction)
    entry = _stepped()
    state = _stepped(ops.Use('fem_interface_heat', **constants))
    assert_array_equal(state['temperature'], _expected(mesh, constants, entry, fraction, fraction))


def test_fem_interface_heat_fraction_per_side():
    fraction_a, fraction_b = np.array([.5], np.float32), np.array([.25], np.float32)
    mesh, constants = _constants(fraction=(fraction_a, fraction_b))
    entry = _stepped()
    state = _stepped(ops.Use('fem_interface_heat', **constants))
    assert_array_equal(state['temperature'], _expected(mesh, constants, entry, fraction_a, fraction_b))


@pytest.mark.parametrize('fraction', [.5, np.array([.5, .25], np.float32), np.array([.5, .25, 1], np.float32)])
def test_fem_interface_heat_fraction_that_is_not_a_pair_of_sides_is_shared(fraction):
    fraction_a, fraction_b = glue._fractions(fraction)
    assert fraction_a is fraction and fraction_b is fraction


def test_fem_interface_heat_fraction_tuple_splits_by_side():
    assert glue._fractions(None) == (None, None)
    pair = (np.array([.5]), np.array([.25]))
    assert glue._fractions(pair) is pair
