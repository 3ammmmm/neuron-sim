"""Link arrays, temperatures and slider tables of the coupling Options are checked by name and value at attach."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling import solver
from neuron_sim.errors import OptionsError

SIM = SimpleNamespace(_model=SimpleNamespace(nbody=2), _data=SimpleNamespace(nenv=1, dtype=np.dtype(np.float32)))


@pytest.mark.parametrize('name, value', [('variant', 'cloth_rigid_coupling'), ('moisture', np.zeros((1, 2))),
                                         ('slider', {}), ('extra_state', {})])
def test_options_fields_are_not_link_arrays(name, value):
    arrays = dict(mesh=None, snapshot=None, attachments=None, **{name: value})
    with pytest.raises(OptionsError, match=f'coupling Options.links: {name} is an Options field, not a Link array'):
        solver._check_arrays(('cloth', 'rigid'), arrays, {})


def test_missing_link_arrays_are_named():
    with pytest.raises(OptionsError, match=r"the mpm-rigid link arrays: missing \['local_anchor'\], unknown \[\]"):
        solver._check_arrays(('mpm', 'rigid'), dict(values={}, axes={}), {})


def test_unknown_link_arrays_are_named():
    arrays = dict(fem=None, cloth=None, cable=None, segments=None, fem_cable=None, cloth_cable=None, bogus=None)
    with pytest.raises(OptionsError, match=r"the fem-cloth-cable link arrays: missing \[\], unknown \['bogus'\]"):
        solver._check_arrays(('fem', 'cloth', 'cable'), arrays, {})


def test_link_arrays_follow_the_variant():
    """With variant='pbd_cloth_anchor' the cloth-pbd link takes the arrays of the anchor step."""
    plain = dict(cloth=None, pbd=None, bindings=None, weights=None, rest_gap=None, compliance=None,
                 constraint_valid=None)
    solver._check_arrays(('cloth', 'pbd'), plain, {})
    with pytest.raises(OptionsError, match='missing .*particle'):
        solver._check_arrays(('cloth', 'pbd'), plain, {'variant': 'pbd_cloth_anchor'})


@pytest.mark.parametrize('pair, key, arrays, columns', [
    (('cloth', 'rigid'), 'cloth', dict(mesh=SimpleNamespace(nnode=4)), 4),
    (('cloth', 'rigid'), 'body', dict(mesh=SimpleNamespace(nnode=4)), 2),
    (('pbd', 'rigid'), 'pbd', dict(plan=SimpleNamespace(node_id=(5, 6, 7))), 3),
])
def test_temperature_columns_are_checked(pair, key, arrays, columns):
    wrong = np.zeros((1, columns + 1), np.float32)
    with pytest.raises(OptionsError, match=rf"temperature\['{key}'\] must have {columns} columns"):
        solver._temperature(SIM, pair, {key: wrong}, arrays)
    right = np.zeros((1, columns), np.float32)
    assert solver._temperature(SIM, pair, {key: right}, arrays)[f'temperature_{key}'].shape == (1, columns)


SLIDER = dict(arc_length=np.zeros((1, 2), np.float32), body_id=np.array([0, 1]), anchor=np.zeros(3),
              body_inv_mass=np.ones(2), inv_inertia=np.eye(3))


@pytest.mark.parametrize('changes, message', [
    (dict(arc_length=np.array([[0, np.nan]], np.float32)), 'slider arc_length must be finite'),
    (dict(body_inv_mass=np.array([1., -1.])), 'slider body_inv_mass must be finite and nonnegative'),
    (dict(body_inv_mass=np.nan), 'slider body_inv_mass must be finite and nonnegative'),
    (dict(inv_inertia=np.full((3, 3), np.inf)), 'slider inv_inertia must be finite'),
    (dict(anchor=np.array([0., 1e39, 0.])), 'slider anchor must be finite'),
    (dict(anchor=np.zeros(2)), r'slider anchor must broadcast to \(1, 2, 3\)'),
    (dict(body_inv_mass=np.ones(3)), r'slider body_inv_mass must broadcast to \(1, 2\)'),
    (dict(cable=1.7), 'slider cable must be an int cable slot'),
    (dict(cable=True), 'slider cable must be an int cable slot'),
    (dict(cable=1), 'slider cable must be an int cable slot below 1'),
])
def test_slider_values_are_checked(changes, message):
    with pytest.raises(OptionsError, match=f'coupling Options.slider: {message}'):
        solver._slider(SIM, dict(SLIDER, **changes), 1)


def test_slider_table_is_kept():
    table, arc = solver._slider(SIM, SLIDER, 1)
    assert table['body_inv_mass'].shape == (1, 2) and arc.shape == (1, 2)
