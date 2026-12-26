"""FEM term constants that used to be left to the operators are checked when the topic is attached.

``fem_phase_enthalpy`` (plateau_fraction, the material and phase constants), the face constants of
``fem_heat_transfer`` (heat_flux, convection and ambient, one value per boundary face), ``fem_interface_tie``
(weights_a and weights_b, area, coefficients, nodes) and the other constants of ``fem_open_interface_heat``
(weights, cutoff, residual, area, resistance, capacity). Before, a bad value failed every environment at the
first step (or the attach) with a message that named neither the term nor the constant.
"""

import numpy as np
import pytest

from neuron_sim import fem, ops
from neuron_sim.errors import OptionsError
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_open_interface_heat import CONSTANTS as INTERFACE
from tests.fem.wiring.test_fem_phase_enthalpy import CONSTANTS as PHASE
from tests.fem.wiring.test_term_constants import _attach
from tests.fem.wiring.test_term_rows import _tie

HEAT = dict(conductivity=np.float32(1), heat_capacity=np.float32(2), heat_flux=np.float32(0),
            convection=np.float32(0), ambient=np.float32(0))


def _faces(mesh):
    return len(ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces)


@pytest.mark.parametrize('changes, match', [
    (dict(plateau_fraction=np.float32(1.5)), r'plateau_fraction: expected values in \[0, 1\], got 1.5'),
    (dict(plateau_fraction=np.float32(np.nan)), r'plateau_fraction: expected values in \[0, 1\], got nan'),
    (dict(solid_capacity=np.float32(0)), 'solid_capacity: expected finite values > 0, got 0.0'),
    (dict(liquid_capacity=np.array([[3, 3], [np.nan, 3]], np.float32)), 'liquid_capacity: expected finite values > 0; '
                                                                       'row 1'),
    (dict(latent_heat=np.float32(-1)), 'latent_heat: expected finite values >= 0'),
    (dict(solid_conductivity=np.ones(5, np.float32)), r'solid_conductivity: expected a value broadcastable to '
                                                      r'\(2, 2\)'),
    (dict(solidus=np.float32(np.inf)), 'solidus: expected finite values'),
    (dict(solidus=np.float32(275), liquidus=np.float32(274)), 'solidus: expected solidus <= liquidus; row 0 node 0'),
    (dict(convection=np.float32(-.5)), 'convection: expected finite values >= 0'),
    (dict(heat_flux=np.ones(3, np.float32)), r'heat_flux: expected a value broadcastable to \(2, '),
])
def test_bad_phase_constants_are_refused_at_attach(changes, match):
    with pytest.raises(OptionsError, match=rf'fem Options\.terms: fem_phase_enthalpy {match}'):
        _attach(ops.Use('fem_phase_enthalpy', **{**PHASE, **changes}))


def test_phase_constants_per_node_and_per_face_are_taken():
    def term(mesh):
        nnode, nface = len(mesh.reference), _faces(mesh)
        return ops.Use('fem_phase_enthalpy', **{
            **PHASE, 'solidus': np.full(nnode, 272, np.float32), 'liquidus': np.full((2, nnode), 274, np.float32),
            'plateau_fraction': np.full((2, nnode), .5, np.float32), 'ambient': np.full(nface, 300, np.float32)})

    _attach(term)


def test_heat_transfer_face_constants_follow_the_boundary_faces():
    mesh, _ = _case(2)
    nface = _faces(mesh)
    _attach(ops.Use('fem_heat_transfer', **{**HEAT, 'heat_flux': np.zeros(nface, np.float32),
                                            'ambient': np.zeros((2, nface), np.float32)}))
    for name in ('heat_flux', 'convection', 'ambient'):
        with pytest.raises(OptionsError, match=rf'fem_heat_transfer {name}: expected a value broadcastable to '
                                               rf'\(2, {nface}\), got shape \({nface + 1},\)'):
            _attach(ops.Use('fem_heat_transfer', **{**HEAT, name: np.zeros(nface + 1, np.float32)}))
    with pytest.raises(OptionsError, match=r'fem_heat_transfer ambient: expected finite values; row 1'):
        ambient = np.zeros((2, nface), np.float32)
        ambient[1, 0] = np.nan
        _attach(ops.Use('fem_heat_transfer', **{**HEAT, 'ambient': ambient}))


def test_configure_checks_the_face_shape():
    mesh, data = _case(2)
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_heat_transfer', **HEAT),)))
    with pytest.raises(OptionsError, match='fem_heat_transfer convection: expected a value broadcastable'):
        sim.configure('fem_heat_transfer', convection=np.zeros(_faces(mesh) + 2, np.float32))


def _tie_term(**changes):
    return lambda mesh: ops.Use('fem_interface_tie', **{**_tie(mesh), **changes})


@pytest.mark.parametrize('changes, match', [
    (dict(weights_a=np.array([.25, .25, .25], np.float32)), r'weights_a: expected barycentric weights in \[0, 1\] '
                                                            r'summing to 1 within 3 eps of float32 on the live ties '
                                                            r'\(active, area != 0\); row 0 tie 0'),
    (dict(weights_b=np.array([1.5, -.25, -.25], np.float32)), 'weights_b: expected barycentric weights'),
    (dict(weights_a=np.array([np.nan, .5, .5], np.float32)), 'weights_a: expected barycentric weights'),
    (dict(area=-.5), 'area: expected finite values >= 0, got -0.5'),
    (dict(normal_stiffness=np.nan), 'normal_stiffness: expected finite values >= 0, got nan'),
    (dict(tangent_damping=np.array([[.5, .5], [.5, -1]])), 'tangent_damping: expected finite values >= 0; row 1'),
    (dict(active=1), 'active: expected booleans, got 1'),
    (dict(active=np.ones(3, bool)), r'active: expected booleans broadcastable to \(2, 2\)'),
])
def test_bad_tie_constants_are_refused_at_attach(changes, match):
    with pytest.raises(OptionsError, match=rf'fem Options\.terms: fem_interface_tie {match}'):
        _attach(_tie_term(**changes))


def test_tie_tables_are_checked_on_the_live_ties_only():
    def padded(mesh, pad, **changes):
        constants = _tie(mesh)
        nodes = {name: np.concatenate([constants[name], np.full((1, 3), pad, constants[name].dtype)])
                 for name in ('nodes_a', 'nodes_b')}
        weights = np.concatenate([constants['weights_a'], np.zeros((1, 3), np.float32)])
        return ops.Use('fem_interface_tie', **{**constants, **nodes, 'weights_a': weights, 'weights_b': weights,
                                               **changes})

    # a padding row that is inactive or has zero area may hold any ids and weights, as the operator allows
    _attach(lambda mesh: padded(mesh, -1, active=np.array([True, True, False])))
    _attach(lambda mesh: padded(mesh, 99, area=np.array([.5, .5, 0])))
    with pytest.raises(OptionsError, match=r'fem_interface_tie nodes_a: expected node indices 0\.\.5 on the live '
                                           r'ties'):
        _attach(lambda mesh: padded(mesh, 99))
    with pytest.raises(OptionsError, match='fem_interface_tie nodes_b: expected the shape of nodes_a'):
        _attach(lambda mesh: ops.Use('fem_interface_tie', **{**_tie(mesh), 'nodes_b': _tie(mesh)['nodes_b'][:1]}))


def test_tie_weights_at_the_operator_tolerance_are_taken():
    """A sum off by one float32 eps (1 + 2**-23) is within the operator's 3 eps, so it is taken here too."""
    weights = np.array([.25, .25, .5 + 2.0 ** -23], np.float32)
    assert weights.sum() == np.float32(1) + np.finfo(np.float32).eps
    _attach(_tie_term(weights_a=np.tile(weights, (2, 1))))


@pytest.mark.parametrize('changes, match', [
    (dict(weights_a=np.array([.2, .3, .4], np.float32)), r'weights_a: expected barycentric weights in \[0, 1\] '
                                                         r'summing to 1 within 4 eps of float32 on the bound rows'),
    (dict(weights_b=np.array([1.2, -.2, 0], np.float32)), 'weights_b: expected barycentric weights'),
    (dict(cutoff=np.float32(0)), 'cutoff: expected finite values > 0, got 0.0'),
    (dict(residual=np.float32(1.5)), r'residual: expected values in \[0, 1\], got 1.5'),
    (dict(area=np.array([1, np.inf], np.float32)), r'area: expected finite values >= 0; entry \(1,\) is inf'),
    (dict(resistance=np.float32(np.nan)), r'resistance: expected values > 0 \(inf insulates\), got nan'),
    (dict(resistance=np.float32(0)), r'resistance: expected values > 0'),
    (dict(capacity=np.float32(-1)), 'capacity: expected finite values >= 0, got -1.0'),
    (dict(capacity=np.float32(0)), 'capacity: expected capacity > 0 on every node a bound pair heats; row 0 node'),
    (dict(capacity=np.ones(4, np.float32)), r'capacity: expected a value broadcastable to \(2, 6\)'),
])
def test_bad_open_interface_constants_are_refused_at_attach(changes, match):
    with pytest.raises(OptionsError, match=rf'fem Options\.terms: fem_open_interface_heat {match}'):
        _attach(ops.Use('fem_open_interface_heat', **{**INTERFACE, **changes}))


def test_open_interface_rows_that_exchange_nothing_are_not_checked():
    # an unbound row of -1 takes no weights; an insulating pair (inf resistance) needs no capacity
    unbound = np.array([[0, 1, 2], [-1, -1, -1]], np.int32)
    weights = np.array([[.2, .3, .5], [np.nan, 7, 0]], np.float32)
    _attach(ops.Use('fem_open_interface_heat', **{**INTERFACE, 'nodes_a': unbound, 'weights_a': weights}))
    _attach(ops.Use('fem_open_interface_heat', **{**INTERFACE, 'resistance': np.float32(np.inf),
                                                   'capacity': np.float32(0)}))


def test_every_new_row_is_in_the_table():
    from neuron_sim.fem import solver

    assert {'fem_phase_enthalpy', 'fem_interface_tie', 'fem_open_interface_heat'} <= set(solver.CONSTANT_CHECKS)
