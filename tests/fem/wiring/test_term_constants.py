"""FEM term constants are checked when the topic is attached, naming the term and the constant.

The constants that size or seed term fields (``fem_chamber_heat``, ``fem_open_interface_heat``,
``fem_active_fiber``) are checked before the term fields are built: a non-finite seed would otherwise hold every
row of the term on every step, and a malformed table failed inside the sizing with a bare NumPy error. The common
terms (``fem_rayleigh_loss``, ``fem_heat_transfer``, ``fem_surface_load``) are checked by their operators' rules,
at attach and by ``Sim.configure``.
"""

import numpy as np
import pytest

from neuron_sim import fem, ops
from neuron_sim.errors import OptionsError
from neuron_sim.fem import solver
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_open_interface_heat import CONSTANTS as INTERFACE


def _chamber(mesh, **changes):
    faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
    constants = dict(faces=faces, cavity=np.zeros(len(faces), np.int32), capacity=np.float32(2),
                     gas_capacity=np.float32(10), gamma=np.float32(1.4), external_pressure=np.float32(1),
                     coefficient=np.float32(.5), insulated=False, active=True, internal_energy=np.float32(100),
                     previous_volume=np.float32(.3))
    return ops.Use('fem_chamber_heat', **{**constants, **changes})


def _attach(term):
    mesh, data = _case(2)
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(term(mesh) if callable(term) else term,)))
    return sim


@pytest.mark.parametrize('energy, match', [
    (np.float32(np.nan), r'internal_energy: expected finite values >= 0, got nan'),
    (np.float32(-1), r'internal_energy: expected finite values >= 0, got -1.0'),
    (np.array([[100], [np.inf]], np.float32), r'internal_energy: expected finite values >= 0; row 1 entry \(0,\) is '
                                              r'inf'),
    (np.ones(3, np.float32), r'internal_energy: expected a value broadcastable to \(2, 1\), got shape \(3,\)'),
])
def test_a_bad_chamber_energy_is_refused_at_attach(energy, match):
    with pytest.raises(OptionsError, match=rf'fem Options\.terms: fem_chamber_heat {match}'):
        _attach(lambda mesh: _chamber(mesh, internal_energy=energy))


@pytest.mark.parametrize('cavity, match', [
    (lambda n: np.full(n, np.nan), 'cavity: expected integers'),
    (lambda n: np.full(n, 2, np.int32), r'cavity: expected integer IDs 0..n-1 with none missing, got the IDs \[2\]'),
    (lambda n: np.zeros(n + 1, np.int32), 'cavity: expected one cavity ID per face'),
    (lambda n: np.zeros((n, 1), np.int32), 'cavity: expected integers with 1 axes'),
])
def test_a_bad_cavity_table_is_refused_at_attach(cavity, match):
    def term(mesh):
        faces = ops.reference('fem_boundary_mesh')(mesh.reference, mesh.tets, mesh.reference[None]).faces
        return _chamber(mesh, cavity=cavity(len(faces)))

    with pytest.raises(OptionsError, match=rf'fem Options\.terms: fem_chamber_heat {match}'):
        _attach(term)


def test_chamber_faces_must_name_mesh_nodes():
    with pytest.raises(OptionsError, match=r'fem_chamber_heat faces: expected node indices 0..5; entry'):
        _attach(lambda mesh: _chamber(mesh, faces=np.array([[0, 1, 6]]), cavity=np.zeros(1, np.int32)))


@pytest.mark.parametrize('changes, match', [
    (dict(opening=np.array([0, np.nan], np.float32)), r'opening: expected finite values; entry \(1,\) is nan'),
    (dict(damage=np.float32(1.5)), r'damage: expected values in \[0, 1\], got 1.5'),
    (dict(damage=np.array([[0, .5], [np.nan, 0]], np.float32)), r'damage: expected values in \[0, 1\]; row 1'),
    (dict(nodes_a=np.array([0, 1, 2], np.int32)), 'nodes_a: expected integers with 2 or 3 axes'),
    (dict(nodes_b=np.zeros((3, 3), np.int32)), r'nodes_b: expected the pair count of nodes_a \(2\), got 3'),
    (dict(nodes_a=np.zeros((2, 0), np.int32)), 'nodes_a: expected point bindings with a nonempty local axis'),
    (dict(nodes_b=np.array([[3, 4, 9], [5, 4, 3]], np.int32)), 'nodes_b: expected node indices 0..5'),
])
def test_bad_interface_constants_are_refused_at_attach(changes, match):
    with pytest.raises(OptionsError, match=rf'fem Options\.terms: fem_open_interface_heat {match}'):
        _attach(ops.Use('fem_open_interface_heat', **{**INTERFACE, **changes}))


def test_an_unbound_interface_row_is_taken():
    nodes = np.array([[0, 1, 2], [-1, -1, -1]], np.int32)
    _attach(ops.Use('fem_open_interface_heat', **{**INTERFACE, 'nodes_b': nodes}))


def test_rayleigh_coefficients_are_checked_on_valid_elements_only():
    mesh, data = _case(2)
    assert not data.valid[1, 0]
    alpha = np.array([[.1, .1], [np.nan, .1]], np.float32)
    sim = Sim(XML, data.nenv, 'reference')
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_rayleigh_loss', alpha=alpha, beta=np.float32(0)),)))
    with pytest.raises(OptionsError, match='fem Options.terms: fem_rayleigh_loss beta: expected finite values >= 0, '
                                           'got -1.0'):
        sim.configure('fem_rayleigh_loss', beta=np.float32(-1))
    with pytest.raises(OptionsError, match=r'fem_rayleigh_loss alpha: expected finite values >= 0; row 0 entry'):
        _attach(ops.Use('fem_rayleigh_loss', alpha=np.array([[.1, -1], [.1, .1]], np.float32), beta=np.float32(0)))


@pytest.mark.parametrize('name, value', [('conductivity', -1.0), ('heat_capacity', 0.0), ('convection', np.nan),
                                         ('heat_flux', np.inf)])
def test_heat_transfer_constants_are_checked(name, value):
    constants = dict(conductivity=np.float32(1), heat_capacity=np.float32(2), heat_flux=np.float32(0),
                     convection=np.float32(0), ambient=np.float32(0))
    constants[name] = np.float32(value)
    with pytest.raises(OptionsError, match=f'fem Options.terms: fem_heat_transfer {name}: expected finite values'):
        _attach(ops.Use('fem_heat_transfer', **constants))


def test_surface_load_faces_are_an_integer_table_of_mesh_nodes():
    with pytest.raises(OptionsError, match='fem_surface_load faces: expected integers with 2 axes and 3 entries'):
        _attach(ops.Use('fem_surface_load', faces=np.array([0, 1, 5]), pressure=np.float32(1),
                        traction=np.float32(0)))
    with pytest.raises(OptionsError, match='fem_surface_load faces: expected node indices 0..5'):
        _attach(ops.Use('fem_surface_load', faces=[[0, 1, 7]], pressure=np.float32(1), traction=np.float32(0)))


def test_configure_names_a_malformed_size_table():
    current = dict(cavity=np.array([0, 0, 1]))
    with pytest.raises(OptionsError, match='fem Options.terms: fem_chamber_heat cavity: expected integers'):
        solver.Solver.check_configure(None, 'fem_chamber_heat', current, dict(cavity=np.array([0., np.nan, 1.])))
    with pytest.raises(OptionsError, match='fem Options.terms: fem_open_interface_heat nodes_a: expected integers '
                                           'with 2 or 3 axes'):
        solver.Solver.check_configure(None, 'fem_open_interface_heat', dict(nodes_a=np.zeros((2, 3), np.int32)),
                                      dict(nodes_a=np.zeros(3, np.int32)))


def test_every_checked_term_is_a_term():
    assert solver.Solver.CONSTANT_CHECKS is solver.CONSTANT_CHECKS
    for term in solver.CONSTANT_CHECKS:
        assert solver.OPERATORS[term].mode in ('before', 'after'), term
