"""The constants that seed and size the link state of the joined-link terms are checked when the link is attached.

A non-finite seed would hold every row of the term on every step (only the term writes those fields), a scalar or
malformed table failed inside ``len`` with a bare TypeError, and ``Sim.configure`` accepted a new seed it then
ignored. The seeds are now in ``Solver.TERM_SEEDS`` (refused by ``Sim.configure``) and a new sizing table of
another length is refused by ``Solver.check_configure``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling import solver
from neuron_sim.coupling.wiring import pbd_fem_interface, rigid_cloth_cable_heat, sph_fem_permeation
from neuron_sim.errors import OptionsError

SIM = SimpleNamespace(_data=SimpleNamespace(nenv=2, dtype=np.float32), _model=SimpleNamespace(nbody=3))
FACES = np.array([[0, 1, 2], [1, 2, 3]], np.int32)
BINDINGS = np.array([[1, 0, 1, 2, 0, 1]], np.int32)


def test_permeation_inventory_must_be_finite_and_nonnegative():
    specs, initial = sph_fem_permeation.state(SIM, dict(faces=FACES, inventory=np.float32(0)))
    assert initial[sph_fem_permeation.FIELD].shape == (2, 2)
    with pytest.raises(OptionsError, match=r'coupling Options\.terms: sph_fem_permeation inventory: expected finite '
                                           r'values >= 0; row 1 entry \(0,\) is nan'):
        sph_fem_permeation.state(SIM, dict(faces=FACES, inventory=np.array([[0, 0], [np.nan, 0]])))
    # a face that face_valid leaves out is not checked, as the operator does not use it
    sph_fem_permeation.state(SIM, dict(faces=FACES, inventory=np.array([0, -1.0]),
                                       face_valid=np.array([True, False])))


@pytest.mark.parametrize('faces, match', [(np.int32(3), 'with 2 axes'), (np.zeros((2, 3)), 'expected integers'),
                                          (np.zeros((2, 4), np.int32), 'and 3 entries on the last axis')])
def test_permeation_faces_are_an_integer_face_table(faces, match):
    with pytest.raises(OptionsError, match=f'sph_fem_permeation faces: .*{match}'):
        sph_fem_permeation.state(SIM, dict(faces=faces, inventory=0))


def test_junction_temperatures_must_be_finite():
    constants = dict(bindings=BINDINGS, body_temperature=np.float32(300), junction_temperature=np.float32(300))
    _, initial = rigid_cloth_cable_heat.state(SIM, constants)
    assert initial['junction_body_temperature'].shape == (2, 3)
    body = np.full((2, 3), 300, np.float32)
    body[1, 2] = np.nan                        # a body no junction is bound to
    with pytest.raises(OptionsError, match=r'rigid_cloth_cable_heat body_temperature: expected finite values; '
                                           r'row 1 entry \(2,\) is nan'):
        rigid_cloth_cable_heat.state(SIM, {**constants, 'body_temperature': body})
    with pytest.raises(OptionsError, match='rigid_cloth_cable_heat junction_temperature: expected finite values, '
                                           'got inf'):
        rigid_cloth_cable_heat.state(SIM, {**constants, 'junction_temperature': np.inf})
    with pytest.raises(OptionsError, match='rigid_cloth_cable_heat bindings: expected integers with 2 axes and 6'):
        rigid_cloth_cable_heat.state(SIM, {**constants, 'bindings': np.int32(1)})


def test_interface_fem_nodes_are_an_integer_face_table():
    specs, initial = pbd_fem_interface.history(SIM, dict(fem_nodes=FACES))
    assert initial['interface_multiplier'].shape == (2, 2, 3)
    with pytest.raises(OptionsError, match='pbd_fem_interface fem_nodes: expected integers with 2 axes'):
        pbd_fem_interface.history(SIM, dict(fem_nodes=np.int64(4)))


def test_eyelet_coordinates_are_on_the_cable_in_threading_order():
    specs, initial = solver._eyelet(SIM, dict(faces=FACES, coordinate=np.array([.1, .2], np.float32)))
    assert initial['eyelet_coordinate'].dtype == np.float32
    with pytest.raises(OptionsError, match='cloth_cable_eyelet coordinate: expected finite values >= 0'):
        solver._eyelet(SIM, dict(faces=FACES, coordinate=np.array([-.1, .2])))
    with pytest.raises(OptionsError, match='cloth_cable_eyelet coordinate: expected coordinates that do not decrease '
                                           'along the ring; row 0'):
        solver._eyelet(SIM, dict(faces=FACES, coordinate=np.array([.3, .2])))
    with pytest.raises(OptionsError, match='cloth_cable_eyelet faces: expected integers with 2 axes'):
        solver._eyelet(SIM, dict(faces=np.int32(0), coordinate=0))


def test_seeds_are_declared_and_name_link_fields():
    assert solver.Solver.TERM_SEEDS is solver.TERM_SEEDS
    assert solver.TERM_SEEDS['sph_fem_permeation'] == {'inventory': 'permeation_inventory'}
    assert solver.TERM_SEEDS['cloth_cable_eyelet'] == {'coordinate': 'eyelet_coordinate'}
    assert set(solver.TERM_SEEDS['rigid_cloth_cable_heat']) == {'body_temperature', 'junction_temperature'}
    for term, seeds in solver.TERM_SEEDS.items():
        assert set(seeds) <= set(solver.OPERATORS[term].constants), term


@pytest.mark.parametrize('term, constant, unit', [('cloth_cable_eyelet', 'faces', 'eyelets'),
                                                  ('sph_fem_permeation', 'faces', 'faces'),
                                                  ('pbd_fem_interface', 'fem_nodes', 'ties')])
def test_configure_refuses_a_table_of_another_length(term, constant, unit):
    current = {constant: FACES}
    solver.Solver.check_configure(None, term, current, {constant: FACES[::-1]})
    with pytest.raises(OptionsError, match=f'{term}: {constant} gives 3 {unit}, attached with 2'):
        solver.Solver.check_configure(None, term, current, {constant: np.zeros((3, 3), np.int32)})
    with pytest.raises(OptionsError, match=f'coupling Options.terms: {term} {constant}: expected integers'):
        solver.Solver.check_configure(None, term, current, {constant: np.zeros((2, 3))})


def test_configure_refuses_new_bindings_of_another_length():
    with pytest.raises(OptionsError, match='rigid_cloth_cable_heat: bindings gives 2 junctions, attached with 1'):
        solver.Solver.check_configure(None, 'rigid_cloth_cable_heat', dict(bindings=BINDINGS),
                                      dict(bindings=np.repeat(BINDINGS, 2, axis=0)))
    solver.Solver.check_configure(None, 'fem_rigid_heat', {}, dict(weights=np.ones((1, 3))))


def test_fem_rigid_heat_weights_are_barycentric():
    check = solver.CONSTANT_CHECKS['fem_rigid_heat']
    good = dict(face_id=np.array([0, 1]), body_id=np.array([1, 1]),
                weights=np.array([[.2, .3, .5], [1, 0, 0]], np.float32))
    check(SIM, None, good)
    with pytest.raises(OptionsError, match='fem_rigid_heat weights: expected face weights summing to one per '
                                           'contact; contact 1'):
        check(SIM, None, {**good, 'weights': np.array([[.2, .3, .5], [.5, 0, 0]])})
    with pytest.raises(OptionsError, match=r'fem_rigid_heat weights: expected finite values >= 0; entry \(0, 0\)'):
        check(SIM, None, {**good, 'weights': np.array([[-.2, .7, .5], [1, 0, 0]])})
    with pytest.raises(OptionsError, match='fem_rigid_heat body_id: expected one body per contact'):
        check(SIM, None, {**good, 'body_id': np.array([1])})
    with pytest.raises(OptionsError, match='fem_rigid_heat face_id: expected integers'):
        check(SIM, None, {**good, 'face_id': np.array([0., 1.])})
