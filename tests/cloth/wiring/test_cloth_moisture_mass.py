"""cloth_moisture_mass as a term: water moves between faces, and the wet mass and its weight enter the step."""

import numpy as np

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(adjacency=np.array([[0, 1]]), reference_area=np.array([.5, .5], np.float32),
                 dry_mass=np.array([.1, .2], np.float32), capacity=.5, flux=.01, conductance=.3,
                 gravity=(0., 0., -9.81))
USE = ops.Use('cloth_moisture_mass', **CONSTANTS)
FIELDS = {'cloth_face_water': np.array([.2, 0.], np.float32)}


def expected(state):
    water, mass = state['cloth_face_water'].copy(), state['mass'].copy()
    force = np.zeros_like(state['position'])
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        order = state['face_id'][row]
        result = ops.reference('cloth_moisture_mass')(
            state['faces'][row], np.argsort(order)[CONSTANTS['adjacency']], CONSTANTS['reference_area'][order],
            CONSTANTS['dry_mass'][order], state['cloth_face_water'][row:row + 1], CONSTANTS['capacity'],
            CONSTANTS['flux'], CONSTANTS['conductance'], case.DT, state['fixed'][live], CONSTANTS['gravity'])
        water[row], mass[row, :count], force[live] = result.water[0], result.mass[0], result.body_force
    return {'cloth_face_water': water, 'mass': mass, 'cloth_applied_force': force}


def test_cloth_moisture_mass_term():
    model, snapshot = case.panel()
    before, called, _ = case.check_before_term(model, snapshot, USE, expected, fields=FIELDS)
    assert not np.array_equal(called['cloth_face_water'], before['cloth_face_water'])
    assert not np.array_equal(called['mass'], before['mass'])


def test_cloth_moisture_mass_refuses_face_ids_out_of_range():
    """adjacency is checked in material face ids before it is mapped to slots: -1 would pair with the last slot."""
    import pytest

    model, snapshot = case.panel()
    for adjacency in (np.array([[0, -1]]), np.array([[0, 2]]), np.array([[0., 1.]])):
        sim = case.attached(model, snapshot, terms=(ops.Use('cloth_moisture_mass', **dict(
            CONSTANTS, adjacency=adjacency)),), fields=FIELDS)
        with pytest.raises(ValueError, match=r'cloth Options\.terms: adjacency: material face ids must be integers in '
                                             r'\[0, 2\)'):
            sim.step(1)


def test_cloth_moisture_mass_refuses_a_massless_free_node():
    """A face with no area carries no mass; node 3 lies only on such a face, so the term names itself and the
    environment instead of the cloth step refusing the batch."""
    import pytest

    model, snapshot = case.panel()
    use = ops.Use('cloth_moisture_mass', **dict(CONSTANTS, reference_area=np.array([.5, 0.], np.float32)))
    sim = case.attached(model, snapshot, terms=(use,), fields=FIELDS)
    with pytest.raises(ValueError, match='cloth_moisture_mass: environment 0: free nodes would get a zero or '
                                         'non-finite mass'):
        sim.step(1)
