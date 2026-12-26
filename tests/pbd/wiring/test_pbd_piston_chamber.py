"""pbd_piston_chamber as a before term: two gas chambers sharing one piston load the next step.

Before each step the gas is settled from the carried positions and stroke to the current ones; the
pressure node force times the inverse mass, plus the carried base acceleration, is the acceleration
the step then uses. Expected: the operator on the same motion, and a scene without the term whose
acceleration input is that load.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, rows
from tests.pbd.wiring.test_pbd_chamber_valves import INV_MASS, LABELS, POSITION, TRIANGLES, shells

CONSTANTS = dict(triangles=TRIANGLES, face_chamber=LABELS, chamber_piston=np.array([0, 0]),
                 piston_area=rows([.1, .2]), external_pressure=rows([.5, .5]), chamber_valid=rows([True, True], bool))
CARRIED = dict(piston_position=POSITION, piston_stroke=rows([0]), piston_internal_energy=rows([2, 3]),
               piston_next_stroke=rows([.5]), piston_acceleration=np.zeros_like(POSITION))


def _settle(position, next_position, stroke, energy):
    return ops.reference('pbd_piston_chamber')(
        position=position, next_position=next_position, inv_mass=INV_MASS, valid=np.ones(INV_MASS.shape, bool),
        stroke=stroke, next_stroke=CARRIED['piston_next_stroke'], internal_energy=energy, **CONSTANTS)


def test_piston_chamber_loads_the_step():
    sim = shells(ops.Use('pbd_piston_chamber', **CONSTANTS), carried=CARRIED)
    first = _settle(POSITION, POSITION, CARRIED['piston_stroke'], CARRIED['piston_internal_energy'])
    assert np.all(first.valid)
    load = CARRIED['piston_acceleration'] + INV_MASS[..., None] * first.node_force
    plain = shells(acceleration=load)
    sim.step()
    plain.step()
    actual = sim.solver('pbd').read()
    expected = plain.solver('pbd').read('position', 'velocity')
    for name in ('position', 'velocity'):
        assert_allclose(actual[name][ENABLED], expected[name][ENABLED], rtol=1e-12, atol=1e-14)
        assert_array_equal(actual[name][~ENABLED], shells().solver('pbd').read(name)[name][~ENABLED])
    assert_allclose(actual['acceleration'][ENABLED], load[ENABLED], rtol=1e-12, atol=1e-14)
    assert_array_equal(actual['acceleration'][~ENABLED], 0)
    assert_allclose(actual['piston_internal_energy'][ENABLED], first.internal_energy[ENABLED], rtol=1e-12)
    assert_array_equal(actual['piston_internal_energy'][~ENABLED], CARRIED['piston_internal_energy'][~ENABLED])
    assert_array_equal(actual['piston_stroke'][ENABLED], CARRIED['piston_next_stroke'][ENABLED])
    assert_array_equal(actual['piston_stroke'][~ENABLED], CARRIED['piston_stroke'][~ENABLED])

    sim.step()
    second = _settle(POSITION, actual['position'], CARRIED['piston_next_stroke'], actual['piston_internal_energy'])
    after = sim.solver('pbd').read('piston_position', 'piston_internal_energy')
    assert_array_equal(after['piston_position'][ENABLED], actual['position'][ENABLED])
    assert_allclose(after['piston_internal_energy'][ENABLED], second.internal_energy[ENABLED], rtol=1e-12)


def test_piston_chamber_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        shells(ops.Use('pbd_piston_chamber', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        shells(ops.Use('pbd_piston_chamber'), carried=CARRIED)
