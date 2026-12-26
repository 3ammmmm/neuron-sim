"""pbd_gas_cavity as a term of the PBD step: adiabatic gas in two tetrahedral cavities sharing a wall."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import compare, rows, start
from tests.pbd.wiring.test_pbd_chamber_valves import LABELS, SHELLS, TRIANGLES, shells, shells_advanced

CONSTANTS = dict(triangles=TRIANGLES, face_cavity=LABELS, gas_mass=rows([1, 1]), specific_heat=rows([1, 1]),
                 gamma=rows([1.4, 1.4]), external_pressure=rows([.5, .5]), cavity_valid=rows([True, True], bool),
                 rest_length=rows([2]), compliance=rows([0]), endpoints=SHELLS.endpoints('distance'),
                 constraint_valid=rows([True], bool), iterations=2)
CARRIED = dict(gas_internal_energy=rows([2, 3]))


def test_gas_cavity_continues_the_step():
    state = shells_advanced()
    sim = shells(ops.Use('pbd_gas_cavity', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_gas_cavity')(**start(state), **CONSTANTS,
                                             internal_energy=CARRIED['gas_internal_energy'])
    assert np.all(result.cavity_valid)
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'gas_internal_energy': result.next_internal_energy},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_gas_cavity_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        shells(ops.Use('pbd_gas_cavity', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        shells(ops.Use('pbd_gas_cavity'), carried=CARRIED)
