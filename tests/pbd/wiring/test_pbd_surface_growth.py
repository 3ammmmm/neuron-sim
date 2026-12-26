"""pbd_surface_growth as a term of the PBD step: triangle 0-1-2 growing along its first UV axis."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import advanced, attached, compare, rows, start

CONSTANTS = dict(direction=rows([[1, 0]]), region=np.array([0]), growth_rate=rows([[[.25, 0]]]), lower=rows([.5]),
                 upper=rows([2]), triangles=np.array([[0, 1, 2]]), constraint_valid=rows([True], bool),
                 iterations=2)
CARRIED = dict(growth_material=rows([[[0, 0], [2, 0], [0, 1]]]), growth_effective_time=rows([.5]))


def test_surface_growth_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_surface_growth', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_surface_growth')(**start(state), **CONSTANTS, material=CARRIED['growth_material'],
                                                 effective_time=CARRIED['growth_effective_time'])
    compare(sim, {'position': result.position, 'velocity': result.velocity, 'growth_material': result.material},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_surface_growth_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_surface_growth', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_surface_growth'), carried=CARRIED)
