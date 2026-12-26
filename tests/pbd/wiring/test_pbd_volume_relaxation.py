"""pbd_volume_relaxation as a term of the PBD step: two tetrahedra whose material volumes relax."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.pbd.wiring.test_pbd_axial_creep import NENV, compare, rows, start
from tests.pbd.wiring.test_pbd_chamber_valves import CELLS, shells, shells_advanced

CONSTANTS = dict(endpoints=CELLS, rest_volume=rows([1.2, 1.8]), relaxation_time=rows([2, 2]),
                 recovery_time=rows([4, 4]), min_ratio=rows([.5, .5]), max_ratio=rows([1.5, 1.5]),
                 compliance=rows([1e-3, 1e-3]), constraint_valid=rows([True, True], bool), iterations=2, substeps=1)
CARRIED = dict(relaxation_material_volume=rows([1.2, 1.8]))


def test_volume_relaxation_continues_the_step():
    state = shells_advanced()
    sim = shells(ops.Use('pbd_volume_relaxation', **CONSTANTS), carried=CARRIED)
    sim.step()
    result = ops.reference('pbd_volume_relaxation')(**start(state), **CONSTANTS,
                                                    material_volume=CARRIED['relaxation_material_volume'],
                                                    reset=np.zeros((NENV, len(CELLS)), bool))
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'relaxation_material_volume': result.material_volume},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_volume_relaxation_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        shells(ops.Use('pbd_volume_relaxation', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        shells(ops.Use('pbd_volume_relaxation'), carried=CARRIED)
