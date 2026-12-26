"""pbd_region_iterations as the advance of a compliant plan: each environment spends its scan budget."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from tests.pbd.core.test_pbd_step_state import MIXED, edges
from tests.pbd.wiring.test_pbd_axial_creep import NENV, rows
from tests.pbd.wiring.test_pbd_colored_step import advanced, check, start

COMPLIANT = ports.Plan(MIXED.node_id, MIXED.distance, mode='compliant', iterations=4)
INPUTS = dict(region_id=rows([0, 1], np.int64), region_weight=rows([1, 2]), min_rounds=rows([1, 0], np.int64),
              tolerance=1e-6)
CARRIED = dict(region_budget=np.array([3, 3]), region_schedule=rows([0, 0, 0, 0], np.int64),
               region_rounds=rows([0, 0], np.int64))


def compliant():
    inputs = edges(NENV)
    del inputs['timestep']
    return inputs


def test_region_iterations_is_the_compliant_advance():
    inputs = compliant()
    sim = advanced(COMPLIANT, inputs, 'pbd_region_iterations', INPUTS, carried=CARRIED)
    sim.step()
    ids, rest, soft, valid = inputs['families']['distance']
    result = ops.reference('pbd_region_iterations')(
        **start(inputs), rest_length=rest, compliance=soft, endpoints=COMPLIANT.endpoints('distance'),
        constraint_valid=valid, region_id=INPUTS['region_id'], region_weight=INPUTS['region_weight'],
        min_rounds=INPUTS['min_rounds'], budget=CARRIED['region_budget'], max_scans=4, tolerance=1e-6)
    check(sim, dict(position=result.position, velocity=result.velocity, distance_multiplier=result.multiplier,
                    region_schedule=result.schedule, region_rounds=result.rounds),
          dict(position=inputs['position'], velocity=inputs['velocity'], region_schedule=CARRIED['region_schedule'],
               region_rounds=CARRIED['region_rounds']))


def test_region_iterations_needs_one_substep_and_its_budget():
    plan = ports.Plan(MIXED.node_id, MIXED.distance, mode='compliant', iterations=4, substeps=2)
    with pytest.raises(ValueError, match='one substep'):
        advanced(plan, compliant(), 'pbd_region_iterations', INPUTS, carried=CARRIED)
    with pytest.raises(ValueError, match='region_budget'):
        advanced(COMPLIANT, compliant(), 'pbd_region_iterations', INPUTS)
