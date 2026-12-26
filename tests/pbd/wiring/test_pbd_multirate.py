"""pbd_multirate as the advance of a mixed plan: distance rows and a volume group on their own clocks.

Two steps, so the second starts from the group history the first carried.
"""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.pbd.core import pbd_step_state as ports
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.pbd.wiring.test_pbd_axial_creep import NENV, rows
from tests.pbd.wiring.test_pbd_colored_step import advanced, check, start

EDGES = ports.Plan(MIXED.node_id, MIXED.distance, schedule=((('distance',),),))
VOLUME = dict(volume_endpoints=np.array([[0, 1, 2, 3]]), volume_rest=rows([.25]), volume_compliance=rows([.5]),
              volume_id=rows([7], np.int64), volume_valid=rows([True], bool))
INPUTS = dict(VOLUME, iterations=2, period=(1, 2), phase=(0, 1))
CARRIED = dict(rate_tick=rows([0, 0], np.int64), rate_elapsed=rows([0, 0]), rate_id=rows([-1, -1, -1], np.int64),
               rate_rest=rows([0, 0, 0]), rate_scale=rows([0, 0, 0]), rate_multiplier=rows([0, 0, 0]))


def edges():
    inputs = scene(NENV)
    del inputs['timestep']
    inputs['families'] = {'distance': inputs['families']['distance']}
    return inputs


def test_multirate_is_the_mixed_advance_over_two_steps():
    inputs = edges()
    sim = advanced(EDGES, inputs, 'pbd_multirate', INPUTS, carried=CARRIED)
    group = ops.reference('pbd_multirate', 'RateGroup')
    ids, rest, soft, valid = inputs['families']['distance']
    groups = (group(EDGES.endpoints('distance'), rest, soft, np.broadcast_to(ids, valid.shape).copy(), valid, 1, 0),
              group(VOLUME['volume_endpoints'], VOLUME['volume_rest'], VOLUME['volume_compliance'],
                    VOLUME['volume_id'], VOLUME['volume_valid'], 2, 1))
    nodes, previous = start(inputs), None
    for _ in range(2):
        sim.step()
        result = ops.reference('pbd_multirate')(**nodes, groups=groups, iterations=2, previous=previous)
        expected = dict(position=result.position, velocity=result.velocity,
                        distance_multiplier=result.history[0].multiplier,
                        rate_tick=np.tile([record.tick for record in result.history], (NENV, 1)),
                        rate_elapsed=np.tile([record.elapsed for record in result.history], (NENV, 1)),
                        rate_multiplier=np.concatenate([record.multiplier for record in result.history], axis=1),
                        rate_scale=np.concatenate([record.scale for record in result.history], axis=1),
                        rate_id=np.concatenate([record.constraint_id for record in result.history], axis=1))
        check(sim, expected, dict(position=inputs['position'], velocity=inputs['velocity'], **CARRIED))
        nodes = dict(nodes, position=result.position, velocity=result.velocity)
        previous = result.history


def test_multirate_needs_its_history_and_a_whole_volume_group():
    with pytest.raises(ValueError, match='carried fields missing'):
        advanced(EDGES, edges(), 'pbd_multirate', INPUTS)
    with pytest.raises(ValueError, match='volume group'):
        advanced(EDGES, edges(), 'pbd_multirate', dict(iterations=2, period=(1, 2), phase=(0, 1),
                                                       volume_endpoints=VOLUME['volume_endpoints']),
                 carried=CARRIED)
