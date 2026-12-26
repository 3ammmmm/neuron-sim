"""pbd_compliance_switch as the advance of a frame plan over two steps.

The first step solves cold; before the second the soft link 0-1 changes material and keeps its force,
the rigid link 1-3 is solved cold again.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from tests.pbd.core.test_pbd_step_state import FRAME, edges
from tests.pbd.wiring.test_pbd_axial_creep import ENABLED, NENV, rows
from tests.pbd.wiring.test_pbd_colored_step import advanced, check, start

KEEP, RESET = 0, 1
CARRIED = dict(switch_compliance=rows([.25, 0]), switch_policy=rows([KEEP, RESET], np.int64))


def test_compliance_switch_is_the_frame_advance():
    inputs = edges(NENV)
    del inputs['timestep']
    sim = advanced(FRAME, inputs, 'pbd_compliance_switch', {}, carried=CARRIED)
    ids, rest, _, valid = inputs['families']['distance']
    operator = ops.reference('pbd_compliance_switch')
    nodes, history = start(inputs), None
    for material in (CARRIED['switch_compliance'], rows([.5, 0])):
        sim.solver('pbd').write(switch_compliance=material)
        sim.step()
        result = operator(**nodes, rest_length=rest, compliance=material, endpoints=FRAME.endpoints('distance'),
                          constraint_valid=valid, iterations=FRAME.iterations, constraint_id=ids,
                          policy=CARRIED['switch_policy'], history=history)
        solved = result.history.valid
        check(sim, dict(position=result.position, velocity=result.velocity, history_valid=solved,
                        history_multiplier=result.history.multiplier,
                        history_compliance=np.where(solved, material, 0), initial_multiplier=result.initial_multiplier),
              dict(position=inputs['position'], velocity=inputs['velocity']))
        nodes = dict(nodes, position=result.position, velocity=result.velocity)
        history = result.history
    assert result.initial_multiplier[0, 0] != 0
    assert_array_equal(sim.solver('pbd').read('history_valid')['history_valid'][~ENABLED], False)


def test_compliance_switch_needs_frame_mode_and_its_inputs():
    from tests.pbd.core.test_pbd_step_state import MIXED

    inputs = edges(NENV)
    del inputs['timestep']
    with pytest.raises(ValueError, match='carried fields missing'):
        advanced(FRAME, inputs, 'pbd_compliance_switch', {})
    with pytest.raises(ValueError, match='mode'):
        advanced(MIXED, inputs, 'pbd_compliance_switch', {}, carried=CARRIED)
