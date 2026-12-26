"""pbd_color_balance as the advance of a mixed plan, against the operator on the start state."""

import numpy as np
import pytest

from tests.pbd.wiring.test_pbd_axial_creep import rows
from tests.pbd.wiring.test_pbd_colored_step import INPUTS, RIGID, advanced, check, colored, rigid

BALANCE = dict(INPUTS, workload=np.array([3, 1, 2]), batch_count=2)


def test_color_balance_is_the_mixed_advance():
    inputs = rigid()
    carried = dict(color_solved=rows([0, 0, 0], bool), color_executions=rows([0, 0, 0], np.int64))
    sim = advanced(RIGID, inputs, 'pbd_color_balance', BALANCE, carried=carried)
    sim.step()
    result = colored(inputs, 'pbd_color_balance', workload=BALANCE['workload'], batch_count=2)
    check(sim, dict(position=result.position, velocity=result.velocity,
                    distance_multiplier=result.multiplier[:, :2], area_multiplier=result.multiplier[:, 2:],
                    color_solved=result.solved, color_executions=result.executions),
          dict(position=inputs['position'], velocity=inputs['velocity'], color_executions=rows([0, 0, 0], np.int64)))


def test_color_balance_needs_its_inputs():
    with pytest.raises(ValueError, match='batch_count'):
        advanced(RIGID, rigid(), 'pbd_color_balance', INPUTS)
