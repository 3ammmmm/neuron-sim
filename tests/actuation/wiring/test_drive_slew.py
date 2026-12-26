import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case, entry


def test_drive_slew_conditions_ctrl_in_step():
    constants = dict(rise=np.float32(2), fall=np.float32(5), lower=np.float32(-1), upper=np.float32(1))
    before = entry()
    sim = case(actuation.Options(inserts=(ops.Use('drive_slew', **constants),)))
    sim.step()
    expected = ops.reference('drive_slew')(np.zeros((NENV, 3), np.float32), before['ctrl'], TIMESTEP, **constants)
    state = sim.solver('actuation').read()
    assert_array_equal(state['drive_slew_applied'], expected.history)
    assert_array_equal(state['drive_slew_direction'], expected.direction.astype(np.int32))
    assert_array_equal(sim.read('ctrl')['ctrl'], before['ctrl'])
    plain = case()
    plain.write(ctrl=expected.ctrl)
    plain.forward()
    assert_array_equal(sim.read('actuator_force')['actuator_force'], plain.read('actuator_force')['actuator_force'])


@pytest.mark.parametrize('constants, message', [
    (dict(rise=-1.), 'drive_slew constant rise must be finite and nonnegative'),
    (dict(fall=np.nan), 'drive_slew constant fall must be finite and nonnegative'),
    (dict(lower=1e39), 'drive_slew constant lower must be finite'),
    (dict(lower=2., upper=1.), 'lower must not exceed upper'),
    (dict(rise=np.ones(5)), r'drive_slew constant rise must be a scalar or broadcast to \(3,\)'),
])
def test_drive_slew_constants_are_checked_at_attach(constants, message):
    """Bad rates or bounds are refused when the chain is attached, naming the constant, not at the first step."""
    base = dict(rise=2., fall=5., lower=-1., upper=1.)
    with pytest.raises(OptionsError, match=message):
        case(actuation.Options(inserts=(ops.Use('drive_slew', **dict(base, **constants)),)))
