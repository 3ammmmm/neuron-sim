import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.errors import OptionsError
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_implicit_pd_energy_budget import (held_load, replaced, transmission_inputs,
                                                                     transmission_start)


def test_implicit_pd_transfer_switches_drives_bumplessly_in_step():
    name = 'implicit_pd_transfer'
    inputs = transmission_inputs(name, enabled=[True, True, False])
    available = np.array([[[True, True], [False, True], [True, False]],
                          [[False, False], [True, True], [False, True]],
                          [[True, True], [True, False], [False, False]]])[:NENV]
    active = np.array([[[False, True], [False, False], [True, False]],
                       [[True, False], [False, True], [False, False]],
                       [[False, False], [True, False], [False, False]]])[:NENV]
    act = np.random.default_rng(3).uniform(-.5, .5, (NENV, 3, 2)).astype(np.float32)
    force = np.random.default_rng(4).uniform(-1, 1, (NENV, 3)).astype(np.float32)
    inputs.update({f'{name}_available': available, f'{name}_derating': np.full((NENV, 3, 2), .8, np.float32),
                   f'{name}_active': active, f'{name}_act': act, f'{name}_force': force})
    constants = dict(gain=np.array([2, 1.5], np.float32), tau=np.float32(.02), act_min=np.float32(-1),
                     act_max=np.float32(1), rate_down=np.float32(50), rate_up=np.float32(50))
    before = transmission_start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    enabled = inputs[f'{name}_enabled']
    result = ops.reference(name)(
        before['M'], before['moment'], before['length'], before['velocity'], inputs[f'{name}_target_length'],
        inputs[f'{name}_target_velocity'], inputs[f'{name}_kp'], inputs[f'{name}_kd'], TIMESTEP,
        available=available & enabled[..., None], derating=inputs[f'{name}_derating'], gain=constants['gain'],
        act=act, active=active, previous_force=force, tau=constants['tau'], act_min=constants['act_min'],
        act_max=constants['act_max'], rate_down=constants['rate_down'], rate_up=constants['rate_up'],
        qfrc_applied=held_load(before, enabled))
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_act'], result.act)
    assert_array_equal(state[f'{name}_active'], result.active)
    assert_array_equal(state[f'{name}_initial_act'], result.initial_act)
    assert_array_equal(state[f'{name}_force'], result.actuator_force)
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    expected = replaced(before, before['slots'], enabled, result.actuator_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], expected['qfrc_actuator'])


@pytest.mark.parametrize('constants, message', [
    (dict(gain=-1.), 'implicit_pd_transfer constant gain must be finite and nonnegative'),
    (dict(tau=np.nan), 'implicit_pd_transfer constant tau must be finite and nonnegative'),
    (dict(act_min=.5), 'implicit_pd_transfer constant act_min must be at most zero'),
    (dict(act_max=-.5), 'implicit_pd_transfer constant act_max must be at least zero'),
    (dict(rate_up=-1.), 'implicit_pd_transfer constant rate_up must be finite and nonnegative'),
    (dict(gain=np.ones((3, 3))), r'implicit_pd_transfer constant gain must be a scalar or broadcast to \(3, 2\)'),
])
def test_implicit_pd_transfer_constants_are_checked_at_attach(constants, message):
    """Negative gains or tau, or an activation range without zero, are refused when attached."""
    name = 'implicit_pd_transfer'
    inputs = transmission_inputs(name, enabled=[True, True, False])
    inputs.update({f'{name}_available': np.ones((NENV, 3, 2), bool),
                   f'{name}_derating': np.full((NENV, 3, 2), .8, np.float32)})
    with pytest.raises(OptionsError, match=message):
        case(law(name, inputs, **dict(dict(gain=2., tau=.02), **constants)))
