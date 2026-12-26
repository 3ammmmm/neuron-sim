import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.implicit_pd_sample_hold.reference import Samples
from tests.actuation.wiring.test_drive_lag import NENV, TIMESTEP, case
from tests.actuation.wiring.test_implicit_pd import law
from tests.actuation.wiring.test_implicit_pd_energy_budget import (held_load, replaced, transmission_inputs,
                                                                     transmission_start)


def test_implicit_pd_sample_hold_drives_from_held_samples_in_step():
    name = 'implicit_pd_sample_hold'
    rng = np.random.default_rng(23)
    inputs = transmission_inputs(name, enabled=[True, True, False])
    del inputs[f'{name}_target_length'], inputs[f'{name}_target_velocity']
    records = {}
    for stream, times in (('target', [0, 1, 5]), ('measured', [0, 1, 2])):
        records[f'{name}_{stream}_time'] = np.broadcast_to(np.array(times, np.int32), (NENV, 3)).copy()
        records[f'{name}_{stream}_length'] = rng.uniform(-.3, .3, (NENV, 3, 3)).astype(np.float32)
        records[f'{name}_{stream}_velocity'] = rng.uniform(-.5, .5, (NENV, 3, 3)).astype(np.float32)
    inputs.update(records)
    constants = dict(capacity=3, period=2, phase=0, delay=np.array([0, 1, 0]), substep_ticks=2,
                     force_min=np.float32(-3), force_max=np.float32(3))
    before = transmission_start()
    sim = case(law(name, inputs, **constants))
    sim.step()
    enabled = inputs[f'{name}_enabled']
    result = ops.reference(name)(
        before['M'], before['moment'], before['qvel'],
        Samples(*(records[f'{name}_target_{field}'] for field in ('time', 'length', 'velocity'))),
        Samples(*(records[f'{name}_measured_{field}'] for field in ('time', 'length', 'velocity'))),
        inputs[f'{name}_kp'], inputs[f'{name}_kd'], constants['period'], constants['phase'], constants['delay'],
        constants['substep_ticks'], TIMESTEP / constants['substep_ticks'], enabled=enabled,
        force_min=constants['force_min'], force_max=constants['force_max'], qfrc_applied=held_load(before, enabled))
    state = sim.solver('actuation').read()
    assert_array_equal(state[f'{name}_clock'][:, 0], result.state.time)
    assert_array_equal(state[f'{name}_next_sample'], result.state.next_sample)
    for stream, held in (('target', result.state.target), ('measured', result.state.feedback)):
        for field in ('time', 'length', 'velocity'):
            assert_array_equal(state[f'{name}_held_{stream}_{field}'], getattr(held, field))
    assert_array_equal(state[f'{name}_sample_count'], result.sample_count)
    assert_array_equal(state[f'{name}_unlimited_force'], result.unlimited_force)
    assert state[f'{name}_started'].all()
    expected = replaced(before, before['slots'], enabled, result.actuator_force)
    after = sim.read('actuator_force', 'qfrc_actuator')
    assert_array_equal(after['actuator_force'], expected['actuator_force'])
    assert_array_equal(after['qfrc_actuator'], expected['qfrc_actuator'])


def test_implicit_pd_sample_hold_refuses_a_clock_past_the_int32_range():
    """Tick times are int32 state, the type of the records; a clock that would pass 2**31 - 1 ticks is
    refused with a ValueError naming the field instead of wrapping negative."""
    name = 'implicit_pd_sample_hold'
    inputs = transmission_inputs(name)
    del inputs[f'{name}_target_length'], inputs[f'{name}_target_velocity']
    for stream in ('target', 'measured'):
        inputs[f'{name}_{stream}_time'] = np.broadcast_to(np.array([0, 1, 2], np.int32), (NENV, 3)).copy()
        inputs[f'{name}_{stream}_length'] = np.zeros((NENV, 3, 3), np.float32)
        inputs[f'{name}_{stream}_velocity'] = np.zeros((NENV, 3, 3), np.float32)
    inputs[f'{name}_clock'] = np.full((NENV, 1), 2**31 - 2, np.int32)
    inputs[f'{name}_next_sample'] = np.full((NENV, 3), 2**31 - 2, np.int32)
    inputs[f'{name}_started'] = np.ones((NENV, 1), bool)
    sim = case(law(name, inputs, capacity=3, period=2, phase=0, delay=0, substep_ticks=2))
    with pytest.raises(ValueError, match=f'{name}_(clock|next_sample) reaches 2147483648'):
        sim.step()
