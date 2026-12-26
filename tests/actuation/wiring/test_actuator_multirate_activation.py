import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import actuation, ops
from tests.actuation.wiring.test_drive_lag import NENV, RANGES, TIMESTEP, case, entry, projected


def test_actuator_multirate_activation_samples_ctrl_across_steps():
    period, phase = np.array([1, 2, 3], np.int64), np.array([0, 1, 2], np.int64)
    gain, bias = np.array([4, 2, 3], np.float32), np.array([0, 0, .5], np.float32)
    response = dict(tau_rise=np.full(3, .05, np.float32), tau_release=np.full(3, .2, np.float32))
    before = entry()
    sim = case(actuation.Options(drive=ops.Use('actuator_multirate_activation', period=period, phase=phase,
                                               step_ticks=np.int64(2), gain=gain, bias=bias, **response)))
    step = ops.reference('actuator_multirate_activation')
    expected = None
    for _ in range(2):
        sim.step()
        expected = step(np.broadcast_to(before['ctrl'][:, None], (NENV, 8, 3)), period, phase, 2, TIMESTEP / 2,
                        RANGES, RANGES, gain, bias, **response,
                        state=None if expected is None else expected.state)
        state = sim.solver('actuation').read()
        assert_array_equal(sim.read('act')['act'], expected.state.act)
        assert_array_equal(sim.read('actuator_force')['actuator_force'], expected.actuator_force)
        # slide joints: the moment rows (the gears) are the same at every step
        assert_array_equal(sim.read('qfrc_actuator')['qfrc_actuator'], projected(before, expected.actuator_force))
        assert_array_equal(state['actuator_multirate_activation_time'][:, 0], expected.state.time)
        assert_array_equal(state['actuator_multirate_activation_next_sample'], expected.state.next_sample)
        assert_array_equal(state['actuator_multirate_activation_cursor'], expected.state.cursor)
        assert_array_equal(state['actuator_multirate_activation_held'], expected.state.held_ctrl)
        assert_array_equal(state['actuator_multirate_activation_samples'], expected.sample_count)


def test_actuator_multirate_activation_printed_example_attaches():
    """The call the catalogue prints (CONSTANTS, then EXAMPLE) is one that attaches and steps."""
    from neuron_sim.actuation.wiring import actuator_multirate_activation as glue

    values = dict(period=np.array([1, 2, 3], np.int64), phase=np.array([0, 1, 2], np.int64), step_ticks=np.int64(2),
                  gain=np.array([4, 2, 3], np.float32), bias=np.zeros(3, np.float32),
                  tau_rise=np.full(3, .05, np.float32), tau_release=np.full(3, .2, np.float32))
    sim = case(actuation.Options(drive=ops.Use('actuator_multirate_activation',
                                               **{name: values[name] for name in (*glue.CONSTANTS, *glue.EXAMPLE)})))
    sim.step()


def test_actuator_multirate_activation_clock_passes_the_int32_range():
    """The tick clock, next sample and sample count are uint64 state, so a clock past 2**31 ticks keeps
    stepping instead of wrapping negative."""
    name = 'actuator_multirate_activation'
    period, phase = np.array([1, 2, 3], np.int64), np.array([0, 1, 2], np.int64)
    start = 2**31 - 1
    initial = {f'{name}_time': np.full((NENV, 1), start, np.uint64),
               f'{name}_next_sample': np.full((NENV, 3), start, np.uint64),
               f'{name}_started': np.ones((NENV, 1), bool)}
    sim = case(actuation.Options(drive=ops.Use(name, period=period, phase=phase, step_ticks=np.int64(2),
                                               gain=np.array([4, 2, 3], np.float32), bias=np.zeros(3, np.float32),
                                               tau_rise=np.full(3, .05, np.float32),
                                               tau_release=np.full(3, .2, np.float32)),
                                 initial=initial))
    for step in (1, 2):
        sim.step()
        state = sim.solver('actuation').read()
        for field in ('time', 'next_sample', 'cursor'):
            assert state[f'{name}_{field}'].dtype == np.uint64, field
        assert_array_equal(state[f'{name}_time'][:, 0], np.full(NENV, start + 2 * step, np.uint64))
        assert np.all(state[f'{name}_next_sample'] >= np.uint64(start + 2 * step))
        assert np.all(state[f'{name}_cursor'] > 0)
    assert np.all(np.isfinite(sim.read('act')['act']))
