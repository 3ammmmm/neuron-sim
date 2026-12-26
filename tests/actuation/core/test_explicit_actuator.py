"""Explicit scalar drives: the reference against scalar formulas, then the kernel in the NKI simulator.
"""

import numpy as np
import pytest

from neuron_sim.actuation.core import step_explicit_actuator as api
from neuron_sim.sim import Sim
from neuron_sim.actuation.core.explicit_actuator.static import MLP, Channel, Motor
from neuron_sim.actuation.core.explicit_actuator import reference as numpy_ref

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody><body>
<joint type="slide" name="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body></worldbody>
<actuator><general joint="slide" gear="2" gainprm="7" ctrlrange="-1 1"/>
<motor joint="slide" gear="-1"/><general joint="slide" gainprm="3"/>
<motor joint="slide"/></actuator></mujoco>'''


def channels(variant):
    network = MLP([[1.2, -.4, .7], [-.6, .9, -.2]], [.15, -.25],
                  [-.3, 1.1] if variant else [.8, -.5], .1)
    return Channel(0, Motor(4, 8, 3, .25)), Channel(1, network, 1), Channel(2, delay=2)


def batch(count, variant, dtype=np.float32):
    sim = Sim(XML, count, dtype=dtype)
    api.enable(sim, *channels(variant))
    data = sim._data
    rng = np.random.default_rng(170 + count)
    for field in (data.ctrl, data.actuator_length, data.actuator_velocity, data.explicit_history):
        field[:] = rng.uniform(-2, 2, field.shape)
    return sim._model, data


def scalar(command, length, speed, history, variant):
    motor = 4 * (min(1., max(-1., command[0])) - speed[0] / 8) - .25
    first = max(0., 1.2 * history[0] - .4 * length[1] + .7 * speed[1] + .15)
    second = max(0., -.6 * history[0] + .9 * length[1] - .2 * speed[1] - .25)
    network = (-.3 * first + 1.1 * second if variant else .8 * first - .5 * second) + .1
    return [min(3., max(-3., motor)), network, history[1], command[3]], [command[1], history[2], command[2]]


def reference(data, variant):
    values = (array.astype(np.float64) for array in (data.ctrl, data.actuator_length, data.actuator_velocity,
                                                    data.explicit_history))
    rows = [scalar(*row, variant) for row in zip(*values, strict=True)]
    return tuple(np.array(field) for field in zip(*rows, strict=True))


def check(actual, expected):
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(np.float32).eps * (np.abs(expected) + 1))
    assert ratio.max() <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('variant', [False, True])
def test_reversals(dtype, variant):
    model, data = batch(129, variant, dtype)
    data.explicit_history.fill(0)
    for frame in range(7):
        data.ctrl[:] = -data.ctrl + .03125 * frame
        expected, history = reference(data, variant)
        result = numpy_ref.run(model, data)
        assert result.explicit_ctrl.dtype == dtype
        if dtype == np.float64:
            np.testing.assert_array_equal(result.explicit_ctrl, expected)
        else:
            check(result.explicit_ctrl, expected)
        np.testing.assert_array_equal(result.explicit_next, history)
        data = data.replace(explicit_history=result.explicit_next, actuator_velocity=-data.actuator_velocity)


def test_signed_speed_and_saturation():
    model, data = batch(5, False)
    data.ctrl[:, 0] = [.25, .25, .25, 2, -2]
    data.actuator_velocity[:, 0] = [0, 2, -2, 1, -1]
    np.testing.assert_array_equal(numpy_ref.run(model, data).explicit_ctrl[:, 0], [.75, -.25, 1.75, 3, -3])


def test_different_weights():
    outputs = [numpy_ref.run(*batch(7, variant)).explicit_ctrl[:, 1] for variant in (False, True)]
    assert np.any(outputs[0] != outputs[1])


@pytest.mark.parametrize('factory', [lambda: Motor(1, 0, 3), lambda: Motor(1, 2, np.inf),
                                     lambda: Motor(10**500, 2, 3), lambda: Motor(1, 2, 3, np.nan),
                                     lambda: MLP([[1, 2, 3]], [0], [], 0),
                                     lambda: MLP([[1, np.nan, 3]], [0], [1], 0),
                                     lambda: MLP([[1, 2]], [1], [1], 0), lambda: MLP([[1, 2, 3]], [], [1], 0),
                                     lambda: Channel(0, delay=-1), lambda: Channel(0, delay=65),
                                     lambda: Channel(0, delay=.5)])
def test_reject_parameters(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize('bindings', [(Channel(0), Channel(0)), (Channel(4),)])
def test_reject_bindings(bindings):
    sim = Sim(XML)
    with pytest.raises(ValueError):
        api.enable(sim, *bindings)


def test_activation_conflict_is_atomic():
    sim = Sim(XML.replace('gainprm="3"', 'gainprm="3" dyntype="filter"'))
    original = sim._model
    with pytest.raises(ValueError, match='activation dynamics'):
        api.enable(sim, Channel(0, Motor(1, 2, 3)), Channel(2, Motor(1, 2, 3)))
    assert sim._model is original
    api.enable(sim, Channel(2, delay=1))


def exercise(count, variant, launch, frames, group=1):
    from neuron_sim.actuation.core.explicit_actuator.kernel import build

    model, data = batch(count, variant)
    kernel = build(model, group)
    for frame in range(frames):
        data = data.replace(ctrl=-data.ctrl + .03125 * frame, actuator_velocity=-data.actuator_velocity)
        replay = numpy_ref.run(model, data)
        expected, history = reference(data, variant)
        actual, pending = launch(kernel, data)
        check(actual, replay.explicit_ctrl)
        check(actual, expected)
        np.testing.assert_array_equal(pending, replay.explicit_next)
        np.testing.assert_array_equal(pending, history)
        data = data.replace(explicit_history=pending)


@pytest.mark.simulator
@pytest.mark.parametrize('count, group', [(1, 1), (7, 2), (129, 1), (2049, 4)])
@pytest.mark.parametrize('variant', [False, True])
def test_nki(count, group, variant):
    from tests.support import kernel_contract_checks as _testing

    def launch(kernel, data):
        with _testing.simulator_only():
            result = kernel.simulate(data)
        return result.explicit_ctrl, result.explicit_next

    exercise(count, variant, launch, 5, group)


@pytest.mark.simulator
def test_full_fifo_and_current_feedback():
    from neuron_sim.actuation.core.explicit_actuator.kernel import build
    from tests.support import kernel_contract_checks as _testing

    sim = Sim(XML, 129)
    api.enable(sim, Channel(3, delay=64), Channel(0, Motor(2, 4, 5), 3))
    kernel = build(sim._model)
    data = sim._data
    commands = np.random.default_rng(64).uniform(-2, 2, (68, 129, 4)).astype('f')
    with _testing.simulator_only():
        for frame, command in enumerate(commands):
            speed = command[:, ::-1].copy()
            data = data.replace(ctrl=command, actuator_velocity=speed)
            result = kernel.simulate(data)
            expected = command.copy()
            expected[:, 3] = commands[frame - 64, :, 3] if frame >= 64 else 0
            delayed = commands[frame - 3, :, 0] if frame >= 3 else 0
            expected[:, 0] = 2 * np.clip(delayed, -1, 1) - .5 * speed[:, 0]
            check(result.explicit_ctrl, expected)
            data = data.replace(explicit_history=result.explicit_next)
    np.testing.assert_array_equal(data.explicit_history[:, :64], commands[-64:, :, 3].T)
    np.testing.assert_array_equal(data.explicit_history[:, 64:], commands[-3:, :, 0].T)
