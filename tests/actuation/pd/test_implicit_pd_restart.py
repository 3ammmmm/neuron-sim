"""Restart boundaries and closed-form first load for the formal PD binding."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.actuation.pd import implicit_pd_restart as restart
from neuron_sim.actuation.pd.implicit_pd_step.static import fields
from neuron_sim.actuation.pd.implicit_pd_step import reference as implicit_pd_step
from neuron_sim.types import make_data_class

CONTROLS = {"pd_target_length", "pd_target_velocity", "pd_target_xquat", "pd_kp", "pd_kd",
            "pd_enabled", "pd_selected", "pd_last_error", "pd_last_target_velocity", "pd_last_force"}


def _model(dtype, gears=(2, -1, 3), **arrays):
    motors = ''.join(f'<motor name="drive{index}" joint="slide" gear="{gear}"/>'
                     for index, gear in enumerate(gears))
    xml = f"""<mujoco><option timestep=".125"/><worldbody><body>
        <joint name="slide" type="slide"/><geom size=".1"/></body></worldbody>
        <actuator>{motors}</actuator></mujoco>"""
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    return replace(model, arrays={**model.arrays, **arrays}).cast(dtype)


def _data(model, count, seed):
    rng = np.random.default_rng(seed)
    ports = {**fields(model), "predicted_velocity": ((model.nv,), model.dtype)}
    values = {}
    for name, (shape, dtype) in ports.items():
        size = (count, *shape)
        values[name] = (rng.integers(2, size=size).astype(bool) if dtype == np.bool_
                        else rng.uniform(.1, 2, size).astype(dtype))
    for name in ("pd_xquat", "pd_target_xquat"):
        values[name] /= np.linalg.norm(values[name], axis=-1, keepdims=True)
    return make_data_class(values)(count, model.dtype, **values)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("count,src,dst", [(0, [], []), (1, [0], [0]), (7, [3, 1, 1], [1, 3, 6]),
                                          (129, [128, 0, 127], [127, 128, 0])])
def test_private_rows_and_workspace(dtype, count, src, dst):
    model = _model(dtype, pd_orientation=np.array([[2, 0, 1]]))
    source = _data(model, count, 11)
    target = _data(model, count, 22)
    before = {name: value.copy() for name, value in vars(target).items() if isinstance(value, np.ndarray)}
    saved = {name: getattr(source, name).copy() for name in CONTROLS}
    snapshot = restart.save(model, source)
    assert set(snapshot.state) == CONTROLS
    for name in CONTROLS:
        getattr(source, name).fill(0)
        np.testing.assert_array_equal(snapshot.state[name], saved[name], strict=True)
        assert not snapshot.state[name].flags.writeable
    result = restart.restore(model, target, snapshot, dst, src_ids=src)
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(target, name), original, strict=True)
        expected = original.copy()
        if name in CONTROLS:
            for start, end in zip(src, dst, strict=True):
                expected[end] = saved[name][start]
            assert not np.shares_memory(getattr(result, name), getattr(target, name))
            assert not np.shares_memory(getattr(result, name), snapshot.state[name])
        np.testing.assert_array_equal(getattr(result, name), expected, strict=True, err_msg=name)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("count", [1, 7, 129])
def test_first_load_after_switch(dtype, count):
    model = _model(dtype, (2, -1))
    source = _data(model, count, 3)
    source.pd_selected[:] = [True, False]
    source.pd_enabled[:] = True
    source.pd_kp[:] = 8
    source.pd_kd[:] = 1
    source.pd_target_velocity[:] = .5
    source.pd_target_length[:] = -2
    prior = implicit_pd_step.run(model, source)
    old = restart.save(model, prior)
    prior.pd_target_length[:, 0] = np.arange(count) / 16 + 1
    prior.pd_target_velocity[:, 0] = -1
    switched = restart.save(model, prior)
    current = _data(model, count, 4)
    current.actuator_moment[:, :, 0] = [2, -1]
    current.actuator_length[:] = [.5, -.25]
    current.qvel[:, 0] = np.arange(count) / 32 - .5
    response = .5 + np.arange(count) % 3 * .25
    current.mass_response[:, 0, 0] = response
    current.actuator_force[:] = [101, 2]
    current.qfrc_actuator[:] = -71
    current.predicted_velocity[:] = 99
    for snapshot, target, speed in ((switched, np.arange(count) / 16 + 1, -1), (old, -2, .5)):
        restored = restart.restore(model, current, snapshot)
        current = implicit_pd_step.run(model, restored)
        free_velocity = np.arange(count) / 32 - .5 - .125 * response * 2
        force = (8 * (target - .5) + speed - 4 * free_velocity) / (1 + response)
        expected = {"actuator_force": np.column_stack((force, np.full(count, 2.))),
                    "qfrc_actuator": (2 * force - 2)[:, None]}
        actual = {name: getattr(current, name) for name in expected}
        if dtype == np.float64:
            testing.assert_fields(actual, expected, "actuation")
        else:
            for name, reference in expected.items():
                bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(reference))
                assert np.all(np.abs(actual[name] - reference) <= bound), name
        np.testing.assert_array_equal(current.actuator_force[:, 1], 2)
        np.testing.assert_array_equal(current.pd_last_force[:, 0], current.actuator_force[:, 0])
        np.testing.assert_array_equal(current.pd_last_error[:, 0], target - .5)
        np.testing.assert_array_equal(current.pd_last_target_velocity[:, 0], speed)
        np.testing.assert_array_equal(current.pd_last_force[:, 1], source.pd_last_force[:, 1])
        np.testing.assert_array_equal(current.pd_valid, np.tile([True, False], (count, 1)))


@pytest.mark.parametrize("change", ["actuator_outadr", "actuator_gear", "actuator_gainprm", "actuator_forcerange",
                                    "actuator_ctrlrange", "actuator_trnid", "actuator_group", "pd_speed", "pd_brake",
                                    "pd_orientation", "pd_drive", "disableactuator", "timestep", "name_actuatoradr"])
def test_reject_same_layout(change):
    model = _model(np.float32, pd_orientation=np.array([[2, 0, 1]]), pd_speed=np.tile([0., 2.], (3, 1)),
                   pd_drive=np.full((3, 2), 3.), pd_brake=np.full((3, 2), 5.))
    data = _data(model, 7, 5)
    snapshot = restart.save(model, data)
    if change in ("disableactuator", "timestep"):
        other = replace(model, opt=replace(model.opt, **{change: 1}))
    else:
        table = model.arrays[change].copy()
        if change in ("actuator_outadr", "actuator_gear", "name_actuatoradr"):
            table[[0, 1]] = table[[1, 0]]
        elif change == "pd_orientation":
            table[:] = [[0, 2, 1]]
        elif change == "actuator_group":
            table[1] = 2
        elif change == "pd_speed":
            table[1, 1] = 3
        else:
            table[1, 0] -= 1
        other = replace(model, arrays={**model.arrays, change: table})
    with pytest.raises(ValueError, match="channels"):
        restart.restore(other, data, snapshot)


def test_compatible_model_and_partial_repeat():
    model = _model(np.float64)
    other = _model(np.float64)
    other = replace(other, arrays={**other.arrays, "body_mass": other.body_mass * 2})
    source = _data(model, 129, 6)
    target = _data(other, 129, 7)
    snapshot = restart.save(model, source)
    first = restart.restore(other, target, snapshot, [128, 0])
    first.pd_last_force[128] = -1
    second = restart.restore(other, first, snapshot, [128, 2])
    for name in CONTROLS:
        expected = getattr(target, name).copy()
        expected[[0, 2, 128]] = getattr(source, name)[[0, 2, 128]]
        np.testing.assert_array_equal(getattr(second, name), expected)
    np.testing.assert_array_equal(second.mass_response, target.mass_response)


@pytest.mark.parametrize("count,nout", [(7, 0), (0, 3)])
def test_empty(count, nout):
    model = _model(np.float32, (2,) * nout)
    data = _data(model, count, 8)
    result = restart.restore(model, data, restart.save(model, data))
    for name in CONTROLS:
        np.testing.assert_array_equal(getattr(result, name), getattr(data, name), strict=True)


@pytest.mark.parametrize("dst,src,error", [([1, 1], [2, 3], ValueError), ([1], [], ValueError),
                                          ([0, True], [1, 2], ValueError), ([1.5], [0], ValueError),
                                          ([-1], [0], IndexError), ([1], [7], IndexError)])
def test_bad_mapping(dst, src, error):
    model = _model(np.float32)
    target = _data(model, 7, 9)
    before = {name: getattr(target, name).copy() for name in CONTROLS}
    snapshot = restart.save(model, _data(model, 7, 10))
    with pytest.raises(error):
        restart.restore(model, target, snapshot, dst, src_ids=src)
    for name in CONTROLS:
        np.testing.assert_array_equal(getattr(target, name), before[name])


def test_bad_state():
    model = _model(np.float64)
    data = _data(model, 7, 12)
    snapshot = restart.save(model, data)
    for state in ({**snapshot.state, "qvel": data.qvel}, {**snapshot.state, "pd_enabled": data.pd_kp},
                  {**snapshot.state, "pd_last_error": data.pd_last_error[:, :1]}):
        with pytest.raises(ValueError):
            restart.restore(model, data, replace(snapshot, state=state))
    with pytest.raises(ValueError):
        restart.save(model, data.replace(pd_kp=data.pd_kp[:, :1]))
    with pytest.raises(ValueError):
        restart.restore(model, _data(model, 1, 13), snapshot)
    with pytest.raises(ValueError):
        restart.restore(model, _data(model.cast(np.float32), 7, 14), snapshot)
