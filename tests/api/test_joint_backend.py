"""Exercise the adapter against independent Sim runs and unit-mass Euler motion."""

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from tests.support import fixtures as testing
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.sim import Sim

MODEL = """
<mujoco>
  <option timestep="0.02" gravity="0 0 0" integrator="Euler"/>
  <worldbody>
    <body>
      <freejoint name="root"/>
      <geom type="sphere" size="0.1" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <actuator><motor joint="root" gear="1 0 0 0 0 0"/></actuator>
</mujoco>
"""
FIELDS = ("qpos", "qvel", "time")


def _frame(backend):
    return {"qpos": backend.joint_pos, "qvel": backend.joint_vel, "time": backend.time}


def _check(actual, expected):
    testing.assert_fields(actual, expected, "integrate_euler", dtype=np.float32)


def _check_sim(sim, expected, ctrl):
    state = sim.read(*FIELDS, "ctrl")
    np.testing.assert_array_equal(state.pop("ctrl"), ctrl, strict=True)
    _check(state, expected)


@pytest.fixture
def launches(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    completed = []
    simulate = _conv.Kernel.simulate_batch

    def observe(kernel, *args):
        result = simulate(kernel, *args)
        completed.append(kernel.segment)
        return result

    monkeypatch.setattr(_conv.Kernel, "simulate_batch", observe)
    return completed


def _step(engine, device, nenv, launches):
    launches.clear()
    engine.step()
    record = launcher.last_run()
    assert (record["device"], record["nstep"]) == (device, 1)
    segments = [item for item in record["steps"] if item["execution"] != "host"]
    assert segments[-1]["segment"] == "integrate_euler"
    if device == "sim":
        assert all(item["execution"] == item["executed"] == "simulator" for item in segments)
        for segment in ("actuation", "integrate_euler"):
            assert launches.count(segment) == (nenv + 127) // 128
    else:
        assert all(item["execution"] == "reference" for item in segments)
        assert not launches


@pytest.mark.simulator
@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_submit_step_refresh(device, nenv, launches):
    backend = JointBackend(MODEL, nenv, device)
    reference = Sim(MODEL, nenv, device)
    expected = {"qpos": np.zeros((nenv, 7)), "qvel": np.zeros((nenv, 6)), "time": np.zeros(nenv)}
    expected["qpos"][:, 3] = 1
    _check(_frame(backend), expected)
    submitted = np.zeros((nenv, 1), np.float32)
    first = np.linspace(1, 2, nenv, dtype=np.float32)[:, None]
    for target, submit in ((first, True), (-3 * first, True), (4 * first, False)):
        previous = _frame(backend)
        caller = target.copy()
        backend.set_control(caller)
        caller.fill(99)
        backend.ctrl.fill(88)
        np.testing.assert_array_equal(backend.ctrl, target, strict=True)
        _check_sim(backend.sim, expected, submitted)
        if submit:
            backend.write_data_to_sim()
            reference.write(ctrl=target)
            submitted = target
        _check_sim(backend.sim, expected, submitted)
        _step(backend, device, nenv, launches)
        _check(_frame(backend), previous)
        _step(reference, device, nenv, launches)
        expected["qvel"][:, 0] += 0.02 * submitted[:, 0].astype(np.float64)
        expected["qpos"][:, 0] += 0.02 * expected["qvel"][:, 0]
        expected["time"] += 0.02
        _check_sim(reference, expected, submitted)
        public = reference.read(*FIELDS)
        _check_sim(backend.sim, public, submitted)
        for _ in range(2):
            backend.refresh()
            _check(_frame(backend), public)
            np.testing.assert_array_equal(backend.ctrl, target, strict=True)
            for array in _frame(backend).values():
                array.fill(77)
            _check(_frame(backend), public)
            _check_sim(backend.sim, public, submitted)


@pytest.mark.simulator
@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_last_environment_only(device, nenv, launches):
    frames = []
    for last in (1, -2):
        backend = JointBackend(MODEL, nenv, device)
        ctrl = np.ones((nenv, 1), np.float32)
        ctrl[-1] = last
        backend.set_control(ctrl)
        backend.write_data_to_sim()
        _step(backend, device, nenv, launches)
        backend.refresh()
        frame = _frame(backend)
        _check_sim(backend.sim, frame, ctrl)
        _check({"qvel": frame["qvel"][:, :1], "qpos": frame["qpos"][:, :1]},
               {"qvel": ctrl * 0.02, "qpos": ctrl * 0.0004})
        frames.append(frame)
    baseline, changed = frames
    if nenv > 1:
        _check({name: changed[name][:-1] for name in FIELDS}, {name: baseline[name][:-1] for name in FIELDS})
    for name in ("qpos", "qvel"):
        assert changed[name][-1, 0] < 0 < baseline[name][-1, 0]


@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
def test_invalid_control_preserves_staging(device):
    backend = JointBackend(MODEL, 7, device)
    pending = np.ones((7, 1), np.float32)
    backend.set_control(pending)
    for shape in ((7, 7), (7, 6), (1, 1), (7,), (7, 1, 1)):
        with pytest.raises(ValueError, match="ctrl shape"):
            backend.set_control(np.zeros(shape, np.float32))
    with pytest.raises(TypeError, match="float32"):
        backend.set_control(pending.astype(np.float64))
    np.testing.assert_array_equal(backend.ctrl, pending, strict=True)
    np.testing.assert_array_equal(backend.sim.read("ctrl")["ctrl"], np.zeros_like(pending), strict=True)


@pytest.mark.parametrize("field", FIELDS)
def test_stale_refresh_detected(field, monkeypatch):
    backend = JointBackend(MODEL)
    old = _frame(backend)
    backend.set_control(np.ones((1, 1), np.float32))
    backend.write_data_to_sim()
    backend.step()
    read = backend.sim.read
    current = read(*FIELDS)

    def stale(*names):
        frame = read(*names)
        frame[field] = old[field]
        return frame

    monkeypatch.setattr(backend.sim, "read", stale)
    backend.refresh()
    with pytest.raises(AssertionError, match=field):
        _check(_frame(backend), current)
