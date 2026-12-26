"""BackendStep resets go through Sim.reset: attached topics, randomize redraws and reset counts reset too."""

import numpy as np
import pytest

from neuron_sim import randomize, sensors
from neuron_sim.envs.backend_step_extension import BackendStep
from neuron_sim.envs.joint_backend import JointBackend
from neuron_sim.errors import OptionsError
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.sim import Sim

MODEL = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="cart"><joint name="slide" type="slide" axis="1 0 0"/><geom size="0.1" mass="2"/></body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""

NENV = 4
DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator))


def _options():
    return [randomize.Options(mass=(0.5, 1.5), seed=5)]


def _records(sim):
    return sim.solver("randomize").read()


def _same(actual, expected):
    assert actual.keys() == expected.keys()
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def _backend(device):
    backend = JointBackend(MODEL, NENV, device)
    backend.sim.attach(*_options(), sensors.Options(views=True))
    return BackendStep(backend)


@pytest.mark.parametrize("device", DEVICES)
def test_reset_redraws_counts_and_publishes_like_sim_reset(device):
    api = _backend(device)
    reference_sim = Sim(MODEL, NENV, device, options=_options())
    before = _records(api.sim)
    _same(before, _records(reference_sim))
    generation = views.snapshot(api.sim).generation.copy()
    qpos = np.array([[0.5], [0.25]], np.float32)

    receipt = api.reset([3, 1], qpos=qpos)
    reference_sim.reset([3, 1], qpos=qpos)

    after = _records(api.sim)
    _same(after, _records(reference_sim))
    assert any(not np.array_equal(after[name][[1, 3]], before[name][[1, 3]]) for name in after)
    for name in after:
        np.testing.assert_array_equal(after[name][[0, 2]], before[name][[0, 2]], err_msg=name)
    np.testing.assert_array_equal(api.sim.reset_counts(), [1, 2, 1, 2])
    np.testing.assert_array_equal(api.sim.reset_counts(), reference_sim.reset_counts())
    _same(api.sim.read("qpos", "qvel", "ctrl"), reference_sim.read("qpos", "qvel", "ctrl"))
    np.testing.assert_array_equal(receipt.selected, [False, True, False, True])
    np.testing.assert_array_equal(receipt.request_index, [-1, 1, -1, 0])
    current = views.snapshot(api.sim)
    np.testing.assert_array_equal(current.generation, generation + np.array([0, 1, 0, 1]))
    np.testing.assert_array_equal(current.frame[[1, 3]], [0, 0])
    np.testing.assert_array_equal(current.committed, [False, True, False, True])


@pytest.mark.parametrize("device", DEVICES)
def test_duplicate_and_empty_resets_change_nothing(device):
    api = _backend(device)
    api.control(1)
    records = _records(api.sim)
    state = api.sim.read("qpos", "qvel")

    with pytest.raises(ValueError, match="duplicate"):
        api.reset([2, 0, 2])
    receipt = api.reset([])

    assert not receipt.selected.any() and (receipt.request_index == -1).all()
    _same(_records(api.sim), records)
    _same(api.sim.read("qpos", "qvel"), state)
    np.testing.assert_array_equal(api.sim.reset_counts(), np.ones(NENV))


def test_failed_publication_puts_the_host_batch_back(monkeypatch):
    api = _backend("cpu")
    api.control(1)
    records = _records(api.sim)
    state = api.sim.read("qpos", "qvel", "ctrl")
    published = {name: getattr(api.sim._data, name).copy() for name in ("view_header", "view_values")}

    def fail(*args, **kwargs):
        raise RuntimeError("publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(views, "publish", fail)
        with pytest.raises(RuntimeError, match="publication failed"):
            api.reset([1])

    _same(_records(api.sim), records)
    _same(api.sim.read("qpos", "qvel", "ctrl"), state)
    _same({name: getattr(api.sim._data, name) for name in published}, published)
    np.testing.assert_array_equal(api.sim.reset_counts(), np.ones(NENV))


def test_views_must_come_with_the_other_topics():
    backend = JointBackend(MODEL, NENV, "cpu")
    backend.sim.attach(*_options())
    with pytest.raises(OptionsError, match="views=True"):
        BackendStep(backend)
