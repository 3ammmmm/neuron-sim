"""``Sim.forward`` and ``Scene.build`` inside ``ns.envs_per_partition``.

The launcher refuses a forward on packed state, so ``Sim.forward`` routes it: on the simulator it runs the
forward with one environment per partition, and on trainium state placed with more than one it copies the
state through the host (``checkpoint_step_extension.forward_placed``). The routing tests replace both ends
with recorders and need no device; the build test runs in the NKI simulator.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.io.checkpoint import checkpoint_step_extension
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim

XML = """<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .3"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
  </worldbody>
</mujoco>"""


@pytest.fixture
def calls(monkeypatch):
    """Record the calls of ``forward_placed`` and ``Sim._run_plan`` instead of running them."""
    seen = []

    def forward_placed(sim):
        seen.append(("forward_placed", sim))

    def run_plan(sim, nstep):
        seen.append(("run_plan", sim, nstep, launcher.step_settings().envs_per_partition))

    monkeypatch.setattr(checkpoint_step_extension, "forward_placed", forward_placed)
    monkeypatch.setattr(Sim, "_run_plan", run_plan)
    return seen


def test_packed_trainium_forward_copies_through_the_host(calls):
    sim = Sim(XML, nenv=2)
    calls.clear()
    sim._device = "trn"
    sim._data = SimpleNamespace(envs_per_partition=2)
    sim.forward()
    assert calls == [("forward_placed", sim)]


def test_packed_trainium_forward_ignores_the_setting_in_force(calls):
    sim = Sim(XML, nenv=2)
    calls.clear()
    sim._device = "trn"
    sim._data = SimpleNamespace(envs_per_partition=4)
    with ns.envs_per_partition(2):
        sim.forward()
    assert calls == [("forward_placed", sim)]


@pytest.mark.parametrize("data", [SimpleNamespace(envs_per_partition=1), SimpleNamespace()])
def test_unpacked_trainium_forward_runs_the_plan(calls, data):
    sim = Sim(XML, nenv=2)
    calls.clear()
    sim._device = "trn"
    sim._data = data
    sim.forward()
    assert calls == [("run_plan", sim, 0, 1)]


def test_unpacked_trainium_forward_runs_unpacked_inside_the_setting(calls):
    sim = Sim(XML, nenv=2)
    calls.clear()
    sim._device = "trn"
    sim._data = SimpleNamespace(envs_per_partition=1)
    with ns.envs_per_partition(2):
        sim.forward()
    assert calls == [("run_plan", sim, 0, 1)]


def test_simulator_forward_runs_unpacked_inside_the_setting(calls):
    sim = Sim(XML, nenv=2)
    calls.clear()
    sim._device = "sim"
    with ns.envs_per_partition(2):
        sim.forward()
        assert launcher.step_settings().envs_per_partition == 2
    assert calls == [("run_plan", sim, 0, 1)]


def test_cpu_forward_is_unchanged(calls):
    sim = Sim(XML, nenv=2)
    calls.clear()
    sim.forward()
    assert calls == [("run_plan", sim, 0, 1)]


def test_cpu_forward_inside_the_setting():
    """The reference device ignores the setting; the forward gives the same kinematics."""
    plain = Sim(XML, nenv=3)
    plain.forward()
    sim = Sim(XML, nenv=3)
    with ns.envs_per_partition(2):
        sim.forward()
    np.testing.assert_array_equal(sim.read("xpos")["xpos"], plain.read("xpos")["xpos"])


def _scene():
    scene = ns.Scene()
    scene.add_plane()
    box = scene.add_box((.1, .1, .1), pos=(0, 0, .3))
    return scene, box


@pytest.mark.simulator
def test_scene_build_inside_envs_per_partition_on_simulator():
    plain_scene, plain_box = _scene()
    plain_scene.build(nenv=4, device="simulator")
    scene, box = _scene()
    with ns.envs_per_partition(2):
        sim = scene.build(nenv=4, device="simulator")
        assert isinstance(sim, Sim)
        position = box.get_pos()
        assert position.shape == (4, 3) and np.isfinite(position).all()
        np.testing.assert_array_equal(position, plain_box.get_pos())
        sim.step(2)
    assert np.isfinite(box.get_pos()).all()
    with ns.envs_per_partition(2):
        sim.forward()
    assert np.isfinite(sim.read("xpos")["xpos"]).all()
