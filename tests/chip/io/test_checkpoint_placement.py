"""Restore, set_state, warm-up and fork keep a trainium Sim's own placement.

A Sim made inside ``ns.shards(2)`` or ``ns.envs_per_partition(2)`` keeps its cores and its packing when these
calls run outside the setting, and gets back exactly the saved state. ``sim.forward()`` on packed state, and
``forward_placed`` on state split across cores, give the fields of an unpacked Sim in the same state.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.io.checkpoint import checkpoint_step_extension as checkpoint

pytestmark = pytest.mark.chip

XML = """
<mujoco>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <body pos="0 0 .3">
      <freejoint/>
      <geom type="box" size=".1 .1 .1"/>
    </body>
  </worldbody>
</mujoco>
"""
NENV = 256
SETTINGS = {"shards": (ns.shards, (2, 1)), "packed": (ns.envs_per_partition, (1, 2))}
KINEMATICS = ("xpos", "xquat", "cvel")


def _placement(sim):
    return len(sim._data.shards) or 1, getattr(sim._data, "envs_per_partition", 1)


def _distinct(sim):
    """Every environment in its own pose and velocity, so a moved row shows."""
    rows = np.arange(NENV, dtype=np.float32)
    qpos = np.zeros((NENV, 7), np.float32)
    qpos[:, 0] = rows * .01 - 1.28
    qpos[:, 1] = np.sin(rows) * .5
    qpos[:, 2] = .3 + rows * 1e-3
    qpos[:, 3] = 1
    qvel = np.zeros((NENV, 6), np.float32)
    qvel[:, 0] = np.cos(rows) * .2
    qvel[:, 5] = rows * 1e-2
    sim.write(qpos=qpos, qvel=qvel)


@pytest.fixture(params=sorted(SETTINGS))
def placed(request):
    """A trainium Sim made inside the setting, and the placement that setting gives it."""
    setting, (cores, count) = SETTINGS[request.param]
    if cores > 1:
        from neuron_sim.runtime.device import topology

        if topology()["visible"] < cores:
            pytest.skip(f"needs {cores} visible NeuronCores")
    with setting(2):
        sim = ns.Sim(XML, nenv=NENV, device="trainium")
    _distinct(sim)
    assert _placement(sim) == (cores, count)
    return sim, (cores, count)


def _same(sim, saved):
    for name, value in sim.read(*saved).items():
        np.testing.assert_array_equal(value, saved[name], err_msg=name)


def test_restore_keeps_the_placement_and_the_state(placed, tmp_path):
    sim, placement = placed
    saved = sim.read("qpos", "qvel", "time")
    path = tmp_path / "state.bin"
    sim.save(path)
    sim.step(3)
    sim.restore(path)
    assert _placement(sim) == placement
    _same(sim, saved)


def test_partial_restore_keeps_the_other_rows(placed, tmp_path):
    sim, placement = placed
    saved = sim.read("qpos", "qvel")
    path = tmp_path / "state.bin"
    sim.save(path)
    sim.step(3)
    stepped = sim.read("qpos", "qvel")
    selected = np.zeros(NENV, bool)
    selected[::3] = True
    sim.restore(path, selected=selected)
    assert _placement(sim) == placement
    for name, value in sim.read("qpos", "qvel").items():
        np.testing.assert_array_equal(value, np.where(selected[:, None], saved[name], stepped[name]), err_msg=name)


def test_set_state_keeps_the_placement_and_the_state(placed):
    sim, placement = placed
    saved = sim.read("qpos", "qvel", "time")
    state = sim.get_state()
    sim.step(3)
    sim.set_state(state)
    assert _placement(sim) == placement
    _same(sim, saved)


def test_warmup_keeps_the_placement_and_the_state(placed):
    sim, placement = placed
    saved = sim.read("qpos", "qvel", "time")
    assert sim.warmup() is True
    assert _placement(sim) == placement
    _same(sim, saved)
    sim.step(2)
    assert _placement(sim) == placement
    assert np.isfinite(sim.read("qpos")["qpos"]).all()


def test_fork_keeps_the_placement_and_the_state(placed, tmp_path):
    sim, placement = placed
    saved = sim.read("qpos", "qvel", "time")
    path = tmp_path / "state.bin"
    sim.save(path)
    branch = sim.fork(path)
    assert _placement(branch) == placement and _placement(sim) == placement
    _same(branch, saved)
    branch.step(3)
    _same(sim, saved)


def test_forward_matches_an_unpacked_sim(placed):
    sim, placement = placed
    plain = ns.Sim(XML, nenv=NENV, device="trainium")
    _distinct(plain)
    plain.forward()
    if placement[1] > 1:
        sim.forward()
    else:
        checkpoint.forward_placed(sim)
    assert _placement(sim) == placement
    assert sim.last_run() is not None and sim.last_run()["nstep"] == 0
    for name, value in plain.read(*KINEMATICS).items():
        np.testing.assert_allclose(sim.read(name)[name], value, rtol=1e-5, atol=1e-6, err_msg=name)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], plain.read("qpos")["qpos"])
