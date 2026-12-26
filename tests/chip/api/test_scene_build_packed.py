"""``Scene.build`` on trainium inside ``ns.envs_per_partition``.

The build forward and the default warm-up copy packed state through the host; the Sim keeps its packing, and
the positions after the build match those of the same scene built with one environment per partition.
"""

import numpy as np
import pytest

import neuron_sim as ns

pytestmark = pytest.mark.chip

NENV = 256


def _scene():
    scene = ns.Scene()
    scene.add_plane()
    box = scene.add_box((.1, .1, .1), pos=(.05, -.02, .3))
    return scene, box


def test_scene_build_packed_matches_unpacked():
    plain_scene, plain_box = _scene()
    plain = plain_scene.build(nenv=NENV, device="trainium")
    scene, box = _scene()
    with ns.envs_per_partition(2):
        sim = scene.build(nenv=NENV, device="trainium")
    assert sim._data.envs_per_partition == 2
    assert plain._data.envs_per_partition == 1
    np.testing.assert_allclose(box.get_pos(), plain_box.get_pos(), rtol=1e-5)
    np.testing.assert_allclose(sim.read("xpos")["xpos"], plain.read("xpos")["xpos"], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(sim.read("qpos")["qpos"], plain.read("qpos")["qpos"])
    sim.step(5)
    with ns.envs_per_partition(2):
        sim.step(5)
    assert sim._data.envs_per_partition == 2
    assert np.isfinite(sim.read("qpos")["qpos"]).all()


def test_forward_on_packed_state_keeps_the_packing():
    scene, box = _scene()
    with ns.envs_per_partition(2):
        sim = scene.build(nenv=NENV, device="trainium", warmup=False)
    before = box.get_pos()
    sim.forward()
    assert sim._data.envs_per_partition == 2
    assert sim.last_run() is not None
    np.testing.assert_allclose(box.get_pos(), before, rtol=1e-5)
