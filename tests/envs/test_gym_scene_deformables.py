"""GymBatch and GymStep built from a Scene with deformable bodies.

A cable needs host work after every step (it binds its next frame); the adapters do it as Scene.step does, so a
cable keeps moving, also when they are given the Sim the Scene built instead of the Scene. GymStep adds batch views for an unbuilt Scene whose topics come from add_deformable.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim import sensors
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_step_extension import GymStep, _views_attached

NENV = 2
STEPS = 20


def _cable_scene():
    scene = ns.Scene(dt=1e-3)
    scene.add_plane()
    rope = scene.add_deformable("cable", nd.Polyline.line((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)), name="rope",
                                material=nd.Cable(stiffness=50.0, damping=0.5, bending_stiffness=1e-4,
                                                  linear_density=0.1),
                                resolution=0.1, pin=[0])
    return scene, rope


def _fem_scene():
    scene = ns.Scene(dt=1e-3)
    scene.add_plane()
    scene.add_deformable("fem", nd.Box((0.4, 0.1, 0.1)), pos=(0.0, 0.0, 0.5),
                         material=nd.FemElastic(youngs_modulus=2e5), resolution=0.05)
    return scene


def _scene_reference():
    scene, rope = _cable_scene()
    scene.build(nenv=NENV, device="simulator")
    scene.step(STEPS)
    return rope.get_positions()


@pytest.mark.simulator
@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
def test_a_cable_keeps_moving_through_the_adapter(adapter):
    scene, rope = _cable_scene()
    env = adapter(scene, nenv=NENV, device="simulator")
    action = np.zeros((NENV, env.action_width), np.float32)
    start = rope.get_positions()
    positions = []
    for _ in range(STEPS):
        env.step(action)
        positions.append(rope.get_positions())
    assert np.all(positions[0][:, -1, 2] < start[:, -1, 2])           # the free end falls in the first step
    assert np.all(positions[-1][:, -1, 2] < positions[1][:, -1, 2])   # and keeps falling after it
    assert_allclose(positions[-1], _scene_reference(), atol=1e-6)     # as with Scene.step


@pytest.mark.simulator
@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
def test_a_cable_keeps_moving_through_the_adapter_given_the_built_sim(adapter):
    scene, rope = _cable_scene()
    if adapter is GymStep:
        scene.add_options(sensors.Options(views=True))      # a built Sim must already publish batch views
    sim = scene.build(nenv=NENV, device="simulator")
    env = adapter(sim)
    assert env.scene is None
    action = np.zeros((NENV, env.action_width), np.float32)
    start = rope.get_positions()
    positions = []
    for _ in range(STEPS):
        env.step(action)
        positions.append(rope.get_positions())
    assert np.all(positions[0][:, -1, 2] < start[:, -1, 2])           # the free end falls in the first step
    assert np.all(positions[-1][:, -1, 2] < positions[1][:, -1, 2])   # and keeps falling after it
    assert_allclose(positions[-1], _scene_reference(), atol=1e-6)     # as with Scene.step


def test_gym_step_adds_batch_views_for_a_deformable_scene():
    scene = _fem_scene()
    env = GymStep(scene, nenv=NENV, device="cpu")
    assert _views_attached(env.sim)
    assert any(getattr(option, "topic", None) == "sensors" and option.views for option in scene._options)
    env.reset()
    _, _, _, _, info = env.step(np.zeros((NENV, env.action_width), np.float32))
    assert info["elapsed_steps"].tolist() == [1] * NENV
