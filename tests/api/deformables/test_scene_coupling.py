"""Deformable bodies meeting rigid bodies through ns.Scene on the cpu: a coupled liquid pushes a free ball, nodes
attached to a free box follow it, and what a coupling link cannot do is refused when the body is added or the
scene is built.

MPM bodies do not couple: the mpm-rigid coupling step moves particles force-free (no gravity, no stress), so
``couple=`` is refused for them and an MPM body meets the scene's ground planes and its domain walls only."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.errors import SceneError

DOMAIN = ((-0.3, -0.3, 0.0), (0.3, 0.3, 0.6))


def _liquid_and_ball(couple="ball", integrator="euler", gravity=(0.0, 0.0, 0.0)):
    """A 0.2 m block of liquid in the box ``DOMAIN`` and a free ball just above it, without a ground plane (the
    sph-rigid link takes no rigid contacts)."""
    scene = ns.Scene(dt=1e-3, integrator=integrator, gravity=gravity)
    ball = scene.add_sphere(0.05, name="ball", pos=(0.0, 0.0, 0.26), mass=1.0)
    water = scene.add_deformable("sph", nd.Box((0.2, 0.2, 0.2)), name="water", material=nd.SphLiquid(stiffness=10.0),
                                 pos=(0.0, 0.0, 0.1), resolution=0.05, domain=DOMAIN, couple=couple)
    return scene, ball, water


def _jelly(scene, **keywords):
    return scene.add_deformable("mpm", nd.Box((0.1, 0.1, 0.1)), name="jelly", resolution=0.025,
                                pos=(0.0, 0.0, 0.2), domain=DOMAIN, **keywords)


def _beam(scene, **keywords):
    return scene.add_deformable("fem", nd.Box((0.4, 0.1, 0.1)), name="beam", resolution=0.05,
                                material=nd.FemElastic(youngs_modulus=2e5), pos=(0.0, 0.0, 0.5), **keywords)


def _far_end(points):
    return points[:, 0] >= points[:, 0].max() - 1e-6


# --------------------------------------------------------------------------------------------- links that work

def test_a_coupled_liquid_pushes_a_free_ball():
    scene, ball, water = _liquid_and_ball()
    sim = scene.build(nenv=2, device="cpu")
    assert water._view.topic == "coupling"
    assert sim.entity("water") is water and sim.entity("ball") is ball
    assert_allclose(ball.get_qvel(), 0.0)
    scene.step(20)
    qvel = ball.get_qvel()
    assert np.isfinite(qvel).all() and np.isfinite(water.get_positions()).all()
    assert np.abs(qvel[:, :3]).max() > 0.0                          # without gravity only the liquid moves it
    assert_allclose(qvel[0], qvel[1], atol=1e-6)


def test_an_uncoupled_liquid_leaves_the_ball_alone():
    scene, ball, water = _liquid_and_ball(couple=None)
    scene.build(nenv=2, device="cpu")
    assert water._view.topic == "sph"
    scene.step(20)
    assert np.isfinite(water.get_positions()).all()
    assert_allclose(ball.get_qvel(), 0.0)


def test_nodes_attached_to_a_free_box_follow_it():
    scene = ns.Scene(dt=1e-3)
    scene.add_plane()
    crate = scene.add_box((0.1, 0.1, 0.1), name="crate", pos=(0.25, 0.0, 0.5), mass=2.0)
    beam = _beam(scene, attach=[(_far_end, "crate")])
    sim = scene.build(nenv=1, device="cpu")
    assert beam._view.topic == "coupling"
    start, box = beam.get_positions(), crate.get_qpos()
    scene.step(20)
    end = beam.get_positions()
    assert np.isfinite(end).all() and np.any(end != start)
    assert crate.get_qpos()[0, 2] < box[0, 2]                       # the box falls with the beam
    gap = sim.solver("coupling").read("link_point_position", "link_anchor_position")
    assert np.abs(gap["link_point_position"] - gap["link_anchor_position"]).max() < 5e-3


# --------------------------------------------------------------------------------------------- refusals

def test_rk4_is_refused_by_the_liquid_link():
    scene, _, _ = _liquid_and_ball(integrator="rk4")
    with pytest.raises(SceneError, match="integrator"):
        scene.build(device="cpu")


def test_two_coupled_kinds_are_refused():
    scene, _, _ = _liquid_and_ball()
    scene.add_box((0.1, 0.1, 0.1), name="crate", pos=(1.0, 0.0, 0.5))
    with pytest.raises(SceneError, match="one coupling link per simulation"):
        _beam(scene, attach=[(_far_end, "crate")])
    assert "beam" not in scene.entities()


def test_mpm_couple_is_refused():
    scene = ns.Scene(dt=1e-3, integrator="euler")
    scene.add_box((0.1, 0.1, 0.1), name="crate", pos=(0.0, 0.0, 0.4))
    with pytest.raises(SceneError, match="force-free"):
        _jelly(scene, couple="crate")
    with pytest.raises(SceneError, match="force-free"):
        _jelly(scene, couple=True)


def test_mpm_pin_is_refused():
    with pytest.raises(SceneError, match="particles cannot be pinned"):
        _jelly(ns.Scene(), pin=lambda p: p[:, 2] < 0.16)


def test_mpm_attach_is_refused():
    scene = ns.Scene()
    scene.add_box((0.1, 0.1, 0.1), name="crate")
    with pytest.raises(SceneError, match="particles cannot be attached"):
        _jelly(scene, attach=[(lambda p: p[:, 2] < 0.16, "crate")])


def test_cloth_couple_is_refused():
    with pytest.raises(SceneError, match="use attach="):
        ns.Scene().add_deformable("cloth", nd.Sheet((0.2, 0.2)), resolution=0.05, couple="all")


def test_a_user_mpm_options_next_to_an_mpm_body_is_refused():
    scene = ns.Scene(dt=1e-3, integrator="euler", options=[ns.mpm.Options(state={})])
    scene.add_plane()
    _jelly(scene)
    with pytest.raises(SceneError, match="ns.mpm.Options"):
        scene.build(device="cpu")
    assert not scene.built


def test_a_user_mpm_options_added_later_is_refused_too():
    scene = ns.Scene(dt=1e-3, integrator="euler")
    _jelly(scene)
    scene.add_options(ns.mpm.Options(state={}))
    with pytest.raises(SceneError, match="fill the mpm Options themselves"):
        scene.build(device="cpu")


def test_a_user_coupling_options_next_to_a_coupled_liquid_is_refused():
    scene, _, _ = _liquid_and_ball()
    scene.add_options(ns.coupling.Options(ns.coupling.Link("pbd", "rigid")))
    with pytest.raises(SceneError, match="one coupling link per simulation"):
        scene.build(device="cpu")
