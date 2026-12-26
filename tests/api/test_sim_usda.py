"""ns.Sim on a rigid USDA stage: a .usda path or '#usda' text builds the same Sim as ns.usd.load."""

from pathlib import Path

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import UnsupportedModelError
from neuron_sim.io.usd.usd_step_extension import compile_for
from neuron_sim.sim import Sim

# One ball under a six-axis joint with limits open on one side ([-.04, inf] and [-inf, pi/2]) and a fixed
# value on one axis; stage units are centimetres. Infinite sides stay infinite until compiled for a dtype.
APIS = '(prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"])'
STAGE = '#usda 1.0\n(upAxis="Z")' + '''def PhysicsScene "Physics" {
    vector3f physics:gravityDirection = (0,0,-2)
    float physics:gravityMagnitude = 800
    int physics:timeStepsPerSecond = 128
}''' + f'def Sphere "Ball" {APIS} {{ double radius = 25 float physics:mass = 2 }}' + '''
def PhysicsJoint "Guide" (apiSchemas=["PhysicsLimitAPI:rotX", "PhysicsLimitAPI:transY",
    "PhysicsLimitAPI:transZ"]) {rel physics:body1=</Ball> float limit:rotX:physics:high=90
    float limit:transY:physics:low=-4 float limit:transZ:physics:low=2 float limit:transZ:physics:high=2}'''

MODEL_FIELDS = ("body_parentid", "body_pos", "body_quat", "body_mass", "body_inertia", "jnt_type", "jnt_limited",
                "jnt_axis", "jnt_range", "geom_type", "geom_size", "geom_bodyid")
TRAJECTORY = ("qpos", "qvel", "time")


@pytest.fixture
def stage(tmp_path):
    path = tmp_path / "scene.usda"
    path.write_text(STAGE, encoding="utf-8")
    return path


def _assert_same_model(first, second):
    for name in MODEL_FIELDS:
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name), strict=True, err_msg=name)
    assert first.opt.timestep == second.opt.timestep
    np.testing.assert_array_equal(first.opt.gravity, second.opt.gravity, strict=True)


def _trajectory(sim, steps=20):
    sim.step(steps)
    return sim.read(*TRAJECTORY)


def _assert_same(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)


@pytest.mark.parametrize("kind", [str, Path], ids=["str", "Path"])
def test_a_usda_path_builds_the_same_sim_as_ns_usd_load(stage, kind):
    sim = ns.Sim(kind(stage), nenv=2)
    reference = ns.usd.load(stage, nenv=2)
    assert isinstance(sim, Sim)
    assert sim.mjmodel is not None
    _assert_same_model(sim.mjmodel, reference.mjmodel)
    _assert_same(_trajectory(sim), _trajectory(reference))


def test_usda_text_builds_the_same_sim_as_the_file(stage):
    from_text = ns.Sim(STAGE, nenv=2)
    from_padded_text = ns.Sim("\n  " + STAGE, nenv=2)
    from_file = ns.Sim(stage, nenv=2)
    _assert_same_model(from_text.mjmodel, from_file.mjmodel)
    _assert_same_model(from_padded_text.mjmodel, from_file.mjmodel)
    _assert_same(_trajectory(from_text), _trajectory(from_file))


def test_the_suffix_is_matched_without_case(tmp_path):
    path = tmp_path / "SCENE.USDA"
    path.write_text(STAGE, encoding="utf-8")
    _assert_same_model(ns.Sim(path).mjmodel, ns.Sim(STAGE).mjmodel)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_infinite_range_sides_are_compiled_for_the_sim_dtype(dtype):
    sim = ns.Sim(STAGE, dtype=dtype)
    expected = compile_for(STAGE, dtype).jnt_range
    np.testing.assert_array_equal(sim.mjmodel.jnt_range, expected, strict=True)
    assert np.isfinite(sim.mjmodel.jnt_range).all()
    assert sim.mjmodel.jnt_range.max() == np.finfo(dtype).max


@pytest.mark.parametrize("suffix", [".usd", ".usdc", ".usdz", ".USDZ"])
def test_binary_usd_is_refused(tmp_path, suffix):
    path = tmp_path / f"scene{suffix}"
    path.write_bytes(b"PXR-USDC")
    with pytest.raises(UnsupportedModelError, match="binary USD is not supported; export the stage as .usda text") \
            as info:
        ns.Sim(path)
    assert isinstance(info.value, NotImplementedError)
    with pytest.raises(UnsupportedModelError, match="binary USD is not supported"):
        ns.Sim(str(path))


def test_a_missing_usda_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ns.Sim(tmp_path / "missing.usda")


def test_mjcf_sources_are_unchanged(tmp_path):
    xml = "<mujoco><worldbody><body><freejoint/><geom size='0.1'/></body></worldbody></mujoco>"
    path = tmp_path / "ball.xml"
    path.write_text(xml, encoding="utf-8")
    from_text, from_path = ns.Sim(xml), ns.Sim(path)
    assert from_text.mjmodel.nq == from_path.mjmodel.nq == 7


def test_a_usda_sim_saves_and_restores(stage, tmp_path):
    sim = ns.Sim(stage, nenv=2)
    sim.step(5)
    path = tmp_path / "state.bin"
    sim.save(path)
    saved = sim.read(*TRAJECTORY)
    sim.step(5)
    sim.restore(path)
    _assert_same(sim.read(*TRAJECTORY), saved)


@pytest.mark.simulator
def test_a_usda_sim_on_the_simulator_matches_ns_usd_load(stage):
    sim = ns.Sim(stage, nenv=2, device="simulator")
    reference = ns.usd.load(stage, nenv=2, device="simulator")
    _assert_same(_trajectory(sim, 5), _trajectory(reference, 5))
