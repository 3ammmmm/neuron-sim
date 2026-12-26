import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.runtime import launcher
from tests.support.cases.scene_batch_scenarios import batch_actions, batch_model, named_columns, reference_frames


def _apply(scene, action):
    if action.reset:
        scene.sim.reset(env_ids=action.rows)
    elif action.steps:
        scene.step(action.steps)
    else:
        targets = {}
        for name, update in action.updates.items():
            entity = scene.get_entity(name)
            if "ctrl" in update:
                local, values = update["ctrl"]
                target = scene.sim.read("ctrl")["ctrl"][:, entity.ctrl_indices]
                target[np.ix_(action.rows, local)] = values
                targets[name] = target
            else:
                state = entity.get_joint_state()
                for key, (local, values) in update.items():
                    state[key][np.ix_(action.rows, local)] = values
                entity.set_joint_state(**state)
        if targets:
            scene.set_controls(targets)


def _check_frame(scene, columns, expected, label):
    for key, actual in scene.sim.read(*expected).items():
        assert actual.dtype == np.float32 and np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected[key], err_msg=f"{label}: {key}", strict=True)
    for name, fields in columns.items():
        state = scene.get_entity(name).get_joint_state()
        for key in ("qpos", "qvel"):
            np.testing.assert_array_equal(state[key], expected[key][:, fields[key]],
                                          err_msg=f"{label}: {name}.{key}", strict=True)
    assert not scene.sim.flags()["flags"].any()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name", ["left", "right", "linkage"])
def test_named_subtree(reverse, name):
    model = batch_model(reverse)
    scene = Scene(model, 3)
    entity = scene.get_entity(name)
    assert entity.name == name
    assert scene.get_entity(name) is entity
    for key, indices in named_columns(model)[name].items():
        assert getattr(entity, key + "_indices") == tuple(indices)
    with pytest.raises(KeyError, match="finger"):
        scene.get_entity("finger")


@pytest.mark.parametrize("device,nenv,reverse", [
    ("reference", 1, False), ("reference", 3, True), ("reference", 129, False),
    pytest.param("sim", 5, True, marks=pytest.mark.simulator),
])
def test_batch_replay(device, nenv, reverse):
    model = batch_model(reverse)
    scene = Scene(model, nenv, device)
    columns = named_columns(model)
    for action, expected in reference_frames(model, nenv, batch_actions(nenv), device):
        _apply(scene, action)
        if action.steps and device == "sim":
            record = launcher.last_run()
            assert (record["device"], record["execution"], record["nstep"]) == ("sim", "simulator", action.steps)
            assert any(step["segment"] == "integrate_euler" and step["executed"] == "simulator"
                       for step in record["steps"])
        _check_frame(scene, columns, expected, action.label)


@pytest.mark.parametrize("coast", [0, 1])
def test_reset_action_timing(coast):
    model = batch_model()
    scene = Scene(model, 5)
    left = scene.get_entity("left")
    drive = model.actuator("hoist").id
    timestep = model.opt.timestep
    rows = [4, 1]
    old = np.arange(1, 6, dtype=np.float32)[:, None]
    scene.set_controls({"left": old, "right": -old})
    scene.step()
    np.testing.assert_array_equal(left.get_joint_state()["qvel"], old * timestep)
    scene.sim.reset(env_ids=rows)
    np.testing.assert_array_equal(scene.sim.read("ctrl", env_ids=rows)["ctrl"], 0)
    if coast:
        scene.step()
    target = old.copy()
    target[rows, 0] = [-2, -7]
    scene.set_controls({"left": target})
    np.testing.assert_array_equal(scene.sim.read("ctrl")["ctrl"][:, drive], target[:, 0])
    for values in left.get_joint_state().values():
        np.testing.assert_array_equal(values[rows], 0)
    scene.step()
    velocity = target[rows] * timestep
    state = left.get_joint_state()
    np.testing.assert_array_equal(state["qvel"][rows], velocity)
    np.testing.assert_array_equal(state["qpos"][rows], velocity * timestep)
    np.testing.assert_array_equal(scene.get_entity("right").get_joint_state()["qvel"][rows], 0)
