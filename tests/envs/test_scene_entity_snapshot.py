"""Compare local state with named global addresses and published batch views."""

import mujoco
import numpy as np
import pytest

from neuron_sim.envs.scene import Scene
from neuron_sim.envs.scene_entity_snapshot import scene_entity_snapshot
from neuron_sim.runtime.loader import put_model
from neuron_sim.io.state.batch_view_step.static import BINDING
from neuron_sim.io.state.batch_view_step.reference import batch_view_step
from neuron_sim.types import make_data_class
from tests.support.cases.scene_batch_scenarios import batch_model, named_columns

FIELDS = ("qpos", "qvel", "xpos", "xquat", "cvel")
JOINTS = {"base": ("float", "bend"), "arm": ("ball",), "rail": ("travel",), "stand": ()}
BODIES = {"base": ("base", "tip"), "arm": ("arm",), "rail": ("rail",), "stand": ("stand",)}
WIDTHS = {"float": (7, 6), "ball": (4, 3), "bend": (1, 1), "travel": (1, 1)}


def _scene(nenv, reverse=False, device="reference"):
    roots = [
        """<body name="base"><freejoint name="float"/><geom size=".3"/>
             <body name="tip" pos="0 0 1"><joint name="bend"/><geom size=".1"/></body></body>""",
        '<body name="arm" pos="3 0 0"><joint type="ball" name="ball"/><geom size=".2"/></body>',
        '<body name="rail" pos="6 0 0"><joint type="slide" name="travel"/><geom size=".1"/></body>',
        '<body name="stand" pos="9 0 0"><geom size=".1"/></body>',
    ]
    if reverse:
        roots.reverse()
    model = mujoco.MjModel.from_xml_string(f"""<mujoco>
        <option gravity="0 0 0"><flag constraint="disable"/></option>
        <worldbody>{''.join(roots)}</worldbody></mujoco>""")
    scene = Scene(model, nenv, device)
    rows = np.arange(nenv, dtype=np.float32)[:, None] / 128
    qpos = np.tile(model.qpos0.astype(np.float32), (nenv, 1))
    start = model.joint("float").qposadr[0]
    qpos[:, start:start + 3] = rows + [.25, -.5, .75]
    qpos[:, start + 3:start + 7] = [.8, 0, .6, 0]
    start = model.joint("ball").qposadr[0]
    qpos[:, start:start + 4] = [.6, .8, 0, 0]
    qpos[:, model.joint("bend").qposadr] = rows - .25
    qpos[:, model.joint("travel").qposadr] = rows + 2
    scene.sim.write(qpos=qpos, qvel=rows + np.arange(1, model.nv + 1, dtype=np.float32) / 16)
    scene.sim.forward()
    return model, scene


def _expected(model, full, name, rows):
    joints = JOINTS[name]
    bodies = [model.body(body).id for body in BODIES[name]]
    result = {key: full[key][rows][:, bodies] for key in FIELDS[2:]}
    for index, key in enumerate(FIELDS[:2]):
        columns = []
        for joint in joints:
            info = model.joint(joint)
            start = (info.qposadr, info.dofadr)[index][0]
            columns.extend(range(start, start + WIDTHS[joint][index]))
        result[key] = full[key][rows][:, columns]
    return result


def _check(actual, expected):
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert np.isfinite(actual[key]).all()
        np.testing.assert_array_equal(actual[key], value, strict=True, err_msg=key)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("nenv,ids", [(1, None), (7, []), (7, [5, 1, 5]), (129, None), (129, [128, 0, 127, 128])])
def test_mixed_view(reverse, nenv, ids):
    model, scene = _scene(nenv, reverse)
    full = scene.sim.read(*BINDING.reads)
    data = make_data_class(BINDING.reads)(nenv, np.float32, **full)
    snapshot = batch_view_step(put_model(model), data, nenv=nenv, frame=np.ones(nenv, int), ready=np.ones(nenv, bool))
    rows = np.arange(nenv) if ids is None else np.asarray(ids, dtype=int)
    names = ("rail", "base", "stand", "arm", "base")
    entities = [scene.get_entity(name) for name in names]
    states = scene_entity_snapshot(scene, entities, env_ids=ids)
    for name, state in zip(names, states, strict=True):
        expected = _expected(model, full, name, rows)
        _check(state, expected)
        view = snapshot.read(env_ids=ids, joint_ids=[model.joint(joint).id for joint in JOINTS[name]],
                             body_ids=[model.body(body).id for body in BODIES[name]], slot_ids=[])
        assert view["ready"].all()
        for key in FIELDS[:2]:
            packed = view[key][view[key + "_valid"]].reshape(expected[key].shape)
            np.testing.assert_array_equal(state[key], packed, strict=True)
        for key in FIELDS[2:]:
            np.testing.assert_array_equal(state[key], view[key], strict=True)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
def test_existing_scene(reverse, device):
    model = batch_model(reverse)
    scene = Scene(model, 3, device)
    scene.sim.write(qvel=np.arange(3 * model.nv, dtype=np.float32).reshape(3, -1) / 32)
    scene.step()
    full = scene.sim.read(*FIELDS)
    entities = [scene.get_entity(name) for name in ("right", "linkage", "left")]
    states = scene_entity_snapshot(scene, entities)
    for entity, state in zip(entities, states, strict=True):
        columns = named_columns(model)[entity.name]
        expected = {key: full[key][:, columns[key]] for key in FIELDS[:2]}
        _check(entity.get_joint_state(), expected)
        bodies = [model.body(entity.name).id]
        if entity.name == "linkage":
            bodies.append(model.body("finger").id)
        _check(state, {**expected, **{key: full[key][:, bodies] for key in FIELDS[2:]}})


def test_single_completed_read(monkeypatch):
    model, scene = _scene(7)
    read = scene.sim.read
    before = read(*FIELDS)
    rows = [6, 0, 3]
    calls = []

    def change_frame(*fields, env_ids=None):
        calls.append(fields)
        np.testing.assert_array_equal(env_ids, rows)
        result = read(*fields, env_ids=env_ids)
        scene.sim.reset(env_ids=rows)
        return result

    def unexpected(*args, **kwargs):
        pytest.fail("snapshot must not advance or refresh the scene")

    monkeypatch.setattr(scene.sim, "read", change_frame)
    monkeypatch.setattr(scene.sim, "step", unexpected)
    monkeypatch.setattr(scene.sim, "forward", unexpected)
    names = ("base", "arm", "base", "rail")
    states = scene_entity_snapshot(scene, (scene.get_entity(name) for name in names), env_ids=rows)
    assert len(calls) == 1 and set(calls[0]) == set(FIELDS)
    for name, state in zip(names, states, strict=True):
        _check(state, _expected(model, before, name, rows))


def test_detached_references_and_history():
    model, scene = _scene(7)
    before = scene.sim.read(*FIELDS)
    base = scene.get_entity("base")
    rows = [4, 4, 1]
    first, arm, again = scene_entity_snapshot(scene, [base, scene.get_entity("arm"), base], env_ids=rows)
    for key in FIELDS:
        first[key][0] = -99
        np.testing.assert_array_equal(first[key][1], again[key][0], strict=True)
    _check(scene.sim.read(*FIELDS), before)
    scene.step()
    scene.sim.reset(env_ids=[4])
    _check(again, _expected(model, before, "base", rows))
    _check(arm, _expected(model, before, "arm", rows))
    current, = scene_entity_snapshot(scene, [base], env_ids=rows)
    _check(current, _expected(model, scene.sim.read(*FIELDS), "base", rows))


@pytest.mark.parametrize("ids,error", [([-1], IndexError), ([3], IndexError), ([[0]], TypeError), ([.5], TypeError)])
def test_invalid_selection(ids, error):
    scene = Scene(batch_model(), 3)
    with pytest.raises(error):
        scene_entity_snapshot(scene, [scene.get_entity("left")], env_ids=ids)


def test_foreign_entity():
    scene = Scene(batch_model())
    other = Scene(batch_model(True))
    with pytest.raises(ValueError):
        scene_entity_snapshot(scene, [scene.get_entity("left"), other.get_entity("left")])


def test_empty_requests():
    scene = Scene(batch_model(), 0)
    assert scene_entity_snapshot(scene, []) == ()
    state, = scene_entity_snapshot(scene, [scene.get_entity("linkage")])
    assert [state[key].shape for key in FIELDS] == [(0, 5), (0, 4), (0, 2, 3), (0, 2, 4), (0, 2, 6)]
