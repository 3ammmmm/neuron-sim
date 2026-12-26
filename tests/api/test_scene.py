from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.envs.scene import Scene
from neuron_sim.runtime import launcher
from tests.support import fixtures as testing
from neuron_sim.sim import Sim

ARM = """
<body name="arm">
  <joint type="ball" name="wrist"/>
  <geom type="sphere" size=".2" mass="2"/>
  <body name="tip" pos="0 0 .4">
    <joint name="bend" axis="0 1 0"/>
    <geom type="sphere" size=".1" mass="1"/>
  </body>
</body>"""
RAIL = """
<body name="rail" pos="2 0 0">
  <joint type="slide" name="travel" axis="1 0 0"/>
  <geom type="sphere" size=".1" mass="1"/>
</body>"""


def _model(reverse=False):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option integrator="Euler"><flag constraint="disable"/></option>
      <worldbody>{RAIL + ARM if reverse else ARM + RAIL}</worldbody>
      <actuator>
        <motor name="elbow" joint="bend"/>
        <motor name="drive" joint="travel"/>
        <motor name="rotate" joint="wrist" gear="0 0 1 0 0 0"/>
      </actuator>
    </mujoco>""")


def _indices(model):
    wrist, bend, travel = (model.joint(name) for name in ("wrist", "bend", "travel"))
    return {
        "arm": {
            "qpos": [*range(wrist.qposadr[0], wrist.qposadr[0] + 4), bend.qposadr[0]],
            "qvel": [*range(wrist.dofadr[0], wrist.dofadr[0] + 3), bend.dofadr[0]],
            "ctrl": [model.actuator("elbow").id, model.actuator("rotate").id],
        },
        "rail": {"qpos": [travel.qposadr[0]], "qvel": [travel.dofadr[0]], "ctrl": [model.actuator("drive").id]},
    }


def _check_entity(entity, full, indices):
    expected = {field: full[field][:, indices[field]] for field in ("qpos", "qvel")}
    testing.assert_fields(entity.get_joint_state(), expected, "step_smooth", dtype=np.float32)


def _check_scene(scene, direct, indices):
    full = direct.read("qpos", "qvel", "time", "ctrl")
    actual = scene.sim.read(*full)
    np.testing.assert_array_equal(actual.pop("ctrl"), full.pop("ctrl"))
    testing.assert_fields(actual, full, "step_smooth", dtype=np.float32)
    for name, columns in indices.items():
        _check_entity(scene.get_entity(name), full, columns)


def _check_kernels():
    record = launcher.last_run()
    assert (record["device"], record["execution"], record["nstep"]) == ("sim", "simulator", 1)
    kernels = []
    for step in record["steps"]:
        if step["segment"] in ("qacc <- qacc_smooth", "qfrc_constraint"):
            assert step["execution"] == "host"
        else:
            assert step["execution"] == step["executed"] == "simulator"
            assert step["kernel"] == step["kernel_module"] == ops.label(step["segment"], "kernel")
            kernels.append(step["segment"])
    assert "integrate_euler" in kernels and len(kernels) > 1


@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("reverse", [False, True])
def test_scene_step(device, nenv, reverse):
    model = _model(reverse)
    scene = Scene(model, nenv, device)
    direct = Sim(model, nenv, device)
    indices = _indices(model)
    rows = np.arange(nenv, dtype=np.float32)[:, None] / nenv
    inputs = {
        "arm": {
            "qpos": np.column_stack((np.tile([.8, 0, .6, 0], (nenv, 1)), .3 + rows)),
            "qvel": rows + [.2, -.4, .7, -.9],
            "ctrl": rows + [.55, -.65],
        },
        "rail": {"qpos": -.8 - rows, "qvel": .9 + rows, "ctrl": -.35 - rows},
    }
    full = direct.read("qpos", "qvel", "ctrl")
    for name, fields in inputs.items():
        scene.get_entity(name).set_joint_state(fields["qpos"], fields["qvel"])
        for field, values in fields.items():
            full[field][:, indices[name][field]] = values
    scene.set_controls({name: fields["ctrl"] for name, fields in inputs.items()})
    direct.write(**full)
    _check_scene(scene, direct, indices)

    changed = inputs["rail"]["ctrl"].copy()
    changed[-1] = 3.5
    scene.set_controls({"rail": changed})
    full["ctrl"][-1, indices["rail"]["ctrl"]] = changed[-1]
    direct.write(env_ids=[nenv - 1], ctrl=full["ctrl"][-1:])
    _check_scene(scene, direct, indices)
    scene.step()
    if device == "sim":
        _check_kernels()
    direct.step()
    _check_scene(scene, direct, indices)
    reference = mujoco.MjData(model)
    expected = {field: [] for field in ("qpos", "qvel", "time")}
    for env in range(nenv):
        mujoco.mj_resetData(model, reference)
        for field, batch in full.items():
            getattr(reference, field)[:] = batch[env]
        mujoco.mj_step(model, reference)
        for field in expected:
            expected[field].append(np.copy(getattr(reference, field)))
    testing.assert_fields(scene.sim.read(*expected), expected, "step_smooth", dtype=np.float32)
    assert not scene.sim.flags()["flags"].any()
    assert np.all(scene.sim.read("time")["time"] > 0)


@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_last_environment_isolated(device, nenv):
    model = _model()
    scene = Scene(model, nenv, device)
    baseline = Sim(model, nenv, device)
    drive = np.zeros((nenv, 1), dtype=np.float32)
    drive[-1] = 100
    scene.set_controls({"rail": drive})
    scene.step()
    baseline.step()
    fields = ("qpos", "qvel")
    others = np.arange(nenv - 1)
    testing.assert_fields(scene.sim.read(*fields, env_ids=others), baseline.read(*fields, env_ids=others),
                          "step_smooth", dtype=np.float32)
    _check_entity(scene.get_entity("arm"), baseline.read(*fields), _indices(model)["arm"])
    velocity = drive * model.opt.timestep
    expected = {"qvel": velocity, "qpos": velocity * model.opt.timestep}
    testing.assert_fields(scene.get_entity("rail").get_joint_state(), expected, "step_smooth", dtype=np.float32)


@pytest.mark.parametrize("device", ["reference", pytest.param("sim", marks=pytest.mark.simulator)])
@pytest.mark.parametrize("name,shape,error", [
    ("missing", (7, 1), KeyError), ("rail", (6, 1), ValueError),
    ("rail", (7, 2), ValueError), ("rail", (7,), ValueError),
])
def test_atomic_controls(device, name, shape, error):
    scene = Scene(_model(), 7, device)
    scene.set_controls({"arm": np.ones((7, 2)), "rail": -np.ones((7, 1))})
    before = scene.sim.read("ctrl")["ctrl"]
    with pytest.raises(error, match=name):
        scene.set_controls({"arm": np.zeros((7, 2)), name: np.zeros(shape)})
    np.testing.assert_array_equal(scene.sim.read("ctrl")["ctrl"], before)


def test_atomic_state():
    scene = Scene(_model(), 7)
    before = scene.sim.read("qpos", "qvel")
    with pytest.raises(ValueError, match="qvel"):
        scene.get_entity("arm").set_joint_state(np.ones((7, 5)), np.ones((7, 5)))
    testing.assert_fields(scene.sim.read(*before), before, "step_smooth", dtype=np.float32)


def test_misindexed_copy_is_detected():
    model = _model()
    scene = Scene(model)
    scene.sim.write(qvel=np.arange(model.nv, dtype=np.float32)[None, :])
    rail = scene.get_entity("rail")
    full = scene.sim.read("qpos", "qvel")
    columns = _indices(model)["rail"]
    _check_entity(rail, full, columns)
    with pytest.raises(AssertionError, match="qvel"):
        _check_entity(replace(rail, qvel_indices=(0,)), full, columns)
