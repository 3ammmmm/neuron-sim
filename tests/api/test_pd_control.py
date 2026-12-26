"""Entity control helpers: actuator kinds, target to ctrl scaling, column selection and a held position target."""

import mujoco
import numpy as np
import pytest

from neuron_sim.errors import ControlError, ShapeError
from neuron_sim.sim import Sim

ARM = '<geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.5"/>'
MODEL = f"""
<mujoco>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="rig" pos="0 0 1">
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="b_pos" pos="0 0 0"><joint name="j_pos" axis="0 0 1"/>{ARM}</body>
      <body name="b_vel" pos="0 0.2 0"><joint name="j_vel" axis="0 0 1"/>{ARM}</body>
      <body name="b_mot" pos="0 0.4 0"><joint name="j_mot" axis="0 0 1"/>{ARM}</body>
      <body name="b_gen" pos="0 0.6 0"><joint name="j_gen" axis="0 0 1"/>{ARM}</body>
      <body name="b_oth" pos="0 0.8 0"><joint name="j_oth" axis="0 0 1"/>{ARM}</body>
      <body name="b_none" pos="0 1.0 0"><joint name="j_none" axis="0 0 1"/>{ARM}</body>
    </body>
    <body name="plain" pos="2 0 1">
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="plain_arm"><joint name="k1" axis="0 0 1"/>{ARM}</body>
    </body>
  </worldbody>
  <actuator>
    <position name="servo" joint="j_pos" kp="50" kv="5"/>
    <velocity name="damper" joint="j_vel" kv="3"/>
    <motor name="motor" joint="j_mot" gear="2"/>
    <general name="general_servo" joint="j_gen" gear="2" gaintype="fixed" gainprm="40"
             biastype="affine" biasprm="0 -40 -4"/>
    <general name="odd" joint="j_oth" gaintype="affine" gainprm="1 0.5 0" biastype="none"/>
    <motor name="plain_motor" joint="k1"/>
  </actuator>
</mujoco>
"""

DEVICES = ["cpu", pytest.param("simulator", marks=pytest.mark.simulator)]
FILL = 7.0


def _columns():
    """The ctrl column of every actuator, from MuJoCo's own tables."""
    model = mujoco.MjModel.from_xml_string(MODEL)
    columns = {}
    for name in ("servo", "damper", "motor", "general_servo", "odd", "plain_motor"):
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        assert model.actuator_ctrlnum[actuator] == 1
        columns[name] = int(model.actuator_ctrladr[actuator])
    return columns


def _filled(nenv=3, device="cpu"):
    """A simulation whose ctrl is FILL everywhere, so columns a helper must not touch are easy to see."""
    sim = Sim(MODEL, nenv=nenv, device=device)
    width = sim.read("ctrl")["ctrl"].shape[1]
    sim.write(ctrl=np.full((nenv, width), FILL, dtype=sim.dtype))
    return sim


def _expected(sim, changes, rows=None):
    ctrl = np.full(sim.read("ctrl")["ctrl"].shape, FILL)
    columns = _columns()
    for name, value in changes.items():
        if rows is None:
            ctrl[:, columns[name]] = value
        else:
            ctrl[rows, columns[name]] = value
    return ctrl


def test_control_kinds():
    sim = Sim(MODEL, nenv=1, device="cpu")
    rig = sim.entity("rig")
    assert rig.control_kinds() == {
        "j_pos": ("position",), "j_vel": ("velocity",), "j_mot": ("force",), "j_gen": ("position",),
        "j_oth": ("other",), "j_none": (),
    }
    assert rig.actuators == ("servo", "damper", "motor", "general_servo", "odd")
    assert sim.entity("plain").control_kinds() == {"k1": ("force",)}


@pytest.mark.parametrize("device", DEVICES)
def test_position_targets_write_gear_times_target_into_their_columns(device):
    sim = _filled(device=device)
    sim.entity("rig").control_dofs_position([0.3, -0.2])
    expected = _expected(sim, {"servo": 0.3, "general_servo": 2 * -0.2})
    np.testing.assert_allclose(sim.read("ctrl")["ctrl"], expected, rtol=1e-6, atol=0)


def test_position_targets_for_an_env_subset():
    sim = _filled()
    sim.entity("rig").control_dofs_position([[0.1, 0.25]], env_ids=[1])
    expected = _expected(sim, {"servo": 0.1, "general_servo": 0.5}, rows=1)
    np.testing.assert_allclose(sim.read("ctrl")["ctrl"], expected, rtol=1e-6, atol=0)


def test_position_targets_by_dof_name():
    sim = _filled()
    sim.entity("rig").control_dofs_position([[0.4], [0.5], [0.6]], dofs="j_gen")
    ctrl = sim.read("ctrl")["ctrl"]
    np.testing.assert_allclose(ctrl[:, _columns()["general_servo"]], [0.8, 1.0, 1.2], rtol=1e-6)
    np.testing.assert_array_equal(ctrl[:, _columns()["servo"]], FILL)


def test_velocity_and_force_scaling():
    sim = _filled()
    rig = sim.entity("rig")
    rig.control_dofs_velocity([0.5])
    rig.control_dofs_force([4.0])
    expected = _expected(sim, {"damper": 0.5, "motor": 4.0 / 2})
    np.testing.assert_allclose(sim.read("ctrl")["ctrl"], expected, rtol=1e-6, atol=0)
    rig.control_dofs_force(-3.0, dofs="j_mot", env_ids=[2])
    np.testing.assert_allclose(sim.read("ctrl")["ctrl"][2, _columns()["motor"]], -1.5, rtol=1e-6)


def test_a_target_without_env_axis_broadcasts():
    sim = _filled(nenv=4)
    sim.entity("rig").control_dofs_position(np.array([0.2, 0.1]))
    ctrl = sim.read("ctrl")["ctrl"]
    columns = _columns()
    np.testing.assert_allclose(ctrl[:, columns["servo"]], np.full(4, 0.2), rtol=1e-6)
    np.testing.assert_allclose(ctrl[:, columns["general_servo"]], np.full(4, 0.2), rtol=1e-6)


def test_force_applies_the_requested_joint_force():
    sim = Sim(MODEL, nenv=2, device="cpu", dtype=np.float64)
    rig = sim.entity("rig")
    rig.control_dofs_force([4.0])
    sim.step()
    np.testing.assert_allclose(rig.get_dofs_force("j_mot"), [[4.0], [4.0]], rtol=1e-9)


def test_raw_control_round_trip():
    sim = _filled(nenv=2)
    rig = sim.entity("rig")
    rig.control(np.arange(5.0))
    np.testing.assert_array_equal(rig.get_ctrl(), np.tile(np.arange(5.0), (2, 1)))
    ctrl = sim.read("ctrl")["ctrl"]
    np.testing.assert_array_equal(ctrl[:, _columns()["plain_motor"]], FILL)


def test_a_dof_without_that_kind_lists_its_kinds():
    rig = _filled().entity("rig")
    with pytest.raises(ControlError) as raised:
        rig.control_dofs_velocity([1.0, 1.0, 1.0], dofs=["j_pos", "j_oth", "j_none"])
    message = str(raised.value)
    assert "'j_pos' has position" in message
    assert "'j_oth' has other" in message
    assert "'j_none' has no actuator" in message
    with pytest.raises(ControlError, match="'j_vel' has velocity"):
        rig.control_dofs_position([0.0], dofs="j_vel")


def test_an_entity_without_position_actuators_gets_a_hint():
    plain = _filled().entity("plain")
    with pytest.raises(ControlError, match=r"no position actuators; add it with Scene\.add_robot\(\.\.\., kp=\.\.\.\)"):
        plain.control_dofs_position([0.1])
    with pytest.raises(ValueError):  # ControlError is a ValueError
        plain.control_dofs_velocity([0.1])


def test_a_bad_shape_raises_shape_error():
    rig = _filled(nenv=3).entity("rig")
    with pytest.raises(ShapeError, match=r"target must have shape \(3, 2\) or \(2,\), got \(3,\)"):
        rig.control_dofs_position(np.zeros(3))
    with pytest.raises(ShapeError):
        rig.control_dofs_position(np.zeros((4, 2)))
    with pytest.raises(ShapeError, match="force"):
        rig.control_dofs_force(np.zeros(2))


def test_holding_a_position_target():
    sim = Sim(MODEL, nenv=2, device="cpu")
    rig = sim.entity("rig")
    rig.control_dofs_position([0.5, -0.3])
    sim.step(2000)
    position = rig.get_dofs_position(["j_pos", "j_gen"])
    np.testing.assert_allclose(position, np.tile([0.5, -0.3], (2, 1)), rtol=0, atol=1e-2)
