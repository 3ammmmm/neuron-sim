"""Compare retained engine pose frames to independently staged MuJoCo C states.
"""

from dataclasses import fields, replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.render.export.render_pose import export_render_pose

CAMERAS = {
    "wide": '<camera name="wide" pos=".3 .2 .6" quat=".8 .1 -.3 .2" resolution="8 6"/>',
    "near": '<camera name="near" pos="-.4 .1 .2" quat=".7 -.2 .3 .1" resolution="8 6"/>',
}
ORDER = tuple(CAMERAS)
SEGMENTS = {"kinematics": ("xpos", "xmat", "geom_xpos", "geom_xmat"), "camlight": ("cam_xpos", "cam_xmat")}


def scene(order):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <geom size=".05"/>
      <body name="base" pos=".1 .3 .7" quat=".9 .3 .2 .1">
        <joint axis="1 -2 3" pos=".1 .2 -.1"/>
        <geom name="hub" size=".2" pos=".2 .1 .1" quat=".7 .2 .1 -.1"/>
        <body name="arm" pos=".3 -.1 .2" quat=".8 .1 -.1 .2">
          <joint type="slide" axis="2 3 1"/>
          <geom name="tip" type="box" size=".1 .2 .3" pos=".2 .3 .1" quat=".9 .1 -.2 .3"/>
          {''.join(CAMERAS[name] for name in order)}
        </body>
      </body>
    </worldbody></mujoco>""")


def inputs(dtype, nenv, order):
    model = loader.put_model(scene(order)).cast(dtype)
    data = loader.make_data(model, nenv, dtype=dtype)
    data.qpos[:] = np.random.default_rng(1901).uniform(-.8, .8, data.qpos.shape)
    return model, data


def engine_frame(model, data):
    for segment in ("kinematics", "com_pos", "camlight"):
        data = launcher.run_segment(model, data, segment, device="reference")
    return data


def reference(qpos, order):
    model = scene(ORDER if order else ())
    for name in ("body_pos", "body_quat", "body_ipos", "body_iquat", "jnt_axis", "jnt_pos", "qpos0",
                 "geom_pos", "geom_quat", "cam_pos", "cam_quat"):
        values = getattr(model, name)
        values[:] = values.astype(qpos.dtype)
    camera_ids = [model.camera(name).id for name in order]
    state = mujoco.MjData(model)
    expected = {name: [] for names in SEGMENTS.values() for name in names}
    for row in qpos:
        state.qpos[:] = row
        mujoco.mj_kinematics(model, state)
        mujoco.mj_comPos(model, state)
        mujoco.mj_camlight(model, state)
        for name, rows in expected.items():
            values = getattr(state, name)
            if name.startswith("cam_"):
                values = values[camera_ids]
            if name.endswith("xmat"):
                values = values.reshape(len(values), 3, 3)
            rows.append(values.copy())
    return {name: np.stack(rows) for name, rows in expected.items()}


def check(frame, expected, order, dtype):
    assert frame.body_names == ("world", "base", "arm")
    assert frame.geom_names == ("", "hub", "tip")
    assert frame.cam_names == order
    for segment, names in SEGMENTS.items():
        testing.assert_fields(vars(frame), {name: expected[name] for name in names}, segment, dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("order", [ORDER, ORDER[::-1], ()], ids=["forward", "reverse", "empty"])
def test_world_poses(dtype, nenv, order):
    model, data = inputs(dtype, nenv, order)
    expected = reference(data.qpos, order)
    current = engine_frame(model, data)
    before = {field.name: value.copy() for field in fields(current)
              if isinstance(value := getattr(current, field.name), np.ndarray)}
    frame = export_render_pose(model, current)
    for name, original in before.items():
        np.testing.assert_array_equal(getattr(current, name), original, err_msg=name)
    for name in expected:
        actual = getattr(frame, name)
        np.testing.assert_array_equal(actual, before[name])
        assert not np.shares_memory(actual, getattr(current, name))
    check(frame, expected, order, dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_receiver_retains_previous_frame(dtype):
    order = ORDER[::-1]
    model, data = inputs(dtype, 129, order)
    current = engine_frame(model, data)
    first = reference(data.qpos, order)
    received = []
    received.append(export_render_pose(model, current))
    data.qpos[-1] += (.7, -.4)
    updated = engine_frame(model, data)
    second = reference(data.qpos, order)
    for name in first:
        getattr(current, name)[:] = getattr(updated, name)
    received.append(export_render_pose(model, current))
    check(received[0], first, order, dtype)
    check(received[1], second, order, dtype)
    for name in first:
        previous, latest = (getattr(frame, name) for frame in received)
        np.testing.assert_array_equal(previous[:-1], latest[:-1])
        assert not np.array_equal(previous[-1], latest[-1])


def test_reject_corrupt_frames():
    model, data = inputs(np.float32, 129, ORDER)
    expected = reference(data.qpos, ORDER)
    frame = export_render_pose(model, engine_frame(model, data))
    check(frame, expected, ORDER, data.dtype)
    copied = {name: getattr(frame, name).copy() for name in expected}
    for values in copied.values():
        values[-1] = values[0]
    for wrong in (
        replace(frame, xmat=frame.xmat.swapaxes(-1, -2)),
        replace(frame, cam_xpos=frame.cam_xpos[:, ::-1], cam_xmat=frame.cam_xmat[:, ::-1]),
        replace(frame, **copied),
    ):
        with pytest.raises(AssertionError):
            check(wrong, expected, ORDER, data.dtype)
