"""C replay adapted from MuJoCo 4.1.0 src/engine/engine_core_smooth.c (mj_tendon, mj_rnePostConstraint)."""

import copy

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing


@pytest.fixture(params=["sphere", "cylinder"])
def model(request):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body name="anchor" pos="-2 -.375 0"><freejoint/><geom size=".1"/>
        <site name="start" pos=".5 .375 0"/></body>
      <body><joint name="offset" type="slide" axis="0 1 0"/>
        <geom name="guide" type="{request.param}" size=".5 1"/><site name="side" pos="0 1 0"/></body>
      <site name="end" pos="1.5 0 0"/>
    </worldbody><tendon><spatial name="cable"><site site="start"/>
      <geom geom="guide" sidesite="side"/><site site="end"/></spatial></tendon>
    <actuator><motor tendon="cable"/></actuator></mujoco>""")


def _frame(model, offset):
    data = mujoco.MjData(model)
    data.joint("offset").qpos[:] = offset
    data.ctrl[:] = -300
    mujoco.mj_forward(model, data)
    assert data.ncon == data.nefc == 0
    np.testing.assert_array_equal(data.actuator_force, [-300])
    return data


def _path(data):
    start = data.ten_wrapadr.item()
    return slice(start, start + data.ten_wrapnum.item())


def _points(data):
    return data.wrap_xpos.reshape(-1, 3)[_path(data)]


def test_rebuild_wrap_snapshots(model):
    old, new = (_frame(model, offset) for offset in (-.2, .5))
    geom = model.geom("guide").id
    for frame in (old, new):
        rebuilt = _frame(model, frame.joint("offset").qpos.item())
        for field in ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos"):
            np.testing.assert_array_equal(getattr(rebuilt, field), getattr(frame, field))
        np.testing.assert_array_equal(frame.wrap_obj.ravel()[_path(frame)], [-1, geom, geom, -1])
    np.testing.assert_array_equal(old.ten_wrapadr, new.ten_wrapadr)
    np.testing.assert_array_equal(old.ten_wrapnum, new.ten_wrapnum)
    np.testing.assert_array_equal(_points(old)[[0, -1]], _points(new)[[0, -1]])
    assert np.all(np.any(_points(old)[1:3] != _points(new)[1:3], axis=1))


def _compare(actual, expected, dtype):
    testing.assert_fields({"cfrc_ext": actual.astype(dtype)}, {"cfrc_ext": expected},
                          "rne_postconstraint", dtype=dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_replay_wrap_points(model, dtype):
    old, new = (_frame(model, offset) for offset in (-.2, .5))
    reference, = testing.staged(model, [new], "mj_rnePostConstraint")
    replay = copy.copy(new)
    _points(replay)[:] = _points(old)
    mujoco.mj_rnePostConstraint(model, replay)
    body = model.body("anchor").id
    for index in (np.s_[:], np.s_[body, 2]):
        with pytest.raises(AssertionError, match="cfrc_ext:"):
            _compare(replay.cfrc_ext[index], reference.cfrc_ext[index], dtype)
    _points(replay)[:] = _points(new)
    mujoco.mj_rnePostConstraint(model, replay)
    _compare(replay.cfrc_ext, reference.cfrc_ext, dtype)
