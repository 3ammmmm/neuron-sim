import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.tendons.tendon_path_pair_write import tendon_path_pair_write
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice

MODEL = """
<mujoco><worldbody>
  <site name="start" pos="-2 .1 0"/><site name="left" pos="-1 .1 0"/><site name="right" pos="1 .1 0"/>
  <body><joint type="slide" axis="0 1 0"/><geom name="ball" size=".4"/></body>
  <geom name="guide" pos="0 0 2" size=".3"/>
  <site name="upper_left" pos="-1 .1 2"/><site name="upper_right" pos="1 .1 2"/>
</worldbody><tendon>
  <spatial><site site="start"/><site site="left"/><geom geom="ball"/><site site="right"/></spatial>
  <spatial><site site="upper_left"/><geom geom="guide"/><site site="upper_right"/></spatial>
</tendon></mujoco>
"""


def _frames(model, offsets):
    frames = []
    for offset in offsets:
        frame = mujoco.MjData(model)
        frame.qpos[0] = offset
        mujoco.mj_forward(model, frame)
        frames.append(frame)
    return frames


def _inputs(frames, dtype):
    adr = np.stack([frame.ten_wrapadr for frame in frames])
    num = np.stack([frame.ten_wrapnum for frame in frames])
    obj = np.full((*num.shape, num.max()), -99, dtype=frames[0].wrap_obj.dtype)
    xpos = np.full((*obj.shape, 3), np.nan, dtype=dtype)
    for env, frame in enumerate(frames):
        for tendon, start in enumerate(frame.ten_wrapadr):
            count = frame.ten_wrapnum[tendon]
            obj[env, tendon, :count] = frame.wrap_obj.ravel()[start:start + count]
            xpos[env, tendon, :count] = frame.wrap_xpos.reshape(-1, 3)[start:start + count]
    return adr, num, obj, xpos


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("perturb", [False, True], ids=["rebuild", "one_point"])
def test_write_current_paths(dtype, perturb):
    model = mujoco.MjModel.from_xml_string(MODEL)
    wrap_obj = np.full((3, model.nwrap, 2), -77, dtype=np.int32)
    wrap_xpos = np.full((3, model.nwrap, 6), -77, dtype=dtype)
    for offsets in [(0, 1, -.125), (1, -.125, 0)]:
        frames = _frames(model, offsets)
        adr, num, obj, xpos = _inputs(frames, dtype)
        assert set(adr[:, 1]) == {3, 5}
        if perturb:
            xpos[1, 0, 1, 2] += 1

        old_obj, old_xpos = wrap_obj.copy(), wrap_xpos.copy()
        tendon_path_pair_write(adr, num, obj, xpos, wrap_obj, wrap_xpos)
        for env, frame in enumerate(frames):
            for tendon, start in enumerate(frame.ten_wrapadr):
                count = frame.ten_wrapnum[tendon]
                rows, slots = np.divmod(start + np.arange(count), 2)
                ref_obj = frame.wrap_obj[rows, slots]
                ref_xpos = frame.wrap_xpos[rows[:, None], slots[:, None] * 3 + np.arange(3)].astype(dtype)
                if perturb and (env, tendon) == (1, 0):
                    ref_xpos[1, 2] += 1
                ids, positions = tendon_path_slice(adr, num, wrap_obj, wrap_xpos, env, tendon)
                np.testing.assert_array_equal(ids, ref_obj, strict=True)
                bits = np.uint32 if dtype == np.float32 else np.uint64
                np.testing.assert_array_equal(positions.view(bits), ref_xpos.view(bits), strict=True)

            stop = frame.ten_wrapadr[-1] + frame.ten_wrapnum[-1]
            np.testing.assert_array_equal(wrap_obj[env].ravel()[stop:], old_obj[env].ravel()[stop:])
            np.testing.assert_array_equal(wrap_xpos[env].ravel()[3 * stop:], old_xpos[env].ravel()[3 * stop:])


def test_empty_segment_and_last_slot():
    adr, num = np.array([[0, 3]]), np.array([[0, 1]])
    obj = np.array([[[11], [23]]])
    xpos = np.arange(6).reshape(1, 2, 1, 3).astype(np.float32)
    wrap_obj, wrap_xpos = np.full((1, 2, 2), -1), np.zeros((1, 2, 6), np.float32)
    tendon_path_pair_write(adr, num, obj, xpos, wrap_obj, wrap_xpos)
    np.testing.assert_array_equal(wrap_obj.ravel(), [-1, -1, -1, 23])
    np.testing.assert_array_equal(wrap_xpos.ravel(), [0] * 9 + [3, 4, 5])
