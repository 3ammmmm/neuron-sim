"""Compare local straight paths with the effective records from mj_tendon."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon_site_path import tendon_site_path


def _model():
    return mujoco.MjModel.from_xml_string("""
    <mujoco><worldbody><body><joint name="base" type="slide" axis="1 0 0"/>
      <geom name="guide" size=".1"/><site name="end" pos="1 .2 .1"/>
      <site name="start" pos="-1 -.2 -.1"/>
      <body><joint type="slide" axis="0 1 0"/><geom size=".1"/><site name="mid" pos="0 .4 .3"/></body>
    </body></worldbody><tendon>
      <spatial><site site="end"/><site site="start"/></spatial>
      <fixed><joint joint="base" coef="1"/></fixed>
      <spatial><site site="end"/><geom geom="guide"/><site site="start"/></spatial>
      <spatial><site site="start"/><site site="mid"/><site site="end"/></spatial>
      <spatial><site site="start"/><site site="mid"/><pulley divisor="2"/><site site="mid"/><site site="end"/></spatial>
    </tendon></mujoco>""")


def _frame(mjm, pose, dtype):
    source = mujoco.MjData(mjm)
    source.qpos[:] = pose
    mujoco.mj_kinematics(mjm, source)
    mujoco.mj_comPos(mjm, source)
    source.site_xpos[:] = source.site_xpos.astype(dtype)
    mujoco.mj_tendon(mjm, source)
    return source


def _check_frames(dtype, frames):
    mjm = _model()
    model = loader.put_model(mjm)
    previous = None
    positions = []
    for poses in frames:
        sources = [_frame(mjm, pose, dtype) for pose in poses]
        data = loader.put_data(mjm, sources, model, dtype)
        stale = {name: (getattr(previous, name).copy() if previous is not None else
                        np.full_like(getattr(data, name), -77))
                 for name in ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos")}
        obj, xpos, counts = tendon_site_path(model, data.replace(**stale))
        assert obj.shape[:2] == counts.shape == (len(poses), mjm.ntendon)
        assert xpos.shape == (*obj.shape, 3)
        assert obj.dtype == counts.dtype == np.int32
        np.testing.assert_array_equal(counts[:, [1, 2, 4]], 0)
        for env, source in enumerate(sources):
            for tendon in (0, 3):
                start = source.ten_wrapadr[tendon]
                num = source.ten_wrapnum[tendon]
                span = slice(start, start + num)
                testing.assert_fields(
                    {"ten_wrapnum": counts[env, tendon], "wrap_obj": obj[env, tendon, :num],
                     "wrap_xpos": xpos[env, tendon, :num]},
                    {"ten_wrapnum": num, "wrap_obj": source.wrap_obj.reshape(-1)[span],
                     "wrap_xpos": source.wrap_xpos.reshape(-1, 3)[span]}, "tendon", dtype=dtype)
        positions.append(xpos[:, 3, :3].copy())
        previous = data
    return positions


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 2])
def test_only_middle_moves(dtype, nenv):
    poses = [(.37, -.12), (-.62, .49)][:nenv]
    first, second = _check_frames(dtype, [poses, [(base, mid + .63) for base, mid in poses]])
    np.testing.assert_array_equal(second[:, [0, 2]], first[:, [0, 2]])
    assert np.all(second[:, 1, 1] != first[:, 1, 1])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_swap_poses(dtype):
    poses = [(1.23, -.42), (-.65, .71)]
    first, second = _check_frames(dtype, [poses, poses[::-1]])
    np.testing.assert_array_equal(second, first[::-1])
