import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice

MODEL = """
<mujoco>
  <worldbody>
    <site name="left" pos="-1 0.1 0.2"/><site name="right" pos="1 0.1 0.2"/>
    <site name="top" pos="0 1 0.5"/>
    <body pos="0 0 0.2"><joint name="slide" type="slide" axis="0 1 0"/>
      <geom name="ball" type="sphere" size="0.3"/>
    </body>
  </worldbody>
  <tendon>
    <spatial><site site="top"/><site site="left"/><site site="right"/></spatial>
    <spatial><site site="left"/><geom geom="ball"/><site site="right"/></spatial>
    <spatial><site site="right"/><site site="top"/><pulley divisor="2"/>
      <site site="left"/><site site="top"/></spatial>
    <fixed><joint joint="slide" coef="1"/></fixed>
  </tendon>
</mujoco>
"""


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 3])
@pytest.mark.parametrize("tendon", [0, 1, 2, 3], ids=["sites", "sphere", "pulley", "fixed"])
def test_recorded_path(tendon, nenv, dtype):
    model = mujoco.MjModel.from_xml_string(MODEL)
    sources = []
    for offset in (0, 1, -0.08)[:nenv]:
        source = mujoco.MjData(model)
        source.qpos[0] = dtype(offset)
        mujoco.mj_forward(model, source)
        sources.append(source)

    ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos = (
        np.stack([getattr(source, field) for source in sources])
        for field in ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos"))
    wrap_xpos = wrap_xpos.astype(dtype)
    np.testing.assert_array_equal(ten_wrapnum[:, 1], [4, 2, 4][:nenv])
    np.testing.assert_array_equal(ten_wrapadr[:, 2], [7, 5, 7][:nenv])

    for env, source in enumerate(sources):
        count = source.ten_wrapnum[tendon]
        expected_obj = np.empty(count, dtype=source.wrap_obj.dtype)
        expected_xpos = np.empty((count, 3), dtype=dtype)
        for point in range(count):
            row, slot = divmod(source.ten_wrapadr[tendon] + point, 2)
            expected_obj[point] = source.wrap_obj[row, slot]
            expected_xpos[point] = source.wrap_xpos[row, 3 * slot:3 * slot + 3]

        obj, xpos = tendon_path_slice(ten_wrapadr, ten_wrapnum, wrap_obj, wrap_xpos, env, tendon)
        np.testing.assert_array_equal(obj, expected_obj, strict=True)
        np.testing.assert_array_equal(xpos, expected_xpos, strict=True)
        assert not np.shares_memory(obj, wrap_obj)
        assert not np.shares_memory(xpos, wrap_xpos)
