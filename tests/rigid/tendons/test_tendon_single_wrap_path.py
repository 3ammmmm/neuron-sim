"""Compare generated prefixes with mj_tendon on the same world-space inputs."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon_single_wrap_path import tendon_single_wrap_path


def _model(kind):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <geom size=".02" pos="5 5 5"/>
      <body><joint type="slide" axis="1 0 0"/><joint type="hinge" axis="1 0 0"/>
        <geom name="guide" type="{kind}" size=".51321 1"/>
        <site name="side" pos="0 -1 0"/></body>
      <body><joint type="slide" axis="0 1 0"/><geom size=".01"/>
        <site name="start" pos="-1 0 -.13"/><site name="end" pos="1.1 0 .25"/></body>
    </worldbody><tendon>
      <spatial><site site="start"/><site site="end"/></spatial>
      <spatial><site site="start"/><geom geom="guide"/><site site="end"/></spatial>
      <spatial><site site="end"/><geom geom="guide" sidesite="side"/><site site="start"/></spatial>
    </tendon></mujoco>""")


def _frame(mjm, dtype, angle, height):
    source = mujoco.MjData(mjm)
    source.qpos[:] = .7 * angle, angle, height
    mujoco.mj_kinematics(mjm, source)
    mujoco.mj_comPos(mjm, source)
    for name in ("site_xpos", "geom_xpos", "geom_xmat"):
        field = getattr(source, name)
        field[:] = field.astype(dtype)
    mujoco.mj_tendon(mjm, source)
    return source


def _reference(source, tendon):
    start = source.ten_wrapadr[tendon]
    stop = start + source.ten_wrapnum[tendon]
    return source.wrap_obj.reshape(-1)[start:stop], source.wrap_xpos.reshape(-1, 3)[start:stop]


@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 3])
def test_current_prefix_and_shrink(kind, dtype, nenv):
    mjm = _model(kind)
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    model = loader.put_model(mjm)
    previous = None
    for frame in range(2):
        wrapped = (np.arange(nenv) + frame) % 2 == 0
        sources = [_frame(mjm, dtype, .15 + .13 * env + .2 * frame, .21 if wrap else -.94)
                   for env, wrap in enumerate(wrapped)]
        data = loader.put_data(mjm, sources, model, dtype)
        fields = ("wrap_obj", "wrap_xpos", "ten_wrapadr", "ten_wrapnum")
        stale = {name: (getattr(previous, name) if previous is not None else
                        np.full_like(getattr(data, name), -77)) for name in fields}
        path_obj, path_xpos, counts = tendon_single_wrap_path(model, data.replace(**stale))
        assert path_obj.shape == (nenv, mjm.ntendon, 4)
        assert path_xpos.shape == (*path_obj.shape, 3)
        assert counts.shape == path_obj.shape[:2]
        np.testing.assert_array_equal(counts[:, 0], 0)
        for env, source in enumerate(sources):
            for tendon in (1, 2):
                count = counts[env, tendon]
                obj, xpos = _reference(source, tendon)
                assert count == len(obj) == (4 if wrapped[env] else 2)
                testing.assert_fields({"wrap_obj": path_obj[env, tendon, :count],
                                       "wrap_xpos": path_xpos[env, tendon, :count]},
                                      {"wrap_obj": obj, "wrap_xpos": xpos}, "tendon", dtype=dtype)
        previous = data


@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_equal_routes(kind, dtype):
    mjm = _model(kind)
    mjm.site_pos[mjm.site("start").id] = [-1, 0, 0]
    mjm.site_pos[mjm.site("end").id] = [1, 0, 0]
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    source = _frame(mjm, dtype, 0, 0)
    model = loader.put_model(mjm)
    path_obj, path_xpos, counts = tendon_single_wrap_path(model, loader.put_data(mjm, [source], model, dtype))
    obj, xpos = _reference(source, 1)
    assert counts[0, 1] == len(obj) == 4
    np.testing.assert_array_equal(path_obj[0, 1], obj)
    if dtype == np.float32 and np.dot(path_xpos[0, 1, 1, 1:], xpos[1, 1:]) < 0:
        xpos = xpos * [1, -1, -1]
    testing.assert_fields({"wrap_xpos": path_xpos[0, 1]}, {"wrap_xpos": xpos}, "tendon", dtype=dtype)


@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_length_inside_wrap(kind, dtype):
    mjm = _model(kind)
    mjm.site_pos[mjm.site("side").id] = 0
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    source = _frame(mjm, dtype, 0, .85)
    model = loader.put_model(mjm)
    path_obj, path_xpos, counts = tendon_single_wrap_path(model, loader.put_data(mjm, [source], model, dtype))
    obj, xpos = _reference(source, 2)
    assert counts[0, 2] == len(obj) == 4
    testing.assert_fields({"wrap_obj": path_obj[0, 2], "wrap_xpos": path_xpos[0, 2]},
                          {"wrap_obj": obj, "wrap_xpos": xpos}, "tendon", dtype=dtype)
