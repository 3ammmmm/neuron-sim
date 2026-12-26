"""Compare local chain records with the effective interval of the same C frame."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import STAGES
from neuron_sim.rigid.tendons.tendon_multi_path import tendon_multi_path
from neuron_sim.rigid.tendons.tendon_path_slice.reference import tendon_path_slice
from tests.rigid.tendons.test_tendon import _MOVING, _SLIDE


def _frames(xml, offsets, dtype):
    source = mujoco.MjModel.from_xml_string(xml)
    source.geom_size[:] = source.geom_size.astype(dtype)
    model = loader.put_model(source).cast(dtype)
    states = []
    pose_fields = ('geom_xpos', 'geom_xmat', 'site_xpos')
    for offset in offsets:
        state = mujoco.MjData(source)
        state.qpos[0] = dtype(offset)
        for stage in STAGES:
            getattr(mujoco, stage)(source, state)
        for name in pose_fields:
            field = getattr(state, name)
            field[:] = field.astype(dtype)
        mujoco.mj_tendon(source, state)
        states.append(state)

    data = loader.put_data(source, states, model, dtype)
    pose = SimpleNamespace(**{name: getattr(data, name) for name in pose_fields})
    return source, model, pose, states


def _check(model, pose, env, state, dtype):
    obj, xpos = tendon_multi_path(model, pose, env, 0)
    ref_obj, ref_xpos = tendon_path_slice(state.ten_wrapadr[None], state.ten_wrapnum[None],
                                          state.wrap_obj[None], state.wrap_xpos[None], 0, 0)
    testing.assert_fields({'ten_wrapnum': obj.size, 'wrap_obj': obj, 'wrap_xpos': xpos},
                          {'ten_wrapnum': state.ten_wrapnum[0], 'wrap_obj': ref_obj, 'wrap_xpos': ref_xpos},
                          'tendon', dtype=dtype)
    return obj, xpos


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_moving_second_contact(dtype):
    source, model, pose, states = _frames(_SLIDE, [0., .08123456789, -.5, .4], dtype)
    first, second = (source.geom(name).id for name in ('c1', 'c2'))
    paths = [_check(model, pose, env, state, dtype) for env, state in enumerate(states)]
    for (obj, _), contacts in zip(paths, ((first, second), (first, second), (first,), (second,)), strict=True):
        np.testing.assert_array_equal(obj, [-1, *np.repeat(contacts, 2), -1])
    before, after = paths[0][1], paths[1][1]
    np.testing.assert_array_equal(before[[0, -1]], after[[0, -1]])
    assert np.all(np.any(before[3:5] != after[3:5], axis=1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_inclined_three_cylinder_chain(dtype):
    source, model, pose, (state,) = _frames(_MOVING, [.08123456789], dtype)
    obj, _ = _check(model, pose, 0, state, dtype)
    contacts = [source.geom(name).id for name in ('g1', 'g2', 'g3')]
    np.testing.assert_array_equal(obj, [-1, *np.repeat(contacts, 2), -1])
