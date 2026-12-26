import copy

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.tendons.spatial_tendon_body_force import spatial_tendon_body_force


def model_for(tendons, actuators):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <default><geom size=".1" contype="0" conaffinity="0"/></default>
      <worldbody><site name="anchor" pos="-2 .2 0"/>
        <body name="guide"><joint name="offset" type="slide" axis="0 1 0"/>
          <geom name="sphere" size=".75"/></body>
        <body pos="2 0 -1"><freejoint/><geom/>
          <body name="tip" pos="0 0 1"><joint/><geom/><site name="tip" pos="0 .3 .1"/>
          <site name="next" pos=".5 0 1"/></body></body>
      </worldbody><tendon>{tendons}</tendon><actuator>{actuators}</actuator></mujoco>''')


PAIR = '<spatial name="pair"><site site="anchor"/><site site="tip"/></spatial>'
MOTOR = '<motor tendon="pair"/>'


def forward(model, ctrl):
    state = mujoco.MjData(model)
    state.ctrl[:] = ctrl
    state.xfrc_applied[model.body('tip').id] = [2, -3, 4, 1, 5, -2]
    mujoco.mj_forward(model, state)
    return state


def compare(model, states, dtype):
    expected = []
    for state in states:
        loaded, unloaded = copy.copy(state), copy.copy(state)
        unloaded.actuator_force[:] = 0
        for snapshot in (loaded, unloaded):
            mujoco.mj_rnePostConstraint(model, snapshot)
        assert unloaded.cfrc_ext.any()
        expected.append(loaded.cfrc_ext - unloaded.cfrc_ext)

    def stack(name):
        return np.stack([getattr(state, name) for state in states])

    result = spatial_tendon_body_force(
        put_model(model), stack('ten_wrapadr'), stack('ten_wrapnum'), stack('wrap_obj'),
        stack('wrap_xpos').astype(dtype), stack('actuator_force').astype(dtype), stack('subtree_com').astype(dtype),
    )
    testing.assert_fields({'cfrc_ext': result}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=dtype)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_path_snapshot(dtype):
    model = model_for(PAIR, MOTOR)
    state = forward(model, 2)
    changed = copy.copy(state)
    changed.wrap_xpos.reshape(-1, 3)[changed.ten_wrapadr[0]] = [1, 0, 0]
    result = compare(model, [state, changed], dtype)
    tip = model.body('tip').id
    assert not np.array_equal(result[0, tip, :3], result[1, tip, :3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_signed_load_and_coincident_points(dtype):
    model = model_for(PAIR, MOTOR)
    states = [forward(model, load) for load in (2, 0, -2)]
    coincident = copy.copy(states[0])
    points = coincident.wrap_xpos.reshape(-1, 3)
    points[1] = points[0]
    result = compare(model, [*states, coincident], dtype)
    assert result[0].any()
    np.testing.assert_array_equal(result[2], -result[0])
    np.testing.assert_array_equal(result[[1, 3]], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_wrap_and_pulley(dtype):
    tendons = ('''<spatial name="first"><site site="anchor"/><geom geom="sphere"/><site site="tip"/>
                  <pulley divisor="3"/><site site="anchor"/><site site="tip"/><site site="next"/>
                  <site site="anchor"/></spatial>''' + PAIR)
    model = model_for(tendons, '<motor tendon="first"/>' + MOTOR)
    wrapped = forward(model, [4, -1])
    clear = copy.copy(wrapped)
    clear.qpos[0] = 3
    mujoco.mj_forward(model, clear)
    assert wrapped.ten_wrapnum[0] == clear.ten_wrapnum[0] + 2
    assert wrapped.ten_wrapadr[1] != clear.ten_wrapadr[1]
    result = compare(model, [clear, wrapped], dtype)
    guide = model.body('guide').id
    assert result[1, guide, 3:].any()
    np.testing.assert_array_equal(result[0, guide], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_tendon(dtype):
    model = model_for('<fixed name="pair"><joint joint="offset" coef="1"/></fixed>', MOTOR)
    state = forward(model, 2)
    assert not state.ten_wrapnum.any() and state.actuator_force.any()
    np.testing.assert_array_equal(compare(model, [state], dtype), 0)
