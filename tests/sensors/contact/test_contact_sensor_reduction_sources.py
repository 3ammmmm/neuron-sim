import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields
from neuron_sim.sensors.contact.contact_sensor_reduction_sources import run


def _model(order):
    contacts = [f'<contact name="{mode}" geom1="floor" geom2="bar" reduce="{mode}" '
                'data="force dist pos normal tangent"/>' for mode in order]
    sensors = '<framepos objtype="geom" objname="bar"/>'.join(contacts)
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><option cone="elliptic"/><worldbody>
        <geom name="floor" type="plane" size="2 2 .1"/>
        <body pos="0 0 .08"><freejoint/>
          <geom name="bar" type="capsule" fromto="-.3 0 0 .3 0 0" size=".1"/>
        </body></worldbody><sensor>{sensors}</sensor></mujoco>''')


def _states(mjm, dtype, gap, swap_force):
    base = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, base)
    assert base.ncon == 2
    distances = np.array([-.125, -.125 + gap / 16], dtype=dtype)
    base.contact.pos[:] = base.contact.pos.astype(dtype)
    base.contact.frame[1] = np.roll(base.contact.frame[0].reshape(3, 3), 1, axis=0).ravel()
    base.contact.frame[:] = base.contact.frame.astype(dtype)
    directions = np.array([[3, 4, 0], [4, 0, -3]])
    scales = np.array([1, 1 + gap])
    if swap_force:
        scales = scales[::-1]
    for step in (1, -1):
        state = copy.copy(base)
        state.contact.dist[:] = distances[::step]
        for con, force in zip(state.contact, directions * scales[::step, None], strict=True):
            assert con.dim == 3 and con.efc_address >= 0
            state.efc_force[con.efc_address:con.efc_address + 3] = force.astype(dtype)
        mujoco.mj_sensorAcc(mjm, state)
        yield state


def _interval(mjm, mode):
    sensor_id = mjm.sensor(mode).id
    start = mjm.sensor_adr[sensor_id]
    return slice(start, start + mjm.sensor_dim[sensor_id])


@pytest.mark.parametrize('order', [('mindist', 'maxforce'), ('maxforce', 'mindist')], ids=['near-first', 'force-first'])
@pytest.mark.parametrize('gap', [1., 2**-23, 2**-29, 0.], ids=['swapped', 'close-distinct', 'rounded-tie', 'exact-tie'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reduction_sources(dtype, gap, order):
    mjm = _model(order)
    model = put_model(mjm)
    for swap_force in (False, True):
        states = list(_states(mjm, dtype, gap, swap_force))
        data = put_data(mjm, states, model, dtype)
        actual = run(model, data.replace(sensordata=np.full_like(data.sensordata, -99))).sensordata
        np.testing.assert_array_equal(actual[:, mjm.sensor_adr[1]:mjm.sensor_adr[2]], -99)
        for env, state in enumerate(states):
            for mode in order:
                interval = _interval(mjm, mode)
                expected = state.sensordata[interval]
                if gap >= 2**-23:
                    winner = env if mode == 'mindist' or swap_force else 1 - env
                    np.testing.assert_array_equal(expected[4:7], state.contact.pos[winner])
                reading = actual[env, interval]
                if dtype == np.float32:
                    records = _float32_records(mjm, state, mode, expected)
                    assert len(records) == (2 if gap in (0., 2**-29) else 1)
                    expected = min(records, key=lambda record: np.linalg.norm(record[4:7] - reading[4:7]))
                assert_fields({'sensordata': reading}, {'sensordata': expected}, 'sensor_acc', dtype=dtype)


def _float32_records(mjm, state, mode, expected):
    wrench = np.empty((state.ncon, 6))
    for source in range(state.ncon):
        mujoco.mj_contactForce(mjm, state, source, wrench[source])
    score = state.contact.dist if mode == 'mindist' else -np.sum(wrench[:, :3] ** 2, axis=1)
    tied = np.flatnonzero(score == score.min())
    if len(tied) == 1:
        return [expected]
    records = []
    for source in tied:
        con = state.contact[source]
        records.append(np.r_[wrench[source, :3], con.dist, con.pos, con.frame[:6]])
    return records


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_pair(dtype):
    mjm = _model(('maxforce', 'mindist'))
    state = mujoco.MjData(mjm)
    state.qpos[2] = 1
    mujoco.mj_forward(mjm, state)
    assert state.ncon == 0
    model = put_model(mjm)
    data = put_data(mjm, [state], model, dtype)
    actual = run(model, data.replace(sensordata=np.full_like(data.sensordata, -99))).sensordata
    for mode in ('mindist', 'maxforce'):
        interval = _interval(mjm, mode)
        assert_fields({'sensordata': actual[0, interval]}, {'sensordata': state.sensordata[interval]},
                      'sensor_acc', dtype=dtype)
