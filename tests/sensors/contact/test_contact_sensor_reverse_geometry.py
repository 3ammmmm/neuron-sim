"""Compare adjacent, opposite CONTACT declarations on the same solved sphere contacts."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.sensors import contact_sensor_unreduced_geometry, contact_unreduced_force_writeback

XML = '''<mujoco><option cone="{cone}"/>
  <default><geom size=".25" mass="1" contype="0" conaffinity="1" friction=".73 .05 .01"/></default>
  <worldbody>
    <geom name="hub" pos=".125 -.25 .375" size=".75" contype="1" conaffinity="0"/>
    <body><freejoint/><geom name="first"/></body>
    <body pos="0 0 2"><freejoint/><geom/></body>
    <body><freejoint/><geom name="last" condim="4"/></body>
  </worldbody>
  <sensor><clock/>
    <contact name="out" geom1="hub" num="2" data="dist pos normal"/>
    <contact name="in" geom2="hub" num="2" data="dist pos normal"/>
    <contact name="push" geom1="hub" num="2" data="force"/>
    <contact name="pull" geom2="hub" num="2" data="force"/>
    <contact name="pair" geom1="hub" geom2="last" data="dist pos normal"/>
    <contact name="back" geom1="last" geom2="hub" data="dist pos normal"/>
    <contact name="load" geom1="hub" geom2="last" data="force"/>
    <contact name="reaction" geom1="last" geom2="hub" data="force"/>
  <clock/></sensor>
</mujoco>'''


def _solve(mjm, dtype, count):
    state = mujoco.MjData(mjm)
    center = mjm.geom('hub').pos.astype(dtype)
    state.qpos[:3] = center + np.array([.33, -.44, .79], dtype=dtype) * (1 if count == 2 else 2)
    state.qpos[14:17] = center + np.array([-.61, .57, .43], dtype=dtype) * (1 if count else 2)
    state.qvel[:3] = np.array([.31, -.12, -.7], dtype=dtype)
    state.qvel[12:15] = np.array([.41, -.21, .13], dtype=dtype)
    mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
    assert state.ncon == count and np.all(state.contact.efc_address >= 0)
    for field in (state.contact.dist, state.contact.pos, state.contact.frame, state.contact.friction, state.efc_force):
        field[:] = field.astype(dtype)
    return state


def _check_contacts(mjm, states, model, data):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    refs = [mjref.contacts(mjm, state) for state in states]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, ref)
                  for state, ref in zip(states, refs, strict=True)]
    match = metrics.match_contacts(mjm, refs, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), np.dtype(data.dtype).name, data.dtype,
                                   params=True, replay=replay)
    assert match.count == sum(state.ncon for state in states)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture(scope='module', params=['elliptic', 'pyramidal'])
def frames(request, dtype):
    mjm = mujoco.MjModel.from_xml_string(XML.format(cone=request.param))
    model = loader.put_model(mjm).cast(dtype)
    intervals = {}
    for sensor in range(1, mjm.nsensor - 1):
        start = mjm.sensor_adr[sensor]
        intervals[mjm.sensor(sensor).name] = slice(start, start + mjm.sensor_dim[sensor])
    previous = 101 + np.arange(2 * mjm.nsensordata, dtype=dtype).reshape(2, -1)
    outputs = []
    for counts in ((2, 0), (1, 2)):
        states = [_solve(mjm, dtype, count) for count in counts]
        previous.flags.writeable = False
        data = loader.put_data(mjm, states, model, dtype).replace(sensordata=previous)
        _check_contacts(mjm, states, model, data)
        full = np.flatnonzero(data.contact_cand[counts.index(2)] >= 0)
        assert full.size == 2 and full[1] > full[0] + 1
        for state in states:
            mujoco.mj_sensorPos(mjm, state)
            mujoco.mj_sensorAcc(mjm, state)
        expected = np.stack([state.sensordata for state in states])
        geometry = contact_sensor_unreduced_geometry.run(model, data)
        actual = contact_unreduced_force_writeback.run(model, geometry).sensordata
        np.testing.assert_array_equal(actual[:, [0, -1]], previous[:, [0, -1]])
        records = {}
        for name, interval in intervals.items():
            position = mjm.sensor_needstage[mjm.sensor(name).id] == mujoco.mjtStage.mjSTAGE_POS
            stage = 'sensor_pos' if position else 'sensor_acc'
            untouched = actual if position else previous
            np.testing.assert_array_equal(geometry.sensordata[:, interval], untouched[:, interval])
            testing.assert_fields({'sensordata': actual[:, interval]}, {'sensordata': expected[:, interval]},
                                  stage, dtype=dtype)
            records[name] = actual[:, interval].reshape(2, -1, 7 if position else 3)
        outputs.append(records)
        previous = actual
    return intervals, outputs


def test_oblique_pair(frames):
    _, (first, _) = frames
    direct, reverse = first['pair'][0, 0], first['back'][0, 0]
    assert np.all(direct != 0) and np.all(first['load'][0, 0] != 0)
    assert np.any(np.cross(direct[1:4], direct[4:]) != 0)
    np.testing.assert_array_equal(reverse[:4], direct[:4])
    np.testing.assert_array_equal(reverse[4:], -direct[4:])
    np.testing.assert_array_equal(first['reaction'], first['load'] * [1, 1, -1])


def test_separated_sources(frames):
    _, (first, _) = frames
    for wide, single in [('out', 'pair'), ('in', 'back'), ('push', 'load'), ('pull', 'reaction')]:
        leading, trailing = first[wide][0]
        assert np.all(leading != trailing)
        np.testing.assert_array_equal(trailing, first[single][0, 0])


def test_adjacent_intervals(frames):
    intervals, (first, _) = frames
    for left, right in [('out', 'in'), ('push', 'pull'), ('pair', 'back'), ('load', 'reaction')]:
        assert intervals[left].stop == intervals[right].start
        assert first[left][0, -1, -1] != 0 and first[right][0, 0, 0] != 0
        assert not np.array_equal(first[left][0], first[right][0])


def test_next_frame(frames):
    _, (first, second) = frames
    for name in ('out', 'in', 'push', 'pull'):
        np.testing.assert_array_equal(first[name][1], 0)
        np.testing.assert_array_equal(second[name][0, 1], 0)
        assert np.all(second[name][0, 0] != 0)
        assert np.all(second[name][1] != 0)
