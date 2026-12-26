import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.fixtures import assert_fields
from tests.support.sensors import contact_sensor_unreduced_geometry, contact_unreduced_force_writeback
from neuron_sim.sensors.contact.contact_netforce_writeback import reference as contact_netforce_writeback

DECLARATIONS = (
    '<contact name="records" geom1="floor" reduce="none" data="force" num="2"/>',
    '<contact name="nearest" geom1="floor" reduce="mindist" data="force pos"/>',
    '<framepos name="middle" objtype="geom" objname="left"/>',
    '<contact name="total" geom1="floor" reduce="netforce" data="force"/>',
    '<contact name="strongest" geom1="floor" reduce="maxforce" data="force pos"/>',
    '<contact name="geometry" geom1="floor" reduce="none" data="dist pos normal" num="2"/>',
    '<contact name="subset" geom1="floor" geom2="left" reduce="maxforce" data="force pos"/>',
)
WRITERS = (
    (contact_sensor_unreduced_geometry, ('geometry',)),
    (contact_unreduced_force_writeback, ('records',)),
    (contact_netforce_writeback, ('total',)),
)


def _model(cone, reverse):
    sensors = ''.join(DECLARATIONS[::-1] if reverse else DECLARATIONS)
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
      <worldbody><geom name="floor" type="plane" size="3 3 .125"/>
        <body pos="-1 0 0"><freejoint/><geom name="left" size=".25"/></body>
        <body pos="0 0 0"><freejoint/><geom size=".25"/></body>
        <body pos="1 0 0"><freejoint/><geom size=".25"/></body>
      </worldbody><sensor><clock/>{sensors}<clock/></sensor></mujoco>''')


def _solve(mjm, dtype, heights, speed):
    state = mujoco.MjData(mjm)
    state.qpos[2::7] = np.asarray(heights, dtype=dtype)
    state.qvel.reshape(3, 6)[:, :3] = np.array([[.1, .1, 0], [.25, 0, 0], [0, .25, speed]], dtype=dtype)
    mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
    assert np.all(state.contact.efc_address >= 0)
    for field in (state.contact.dist, state.contact.pos, state.contact.frame, state.contact.friction, state.efc_force):
        field[:] = field.astype(dtype)
    state.time = 7.5
    mujoco.mj_sensorPos(mjm, state)
    mujoco.mj_sensorAcc(mjm, state)
    return state


def _interval(mjm, name):
    sensor = mjm.sensor(name).id
    start = mjm.sensor_adr[sensor]
    return slice(start, start + mjm.sensor_dim[sensor])


def _check_witness(mjm, state):
    assert state.ncon == 3
    readings = state.sensordata
    records = readings[_interval(mjm, 'records')].reshape(2, 3)
    nearest = readings[_interval(mjm, 'nearest')]
    strongest = readings[_interval(mjm, 'strongest')]
    np.testing.assert_array_equal(nearest[3:], state.contact.pos[1])
    np.testing.assert_array_equal(strongest[3:], state.contact.pos[2])
    np.testing.assert_array_equal(records[1], nearest[:3])
    assert records[0, 0] > 0 and np.linalg.norm(np.cross(nearest[:3], strongest[:3])) > 0
    assert np.all(readings[_interval(mjm, 'total')] != 0)


def _tied_record(mjm, state, name, reading):
    wrench = np.empty((state.ncon, 6))
    for source in range(state.ncon):
        mujoco.mj_contactForce(mjm, state, source, wrench[source])
    score = state.contact.dist if name == 'nearest' else -np.sum(wrench[:, :3] ** 2, axis=1)
    tied = np.flatnonzero(score == score.min())
    np.testing.assert_array_equal(tied, [1, 2])
    source = tied[np.argmin(np.linalg.norm(state.contact.pos[tied] - reading[3:], axis=1))]
    return np.r_[wrench[source, :3], state.contact.pos[source]]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('reverse', [False, True], ids=['forward', 'reordered'])
@pytest.mark.parametrize('nenv', [1, 5])
def test_same_frame(monkeypatch, dtype, cone, reverse, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _model(cone, reverse)
    model = loader.put_model(mjm).cast(dtype)
    cases = [((.23, .18, .21), -3), ((.5, .21, .18), 1), ((.5, .5, .21), -3),
             ((.5, .5, .5), 0), ((.23, .18, .18), 0)]
    states = [_solve(mjm, dtype, heights, speed) for heights, speed in cases[:nenv]]
    _check_witness(mjm, states[0])
    if nenv > 1:
        assert [state.ncon for state in states] == [3, 2, 1, 0, 3]
        np.testing.assert_array_equal(states[1].sensordata[_interval(mjm, 'subset')], 0)
        for name, source in (('nearest', 1), ('strongest', 0)):
            record = states[1].sensordata[_interval(mjm, name)]
            np.testing.assert_array_equal(record[3:], states[1].contact.pos[source])

    frame = loader.put_data(mjm, states, model, dtype)
    references = [mjref.contacts(mjm, state) for state in states]
    match = metrics.match_contacts(mjm, references, loader.get_data(model, frame), 'contact_assemble',
                                   metrics.Tolerances.load(), np.dtype(dtype).name, dtype)
    for check in match.results:
        assert check.ok, check.line()

    initial = frame.sensordata.copy()
    for _, names in WRITERS:
        for name in names:
            interval = _interval(mjm, name)
            initial[:, interval] = -100 - np.arange(interval.start, interval.stop)
    for order in (WRITERS, WRITERS[::-1]):
        current = frame.replace(sensordata=initial.copy())
        for writer, names in order:
            before = current.sensordata.copy()
            current = writer.run(model, current)
            protected = np.ones(mjm.nsensordata, dtype=bool)
            for name in names:
                interval = _interval(mjm, name)
                protected[interval] = False
                stage = 'sensor_pos' if name == 'geometry' else 'sensor_acc'
                for env, state in enumerate(states):
                    reading = current.sensordata[env, interval]
                    expected = state.sensordata[interval]
                    assert_fields({'sensordata': reading}, {'sensordata': expected}, stage, dtype=dtype)
            np.testing.assert_array_equal(current.sensordata[:, protected], before[:, protected])
