"""A capped CONTACT reader must not narrow the input of its neighbours."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from tests.sensors.contact.test_contact_maxforce_writeback_behaviour_2 import _interval, _solve
from tests.sensors.contact.test_contact_geometry_unreduced import _replay

CASES = (
    ((.23, .21, .18), -3),
    ((.5, .5, .5), 0),
    ((.5, .5, .21), 0),
    ((.23, .5, .18), -3),
    ((.23, .18, .21), -3),
    ((.23, .18, .18), 0),
    ((.18, .21, .23), 2),
    ((.23, .21, .24), 2),
)
MODES = ('none', 'mindist', 'maxforce', 'netforce')
WIDTH = 8


def _frame(capacity, reverse, dtype, nenv, monkeypatch):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    bodies = ''.join(f'<body pos="{offset} 0 0"><freejoint/><geom size=".25"/></body>'
                     for offset in (-1, 0, 1))
    channels = []
    for mode in MODES:
        count = capacity if mode == 'none' else 1
        fields = 'force' if mode == 'netforce' else 'found force dist pos'
        channels.append(f'<contact name="{mode}" geom1="floor" reduce="{mode}" num="{count}" data="{fields}"/>')
    channels.insert(2, '<framepos objtype="geom" objname="floor"/>')
    if reverse:
        channels.reverse()
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic"/>
      <worldbody><geom name="floor" type="plane" size="3 3 .125"/>{bodies}</worldbody>
      <sensor><clock/>{''.join(channels)}<clock/></sensor></mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    samples = [_solve(mjm, dtype, heights, speed) for heights, speed in CASES]
    assert [state.ncon for state in samples] == [3, 0, 1, 2, 3, 3, 3, 3]
    witness = samples[0]
    raw = witness.sensordata[_interval(mjm, 'none')].reshape(capacity, WIDTH)
    np.testing.assert_array_equal(raw[:, 5:], witness.contact.pos[:capacity])
    np.testing.assert_array_equal(samples[-1].sensordata[_interval(mjm, 'none')], raw.ravel())
    for mode in ('mindist', 'maxforce'):
        winner = witness.sensordata[_interval(mjm, mode)][5:]
        np.testing.assert_array_equal(winner, witness.contact.pos[-1])
        assert not np.any(np.all(raw[:, 5:] == winner, axis=1))
        assert not np.array_equal(samples[-1].sensordata[_interval(mjm, mode)][5:], winner)
    split = samples[4]
    for mode, slot in (('mindist', 1), ('maxforce', 2)):
        np.testing.assert_array_equal(split.sensordata[_interval(mjm, mode)][5:], split.contact.pos[slot])

    states = [samples[index % len(samples)] for index in range(nenv)]
    data = loader.put_data(mjm, states, model, dtype)
    contacts = [mjref.contacts(mjm, state) for state in states]
    replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, contact)
              for state, contact in zip(states, contacts, strict=True)]
    check = metrics.match_contacts(mjm, contacts, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load().for_model('*'), data.dtype.name, data.dtype,
                                   replay=replay)
    assert check.results
    for result in check.results:
        assert result.ok, result.line()
    guards = -np.arange(1, data.sensordata.size + 1, dtype=dtype).reshape(data.sensordata.shape)
    return mjm, model, states, data.replace(sensordata=guards)


def _reference(mjm, states, mode, actual):
    interval = _interval(mjm, mode)
    expected = np.stack([state.sensordata[interval] for state in states])
    tied = []
    if actual.dtype == np.float32 and mode in ('mindist', 'maxforce'):
        for env, state in enumerate(states):
            if state.ncon < 2:
                continue
            wrench = np.empty((state.ncon, 6))
            for slot in range(state.ncon):
                mujoco.mj_contactForce(mjm, state, slot, wrench[slot])
            score = state.contact.dist if mode == 'mindist' else -np.sum(wrench[:, :3] ** 2, axis=1)
            legal = np.flatnonzero(score == score.min())
            if legal.size > 1:
                tied.append(env)
                slot = legal[np.argmin(np.linalg.norm(state.contact.pos[legal] - actual[env, 5:], axis=1))]
                expected[env] = np.r_[state.ncon, wrench[slot, :3], state.contact.dist[slot], state.contact.pos[slot]]
    return expected, tied


def _check(mjm, states, before, actual, numpy_ref=None):
    from tests.support import kernel_contract_checks as _testing

    guards = np.ones(mjm.nsensordata, bool)
    for mode in MODES:
        interval = _interval(mjm, mode)
        guards[interval] = False
        reading = actual[:, interval]
        expected, tied = _reference(mjm, states, mode, reading)
        testing.assert_fields({'sensordata': reading}, {'sensordata': expected}, 'sensor_acc', dtype=before.dtype)
        if numpy_ref is not None:
            reference = numpy_ref[:, interval].copy()
            reference[tied] = expected[tied]
            _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': reading}, {'sensordata': reference})
        if mode == 'netforce':
            np.testing.assert_array_equal(reading[[state.ncon == 0 for state in states]], 0)
        else:
            records = reading.reshape(len(states), -1, WIDTH)
            np.testing.assert_array_equal(records[..., 0], expected[:, ::WIDTH])
            np.testing.assert_array_equal(records[expected[:, ::WIDTH] == 0], 0)
    assert actual[:, guards].tobytes() == before[:, guards].tobytes()


def _simulate(model, data):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        result = launcher.run_segment(model, data, 'sensor_contact', device='sim')
    assert launcher.last_run()['executed'] == 'simulator'
    return result.sensordata


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('capacity,reverse,nenv', [
    (1, False, 1), (1, False, len(CASES)), (2, False, len(CASES)),
    (1, True, len(CASES)), (2, True, 129),
])
@pytest.mark.parametrize('backend', ['reference64', 'nki', 'trn2'])
def test_reduction_scope(capacity, reverse, nenv, backend, monkeypatch, tmp_path):
    from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact

    dtype = np.float64 if backend == 'reference64' else np.float32
    mjm, model, states, data = _frame(capacity, reverse, dtype, nenv, monkeypatch)
    before = data.sensordata.copy()
    numpy_ref = launcher.run_segment(model, data, 'sensor_contact', device='reference').sensordata
    _check(mjm, states, before, numpy_ref)
    if backend == 'reference64':
        return
    if backend == 'nki':
        actual = _simulate(model, data)
    else:
        kernel = sensor_contact.build(model, (nenv + 127) // 128)
        actual = _replay(kernel, data, backend, tmp_path / 'compiled')
    _check(mjm, states, before, actual, numpy_ref)


@pytest.mark.simulator
@pytest.mark.parametrize('mode', ['mindist', 'maxforce'])
def test_whole_tied_record(mode, monkeypatch):
    mjm, model, states, data = _frame(2, True, np.float32, len(CASES), monkeypatch)
    actual = _simulate(model, data).copy()
    _check(mjm, states, data.sensordata, actual)
    state = states[5]
    record = actual[5, _interval(mjm, mode)]
    other = 2 if record[5] == state.contact.pos[1, 0] else 1
    force = np.empty(6)
    mujoco.mj_contactForce(mjm, state, other, force)
    record[5:] = state.contact.pos[other]
    with pytest.raises(AssertionError, match='sensordata'):
        _check(mjm, states, data.sensordata, actual)
    record[1:4] = force[:3]
    _check(mjm, states, data.sensordata, actual)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['truncated-reduction', 'adjacent-write'])
def test_reject_fault(fault, monkeypatch):
    from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact

    mjm, model, states, data = _frame(1, False, np.float32, 1, monkeypatch)
    if fault == 'truncated-reduction':
        choices = sensor_contact._choices

        def limited(cx, mask, key, num):
            if key is not None:
                tail = mask.rows(1, mask.shape[0] - 1)
                cx.issue('fill', tail, tail, 0.)
            yield from choices(cx, mask, key, num)

        monkeypatch.setattr(sensor_contact, '_choices', limited)
    else:
        put = sensor_contact._sensor.emit_put

        def overrun(cx, layout, values):
            put(cx, layout, values)
            target = cx.fields['sensordata']
            end = int(_interval(mjm, 'none').stop)
            cx.issue('copy', target.rows(end, 1), target.rows(end - 1, 1))

        monkeypatch.setattr(sensor_contact._sensor, 'emit_put', overrun)
    actual = _simulate(model, data)
    with pytest.raises(AssertionError, match='sensordata'):
        _check(mjm, states, data.sensordata, actual)
