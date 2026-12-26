"""Adjacent CONTACT reductions across a two-frame, 129-environment batch."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from tests.sensors.contact.test_contact_maxforce_writeback_behaviour_2 import DECLARATIONS, WRITERS, _interval, _solve, _tied_record


def _model(cone, reverse):
    sensors = []
    for declaration in DECLARATIONS:
        if not declaration.startswith('<contact'):
            continue
        if reverse and any(f'name="{name}"' in declaration for name in ('records', 'geometry', 'total')):
            declaration = declaration.replace('geom1="floor"', 'geom2="floor"')
        sensors.append(declaration.replace('num="2"', 'num="3"'))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
      <worldbody><geom name="floor" type="plane" size="3 3 .125"/>
        <body pos="-1 0 0"><freejoint/><geom name="left" size=".25"/></body>
        <body><freejoint/><geom size=".25"/></body>
        <body pos="1 0 0"><freejoint/><geom size=".25"/></body>
      </worldbody><sensor><clock/>{''.join(sensors)}<clock/></sensor></mujoco>''')


def _check_contacts(mjm, states, model, data):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    expected = [mjref.contacts(mjm, state) for state in states]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, records)
                  for state, records in zip(states, expected, strict=True)]
    match = metrics.match_contacts(mjm, expected, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), np.dtype(data.dtype).name, data.dtype, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    addresses = make_constraint_layout(model).contact_efc_address
    for env, state in enumerate(states):
        slots = slot_of_contact(mjm, state, model)
        assert np.all(slots >= 0) and np.all(data.contact_cand[env, slots] >= 0)
        np.testing.assert_array_equal(data.efc_active[env, addresses[slots]], state.contact.efc_address >= 0)


def _check_rows(mjm, model, data, states):
    _check_contacts(mjm, states, model, data)
    addresses = make_constraint_layout(model).contact_efc_address
    width = 4 if mujoco.mj_isPyramidal(mjm) else 3
    for env, state in enumerate(states):
        slots = slot_of_contact(mjm, state, model)
        np.testing.assert_array_equal(data.contact_geom[env, slots], state.contact.geom)
        rows = addresses[slots, None] + np.arange(width)
        compact = state.contact.efc_address[:, None] + np.arange(width)
        assert data.efc_active[env, rows].all()
        np.testing.assert_array_equal(data.efc_force[env, rows], state.efc_force[compact])


def _compare(mjm, states, readings, name):
    interval = _interval(mjm, name)
    stage = 'sensor_pos' if name == 'geometry' else 'sensor_acc'
    actual = readings[:, interval]
    expected = np.stack([state.sensordata[interval] for state in states])
    if readings.dtype == np.float32 and name in ('nearest', 'strongest'):
        expected[1] = _tied_record(mjm, states[1], name, actual[1])
    testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, stage, dtype=readings.dtype)
    if name in ('records', 'geometry'):
        empty = np.arange(3) >= np.array([state.ncon for state in states])[:, None]
        np.testing.assert_array_equal(actual.reshape(len(states), 3, -1)[empty], 0)
    if name == 'subset':
        np.testing.assert_array_equal(actual[~expected.any(axis=1)], 0)


def _write(mjm, model, data):
    for writer, names in WRITERS:
        before = data.sensordata.copy()
        data = writer.run(model, data)
        assert data.sensordata.dtype == before.dtype
        protected = np.ones(mjm.nsensordata, dtype=bool)
        for name in names:
            protected[_interval(mjm, name)] = False
        np.testing.assert_array_equal(data.sensordata[:, protected], before[:, protected])
    return data.sensordata


def _check_faults(mjm, model, data, states, result):
    candidates = data.contact_cand.copy()
    geoms = data.contact_geom.copy()
    live = slot_of_contact(mjm, states[-1], model)[0]
    candidates[-1, live] = candidates[0, 0]
    geoms[-1, live] = geoms[0, 0]
    stale = _write(mjm, model, data.replace(contact_cand=candidates, contact_geom=geoms))
    with pytest.raises(AssertionError, match='sensordata'):
        _compare(mjm, states, stale, 'subset')

    candidates = data.contact_cand.copy()
    nearest = slot_of_contact(mjm, states[-1], model)[states[-1].contact.dist.argmin()]
    candidates[-1, np.arange(candidates.shape[1]) != nearest] = -1
    shared = _write(mjm, model, data.replace(contact_cand=candidates))
    for name in ('records', 'total'):
        with pytest.raises(AssertionError, match='sensordata'):
            _compare(mjm, states, shared, name)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('reverse', [False, True], ids=['direct', 'flipped'])
def test_four_modes_batch129(monkeypatch, dtype, cone, reverse):
    from tests.support.mujoco_reference import mjref

    mjm = _model(cone, reverse)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    prefix = [((.23, .5, .5), 0), ((.23, .18, .18), 0), ((.5, .5, .5), 0)]
    prefix.extend([((.23, .18, .21), -1 - env / 128) for env in range(3, 128)])
    previous = np.full((129, mjm.nsensordata), -123, dtype=dtype)
    for step, tail in enumerate([((.23, .18, .21), -3), ((.5, .21, .18), 1)]):
        states = [_solve(mjm, dtype, *case) for case in [*prefix, tail]]
        source = states[-1]
        assert source.ncon == 3 - step
        assert bool(source.sensor('subset').data.any()) == (step == 0)
        assert source.sensor('nearest').data[3] == step
        assert source.sensor('strongest').data[3] == 1 - step
        assert np.all(source.sensor('total').data != 0)
        assert np.sign(source.sensor('total').data[2]) == (-1 if reverse else 1)
        data = loader.put_data(mjm, states, model, dtype).replace(sensordata=previous)
        _check_rows(mjm, model, data, states)
        previous.flags.writeable = False
        result = _write(mjm, model, data)
        for _, names in WRITERS:
            for name in names:
                _compare(mjm, states, result, name)
        if step:
            np.testing.assert_array_equal(result[:-1], previous[:-1])
            _check_faults(mjm, model, data, states, result)
        previous = result
