"""Trace C TOUCH readings to individual matched contacts and their solver rows."""

import json

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.core.contact_force import contact_force

NAMES = ('left', 'right')
POSITIONS = (-.5, -.3125, 0, .375, .8125)


def _model(cone, overlap):
    width = .4375 if overlap else .25
    sites = ''.join(f'<site name="{name}" type="box" pos="{center} 0 0" size="{width} .25 .03125"/>'
                    for name, center in zip(NAMES, (-.3125, .3125), strict=True))
    probes = ''.join(f'<body pos="{pos} 0 0"><freejoint/><geom name="p{index}" size=".0625" '
                     'mass="1" contype="2" conaffinity="1"/></body>' for index, pos in enumerate(POSITIONS))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option solver="CG" cone="{cone}"/>
      <worldbody><body name="pad"><geom type="box" size="1 .5 .125" pos="0 0 -.125"
        contype="1" conaffinity="2" gap=".015625"/>{sites}</body>{probes}</worldbody>
      <sensor><touch name="right" site="right"/><clock/><touch name="left" site="left"/></sensor>
    </mujoco>''')


def _forward(mjm, state, dtype, env, phase):
    mode = (env + phase) % 4
    heights = .0625 - np.arange(1, 6) * .0015
    if mode == 1:
        heights[:] = .25
    elif mode == 2:
        heights[[0, 3]] = .25
    elif mode == 3:
        heights[[1, 2]] = .0703125
    state.qpos[2::7] = heights.astype(dtype)
    state.qvel[::6] = np.asarray((.35, -.5, .65, -.8, .95), dtype=dtype)
    state.qvel[2::6] = dtype(-.12 - .001 * env - .03 * phase)
    state.qacc_warmstart[:] = 0
    mujoco.mj_forward(mjm, state)
    assert not state.warning.number.any()
    assert state.ncon == (5, 0, 3, 5)[mode]
    assert np.count_nonzero(state.contact.efc_address >= 0) == (5, 0, 3, 3)[mode]


def _match(mjm, model, data, states, metrics, mjref):
    expected = [mjref.contacts(mjm, state) for state in states]
    replay = [metrics.replay32_source(mjm, state.geom_xpos.copy(), state.geom_xmat.copy(), contacts)
              for state, contacts in zip(states, expected, strict=True)]
    assembled = contact_assemble.run(model, data)
    for frame in (assembled, data):
        match = metrics.match_contacts(mjm, expected, loader.get_data(model, frame), 'contact_assemble',
                                       metrics.Tolerances.load(), data.dtype.name, data.dtype.type,
                                       params=True, pointwise=True, replay=replay)
        for result in match.results:
            assert result.ok, result.line()
        for env, mapping in enumerate(match.slot_to_mj):
            assert sorted(mapping.values()) == np.flatnonzero(expected[env]['active']).tolist()
            active = frame.contact_dist[env] < frame.contact_includemargin[env]
            assert sorted(mapping) == np.flatnonzero(active).tolist()
    mappings = []
    for env, mapping in enumerate(match.slot_to_mj):
        complete = mapping.copy()
        for index in np.flatnonzero(~expected[env]['active']):
            pair = expected[env]['geom'][index]
            slot, = np.flatnonzero((data.contact_geom[env] == pair).all(axis=1))
            assert slot not in complete and data.contact_cand[env, slot] >= 0
            complete[int(slot)] = int(index)
        mappings.append(complete)
    return mappings


def _check(actual, expected):
    assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=actual.dtype)
    np.testing.assert_array_equal(actual[expected == 0], 0)


def _trace(mjm, state, data, env, mapping, addresses, forces, sensors, metrics):
    sites = mjm.sensor_objid[sensors]
    output = mjm.sensor_adr[sensors]
    readings = state.sensordata[output].copy()
    rows = state.efc_force.copy()
    total = np.zeros(2, dtype=data.dtype)
    records = []
    width = 4 if mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL else 3
    active = {slot: index for slot, index in mapping.items() if state.contact[index].efc_address >= 0}
    if active:
        result = metrics.check_contact_force(mjm, state, forces[list(active)], data.dtype.name,
                                             ids=list(active.values()))
        assert result.ok, result.line()
    actual, expected = [], []
    for slot, index in mapping.items():
        contact = state.contact[index]
        assert mjm.body('pad').id in mjm.geom_bodyid[contact.geom]
        delta = data.contact_pos[env, slot] - data.site_xpos[env, sites]
        inside = (np.abs(delta) < mjm.site_size[sites]).all(axis=1)
        start = contact.efc_address
        assert contact.dim == 3
        fixed = addresses[slot]
        assert fixed >= 0
        target = slice(fixed, fixed + width)
        np.testing.assert_array_equal(data.efc_active[env, target], start >= 0)
        source = slice(start, start + width) if start >= 0 else slice(0, 0)
        if start >= 0:
            assert forces[slot, 0] > 0
            np.testing.assert_array_equal(state.efc_id[source], index)
            np.testing.assert_array_equal(data.efc_type[env, target], state.efc_type[source])
            np.testing.assert_array_equal(data.efc_force[env, target], rows[source].astype(data.dtype))
        else:
            np.testing.assert_array_equal(forces[slot], 0)
        contribution = inside * forces[slot, 0]
        total += contribution
        state.efc_force[:] = 0
        state.efc_force[source] = rows[source]
        mujoco.mj_sensorAcc(mjm, state)
        actual.append(contribution)
        expected.append(state.sensordata[output])
        records.append(dict(index=index, slot=slot, geom=contact.geom.tolist(), pos=contact.pos.tolist(),
                            address=start, fixed=int(fixed), rows=rows[source].tolist(), force=forces[slot].tolist(),
                            inside=inside.tolist(), isolated=state.sensordata[output].tolist()))
    state.efc_force[:] = rows
    mujoco.mj_sensorAcc(mjm, state)
    np.testing.assert_array_equal(state.sensordata[output], readings)
    actual.append(total)
    expected.append(readings)
    return dict(contacts=records, touch=readings.tolist(), reduced=total.tolist()), actual, expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('overlap', [False, True], ids=['separate', 'overlap'])
@pytest.mark.parametrize('nenv', [1, 129])
def test_touch_ownership(monkeypatch, record_property, dtype, cone, overlap, nenv):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _model(cone, overlap)
    model = loader.put_model(mjm).cast(dtype)
    sensors = [mjm.sensor(name).id for name in NAMES]
    addresses = make_constraint_layout(model).contact_efc_address
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    for phase in range(4):
        for env, state in enumerate(states):
            _forward(mjm, state, dtype, env, phase)
        data = loader.put_data(mjm, states, model, dtype)
        mappings = _match(mjm, model, data, states, metrics, mjref)
        forces = contact_force(model, data)
        actual, expected = [], []
        for env, state in enumerate(states):
            trace, got, want = _trace(mjm, state, data, env, mappings[env], addresses, forces[env], sensors, metrics)
            actual.extend(got)
            expected.extend(want)
            record_property(f'phase_{phase}_env_{env}', json.dumps(trace))
        _check(np.stack(actual), np.stack(expected))


@pytest.mark.parametrize('fault', ['tangent', 'outside', 'missing_shared'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reject_wrong_ownership(dtype, fault):
    mjm = _model('pyramidal', True)
    state = mujoco.MjData(mjm)
    _forward(mjm, state, dtype, 0, 0)
    readings = state.sensordata[[mjm.sensor(name).adr[0] for name in NAMES]]
    forces = np.empty((state.ncon, 6))
    for index in range(state.ncon):
        mujoco.mj_contactForce(mjm, state, index, forces[index])
    positions = state.contact.pos[:, 0]
    owners = np.array([[True, False], [True, False], [True, True], [False, True], [False, False]])
    order = np.argsort(positions)
    np.testing.assert_array_equal(positions[order], POSITIONS)
    normal = forces[order, 0].astype(dtype)
    _check(normal @ owners, readings)
    if fault == 'tangent':
        normal += np.linalg.norm(forces[order, 1:3], axis=1)
    elif fault == 'outside':
        owners[4, 1] = True
    else:
        owners[2, 0] = False
    with pytest.raises(AssertionError, match='sensordata'):
        _check(normal @ owners, readings)
