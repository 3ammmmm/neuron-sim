"""Unreduced CONTACT retains detected pairs even when the solver has no rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import slot_of_contact
from tests.support.sensors import contact_sensor_unreduced_geometry as geometry
from tests.support.sensors import contact_unreduced_force_writeback as force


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


def _model(cone):
    bodies = ''.join(f'<body pos="{index + 1} 0 .25"><joint type="slide"/>'
                     f'<geom name="ball{index}" size=".25"/></body>' for index in range(4))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{index}" margin=".03125" gap=".09375" condim="3"/>'
                    for index in range(4))
    sensors = ''.join(f'<contact name="{kind}{capacity}" geom1="floor" reduce="none" '
                      f'num="{capacity}" data="{fields}"/>' for capacity in (3, 4)
                      for kind, fields in [('geom', 'dist pos normal'), ('force', 'force')])
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="6 6 1"/>{bodies}</worldbody>
      <contact>{pairs}</contact><sensor><clock/>{sensors}<clock/></sensor></mujoco>''')


def _frame(mjm, state, dtype, target, step, env):
    state.qpos[:] = np.asarray([-.03125, -.015625, 0, .015625], dtype=dtype)
    state.qpos[target] = .0625 if step == 0 else .5
    if step == 2:
        state.qpos[:] = .5
    state.qvel[:] = np.asarray([-.11, -.32, -.63, -.94], dtype=dtype) - env
    mujoco.mj_forwardSkip(mjm, state, mujoco.mjtStage.mjSTAGE_NONE, 1)
    contacts = state.contact
    for field in (contacts.dist, contacts.pos, contacts.frame, contacts.friction, state.efc_force):
        field[:] = field.astype(dtype)
    mujoco.mj_sensorPos(mjm, state)
    mujoco.mj_sensorAcc(mjm, state)

    sources = [index for index in range(4) if step == 0 or (step == 1 and index != target)]
    assert state.ncon == len(sources)
    np.testing.assert_array_equal(contacts.geom[:, 1], [mjm.geom(f'ball{index}').id for index in sources])
    np.testing.assert_array_equal(contacts.efc_address < 0, [index == target for index in sources])
    forces = np.empty((state.ncon, 6))
    for record in range(state.ncon):
        mujoco.mj_contactForce(mjm, state, record, forces[record])
    active = forces[contacts.efc_address >= 0, 0]
    assert np.all(active > 0) and np.unique(active).size == active.size
    for capacity in (3, 4):
        count = min(capacity, state.ncon)
        positions = state.sensor(f'geom{capacity}').data.reshape(capacity, 7)
        readings = state.sensor(f'force{capacity}').data.reshape(capacity, 3)
        np.testing.assert_array_equal(positions[:count, 1:4], contacts.pos[:count])
        np.testing.assert_array_equal(readings[:count], forces[:count, :3])
        np.testing.assert_array_equal(positions[count:], 0)
        np.testing.assert_array_equal(readings[count:], 0)


def _witness_borrow(mjm, state, model, data, target):
    slots = slot_of_contact(mjm, state, model)
    starts = make_constraint_layout(model).contact_efc_address[slots]
    assert np.all(starts >= 0)
    neighbor = target - 1 if target else 1
    rows = np.flatnonzero(state.efc_id == neighbor)
    assert rows.size and rows[0] == state.contact.efc_address[neighbor]
    reserved = starts[target] + np.arange(rows.size)
    assert not data.efc_active[0, reserved].any()
    active, values = data.efc_active.copy(), data.efc_force.copy()
    active[0, reserved] = True
    values[0, reserved] = state.efc_force[rows]
    wrong = force.run(model, data.replace(efc_active=active, efc_force=values))
    start = mjm.sensor('force4').adr[0] + 3 * target
    borrowed = wrong.sensordata[0, start:start + 3]
    expected = state.sensor('force4').data.reshape(4, 3)
    np.testing.assert_array_equal(expected[target], 0)
    testing.assert_fields({'sensordata': borrowed}, {'sensordata': expected[neighbor]}, 'sensor_acc', dtype=data.dtype)
    assert borrowed[0] > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('target', [0, 1, 2, 3], ids=['first', 'middle', 'last-kept', 'first-cut'])
@pytest.mark.parametrize('nenv', [1, 3])
def test_unreduced_detect_only(monkeypatch, dtype, cone, target, nenv):
    from tests.support.mujoco_reference import mjref

    mjm = _model(cone)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    states = [mujoco.MjData(mjm) for _ in range(nenv)]
    previous = np.full((nenv, mjm.nsensordata), np.nan, dtype=dtype)
    previous[:, [0, -1]] = [101, 202]
    for step in range(3):
        for env, state in enumerate(states):
            _frame(mjm, state, dtype, (target + env) % 4, step, env)
        data = loader.put_data(mjm, states, model, dtype)
        _check_contacts(mjm, states, model, data)
        previous.flags.writeable = False
        frame = geometry.run(model, data.replace(sensordata=previous))
        result = force.run(model, frame).sensordata
        for capacity in (3, 4):
            for kind, segment in [('geom', 'sensor_pos'), ('force', 'sensor_acc')]:
                name = f'{kind}{capacity}'
                sensor = mjm.sensor(name)
                start = sensor.adr[0]
                actual = result[:, start:start + sensor.dim[0]]
                expected = np.stack([state.sensor(name).data for state in states])
                testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, segment, dtype=dtype)
                records = actual.reshape(nenv, capacity, -1)
                np.testing.assert_array_equal(records[:, states[0].ncon:], 0)
                if step == 0 and kind == 'force':
                    for env in range(nenv):
                        record = (target + env) % 4
                        if record < capacity:
                            np.testing.assert_array_equal(records[env, record], 0)
        np.testing.assert_array_equal(result[:, [0, -1]], previous[:, [0, -1]])
        if step == 0:
            _witness_borrow(mjm, states[0], model, frame, target)
        previous = result
