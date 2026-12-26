import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map

MODEL = '''<mujoco><default><geom contype="0" conaffinity="0"/></default><worldbody>
  <geom name="box" type="box" pos="0 0 2" size=".09 .07 .05"/>
  <body><freejoint/><geom name="cap" type="capsule" size=".06 .10"/></body>
  <geom name="cyl" type="cylinder" pos="2 0 0" size=".2 .3"/>
  <body pos="2.25 0 0"><joint type="slide"/><geom name="ball" size=".1"/></body></worldbody>
  <contact><pair geom1="cap" geom2="box"/><pair geom1="ball" geom2="cyl"/></contact></mujoco>'''
POSE = {'two': (.035, 0, 2.10, .5, .5, .5, .5), 'one': (0, 0, 2.18, 1, 0, 0, 0),
        'tie': (.10, .08, 2.16, 1, 0, 0, 0), 'empty': (0, 0, 3, 1, 0, 0, 0)}


def _scene(dtype, states):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(MODEL)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(states), dtype)
    contacts = []
    for env, state in enumerate(states):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray((*POSE[state], float(state == 'empty')), dtype=dtype)
        mujoco.mj_kinematics(mjm, source)
        for name in ('geom_xpos', 'geom_xmat'):
            values = getattr(source, name)
            values[:] = values.astype(dtype)
            target = getattr(data, name)[env]
            target[:] = values.reshape(target.shape)
        mujoco.mj_collision(mjm, source)
        records = mjref.contacts(mjm, source)
        if env % 2 and state == 'two':
            records = {key: values[[1, 0, 2]] for key, values in records.items()}
        contacts.append(records)
    result = contact_assemble.run(model, data)
    candidates = {key: getattr(result, 'cand_' + key) for key in ('pos', 'dist', 'frame')}
    candidates['active'] = candidates['dist'] < make_contact_params(model.cast(dtype)).includemargin
    return mjm, make_contact_layout(model), candidates, contacts


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('states', [('two',), ('one',), ('one', 'two', 'empty'), ('tie',), ('empty',)],
                         ids=['double', 'single', 'mixed', 'tie', 'empty'])
def test_mixed_width(monkeypatch, dtype, states):
    mjm, layout, candidates, contacts = _scene(dtype, states)
    to_slot, to_record = mixed_width_slot_map(layout, 3, candidates, contacts)
    capacity = max(len(records['dim']) for records in contacts)
    assert to_slot.shape == (len(states), capacity) and to_record.shape == (len(states), 3)
    assert to_slot.dtype == to_record.dtype == np.int32
    cap_pair = [mjm.geom(name).id for name in ('cap', 'box')]
    ball_pair = [mjm.geom(name).id for name in ('ball', 'cyl')]
    cap_interval, ball_interval = range(2), range(2, 3)
    for env, (state, records) in enumerate(zip(states, contacts, strict=True)):
        cap = np.flatnonzero(np.all(records['geom'] == cap_pair, axis=1))
        ball = np.flatnonzero(np.all(records['geom'] == ball_pair, axis=1))
        assert len(cap) == {'one': 1, 'empty': 0}.get(state, 2)
        assert ball.tolist() == ([] if state == 'empty' else [len(cap)])
        assert len(cap) + len(ball) == len(records['dim']) and np.all(records['active'])
        if state == 'two':
            cap = cap[np.argsort(records['pos'][cap, 0])]
            assert records['pos'][cap[0], 0] < records['pos'][cap[1], 0]
        if state == 'tie':
            for field in ('pos', 'dist', 'frame'):
                np.testing.assert_array_equal(*records[field][cap])
        orders = [cap, cap[::-1]] if state == 'tie' and dtype == np.float32 else [cap]
        legal = []
        for order in orders:
            forward, inverse = np.full(capacity, -1), np.full(3, -1)
            for interval, rows in ((cap_interval, order), (ball_interval, ball)):
                slots = interval[:len(rows)]
                forward[rows], inverse[list(slots)] = slots, rows
            legal.append((forward, inverse))
        assert any(np.array_equal(to_slot[env], fwd) and np.array_equal(to_record[env], inv) for fwd, inv in legal), (
            to_slot[env], to_record[env], legal)
