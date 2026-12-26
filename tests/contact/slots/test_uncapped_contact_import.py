import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.slots import uncapped_contact_import as importer
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.contact.slots.test_mixed_width_slot_map import MODEL, POSE

PARAMS = ('friction', 'includemargin', 'solref', 'solreffriction', 'solimp')


def _scene(monkeypatch, dtype, nenv):
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string(MODEL)
    for pair in range(mjm.npair):
        tag = pair + 1
        mjm.pair_margin[pair] = tag / 2048
        mjm.pair_friction[pair] = (tag + np.arange(5)) / 8
        mjm.pair_solref[pair] = [tag / 32, 1 + tag / 8]
        mjm.pair_solreffriction[pair] = [tag / 16, 1 + tag / 4]
        mjm.pair_solimp[pair] = [.5, .75, tag / 128, .5, 2]
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    return mjm, model, layout, loader.make_data(model, nenv, dtype)


def _frame(mjm, model, states, dtype):
    from tests.support.mujoco_reference import mjref

    poses = loader.make_data(model, len(states), dtype)
    sources, records = [], []
    for env, state in enumerate(states):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray((*POSE[state], float(state == 'empty')), dtype=dtype)
        mujoco.mj_kinematics(mjm, source)
        for field in ('geom_xpos', 'geom_xmat'):
            value = getattr(source, field)
            target = getattr(poses, field)[env]
            target[:] = value.reshape(target.shape)
            value[:] = target.reshape(value.shape)
        mujoco.mj_collision(mjm, source)
        mujoco.mj_makeConstraint(mjm, source)
        sources.append(source)
        packed = mjref.contacts(mjm, source)
        if state == 'two':
            packed = {key: values[[1, 0, 2]] for key, values in packed.items()}
        records.append(packed)
    assembled = contact_assemble.run(model, poses)
    candidates = {key: getattr(assembled, 'cand_' + key) for key in ('dist', 'pos', 'frame')}
    candidates['active'] = candidates['dist'] < make_contact_params(model).includemargin
    return candidates, records, sources


def _check_env(mjm, template, data, address, env, source, state):
    cap = tuple(mjm.geom(name).id for name in ('cap', 'box'))
    ball = tuple(mjm.geom(name).id for name in ('ball', 'cyl'))
    caps = [row for row in source.contact if tuple(row.geom) == cap]
    balls = [row for row in source.contact if tuple(row.geom) == ball]
    assert len(caps) == {'one': 1, 'empty': 0}.get(state, 2)
    assert len(balls) == int(state != 'empty')
    assert data.ncon[env] == source.ncon == len(caps) + len(balls)
    if balls:
        np.testing.assert_array_equal(source.contact[len(caps)].geom, ball)
    if state == 'two':
        caps.sort(key=lambda row: row.pos[0])
        assert caps[0].pos[0] < caps[1].pos[0]
    if state == 'tie':
        for name in ('dist', 'pos', 'frame'):
            np.testing.assert_array_equal(getattr(caps[0], name), getattr(caps[1], name))
        if data.dtype == np.float32 and address[env, 0] == caps[1].efc_address:
            caps.reverse()
    rows = [None, None, None]
    rows[:len(caps)] = caps
    if balls:
        rows[2] = balls[0]
    for slot, row in enumerate(rows):
        if row is None:
            want = {key: getattr(template, 'contact_' + key)[env, slot] for key in (*PARAMS, 'geom')}
            want.update(cand=-1, dist=CONTACT_INACTIVE_DIST, pos=np.zeros(3), frame=np.zeros((3, 3)),
                        includemargin=0., dim=3, efc_address=-1)
        else:
            want = {key: getattr(row, key) for key in (*PARAMS, 'geom', 'dim', 'dist', 'pos', 'efc_address')}
            want.update(cand=slot, frame=row.frame.reshape(3, 3))
            assert row.efc_address >= 0
        expected = {'contact_' + key: value for key, value in want.items()}
        actual = {key: getattr(data, key)[env, slot] for key in expected if key != 'contact_efc_address'}
        actual['contact_efc_address'] = address[env, slot]
        segment = 'narrowphase_capsule_box' if slot < 2 else 'narrowphase_sphere_cylinder'
        testing.assert_fields(actual, expected, segment, dtype=data.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('frames', [
    [('two',), ('one',), ('empty',), ('two',)],
    [('two', 'empty'), ('one', 'two'), ('two', 'one')],
    [('tie',)], [('empty',)],
], ids=['retire-reactivate', 'swap-envs', 'tie', 'all-empty'])
def test_current_frame(monkeypatch, dtype, frames):
    mjm, model, layout, data = _scene(monkeypatch, dtype, len(frames[0]))
    for states in frames:
        candidates, records, sources = _frame(mjm, model, states, dtype)
        template = data
        data, address = importer.uncapped_contact_import(template, layout, 3, candidates, records)
        for env, (source, state) in enumerate(zip(sources, states, strict=True)):
            _check_env(mjm, template, data, address, env, source, state)


def test_stale_map_misidentifies_ball(monkeypatch):
    mjm, model, layout, data = _scene(monkeypatch, np.float64, 2)
    candidates, records, _ = _frame(mjm, model, ('one', 'two'), data.dtype)
    old = importer.mixed_width_slot_map(layout, 3, candidates, records)
    candidates, records, sources = _frame(mjm, model, ('two', 'two'), data.dtype)
    monkeypatch.setattr(importer, 'mixed_width_slot_map', lambda *args: old)
    wrong, _ = importer.uncapped_contact_import(data, layout, 3, candidates, records)
    ball = next(row for row in sources[0].contact if row.geom[0] == mjm.geom('ball').id)
    with pytest.raises(AssertionError, match='contact_geom'):
        testing.assert_fields({'contact_geom': wrong.contact_geom[0, 2]}, {'contact_geom': ball.geom},
                              'narrowphase_sphere_cylinder')
