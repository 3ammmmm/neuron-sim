import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.slots.capped_contact_import.reference import capped_contact_import

FIELDS = ('geom', 'dist', 'pos', 'frame', 'friction', 'solref', 'solreffriction', 'solimp', 'includemargin', 'dim')


def _model():
    axes = ('0 0 1', '1 0 0', '0 1 0', '0 0 1', '1 0 0')
    bodies = ''.join(f'<body><joint type="slide" axis="{axis}"/><geom name="ball{idx}" size=".25"/></body>'
                     for idx, axis in enumerate(axes))
    pairs = ''.join(f'<pair geom1="base" geom2="ball{idx}" condim="{dim}"/>'
                    for idx, dim in enumerate((1, 3, 3, 3, 6)))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
      <custom><numeric name="max_contact_points" data="2"/></custom><worldbody>
      <geom name="base" size="1"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    for idx in range(model.npair):
        tag = idx + 1
        model.pair_friction[idx] = (tag + np.arange(5)) / 16
        model.pair_solref[idx] = [tag / 32, 1 + tag / 32]
        model.pair_solreffriction[idx] = [tag / 64, 1 + tag / 64]
        model.pair_solimp[idx] = [.5 + tag / 32, .75 + tag / 32, tag / 128, .5, 2]
        model.pair_margin[idx] = tag / 256
    return model


def _source(model, depths, dtype):
    source = mujoco.MjData(model)
    source.qpos[:] = 1 + np.asarray((0, *depths, 0), dtype=dtype) / 16
    mujoco.mj_forward(model, source)
    return source


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('poses,swap', [
    ([(8, 1, 8), (8, 8, 8)], False),
    ([(8, 2, 1)], False),
    ([(3, 1, 2), (8, 2, 8)], False),
    ([(3, 1, 2), (1, 2, 3)], True),
    ([(2, 1, 2)], False),
], ids=['underfull-and-empty', 'exact', 'overflow', 'depth-only-swap', 'cutoff-tie'])
def test_capped_import(dtype, poses, swap, monkeypatch):
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.contact_dim, [1, 3, 3, 6])
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    sources = [_source(mjm, pose, dtype) for pose in poses]
    nenv = len(poses)
    data = loader.make_data(model, nenv, dtype)
    address = np.tile([17, 29, 37, 41], (nenv, 1)).astype(np.int32)
    for field in (*FIELDS, 'cand'):
        target = getattr(data, 'contact_' + field)
        target[:] = np.arange(target.size).reshape(target.shape) + 1
    data.flags[:] = 1
    data.ncon[:] = 4
    counter = flags.counter_index('contact_overflow')
    data.overflow_count[:, counter] = 7

    for step in range(1 + swap):
        contacts = []
        for pose, source in zip(poses, sources, strict=True):
            if step:
                other = _source(mjm, pose[::-1], dtype)
                np.testing.assert_array_equal(source.contact.geom, other.contact.geom)
                source.contact.dist[:] = other.contact.dist
            table = {field: getattr(source.contact, field).copy() for field in (*FIELDS, 'efc_address')}
            table['cand'] = np.array([candidate[*row.geom, row.dim] for row in source.contact], dtype=np.int32)
            contacts.append(table)
        before, old_address = data, address
        for field in (*FIELDS, 'cand', 'efc_address'):
            array = address if field == 'efc_address' else getattr(data, 'contact_' + field)
            array.setflags(write=False)
        data, address = capped_contact_import(before, contacts, 1, 2, 3, old_address)
        for env, source in enumerate(sources):
            ranked = sorted((row for row in source.contact if row.dim == 3), key=lambda row: row.dist)
            count = min(2, len(ranked))
            dropped = len(ranked) - count
            assert data.ncon[env] == 2 + count
            assert data.overflow_count[env, counter] == 7 + (step + 1) * dropped
            assert data.flags[env] == 1 | (int(dropped > 0) << flags.bit('CONTACT_OVERFLOW'))
            for field in (*FIELDS, 'cand', 'efc_address'):
                current = address if field == 'efc_address' else getattr(data, 'contact_' + field)
                prior = old_address if field == 'efc_address' else getattr(before, 'contact_' + field)
                np.testing.assert_array_equal(current[env, [0, 3]], prior[env, [0, 3]])
            for offset in range(2):
                slot = offset + 1
                if offset < count:
                    row = ranked[offset]
                    if dtype == np.float32 and len(ranked) > count and row.dist == ranked[count].dist:
                        legal = [item for item in ranked if item.dist == row.dist
                                 and np.array_equal(item.geom, data.contact_geom[env, slot])]
                        assert len(legal) == 1
                        row = legal[0]
                    want = {field: getattr(row, field) for field in FIELDS}
                    want.update(frame=row.frame.reshape(3, 3), cand=candidate[*row.geom, row.dim],
                                efc_address=row.efc_address)
                else:
                    want = {field: getattr(before, 'contact_' + field)[env, slot]
                            for field in ('geom', 'friction', 'solref', 'solreffriction', 'solimp')}
                    want.update(cand=-1, dim=3, efc_address=-1, includemargin=0., dist=CONTACT_INACTIVE_DIST,
                                pos=np.zeros(3), frame=np.zeros((3, 3)))
                actual = {'contact_' + field: getattr(data, 'contact_' + field)[env, slot]
                          for field in (*FIELDS, 'cand')}
                actual['contact_efc_address'] = address[env, slot]
                testing.assert_fields(actual, {'contact_' + field: value for field, value in want.items()},
                                      'contact_assemble', dtype=dtype)
