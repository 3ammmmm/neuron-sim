import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sphere_sphere import reference as narrowphase_sphere_sphere
from neuron_sim.contact.slots.capped_contact_import.reference import capped_contact_import
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.slots.test_capped_contact_import import _model


def _frame(mjm, model, poses, dtype, candidate):
    from tests.support.mujoco_reference import mjref

    sources, packed = [], []
    inputs = loader.make_data(model, len(poses), dtype)
    for env, pose in enumerate(poses):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(pose, dtype=dtype)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
        inputs.geom_xpos[env] = source.geom_xpos
        inputs.geom_xmat[env] = source.geom_xmat.reshape(-1, 3, 3)
        rows = mjref.contacts(mjm, source)
        rows['cand'] = np.array([candidate[*row.geom, row.dim] for row in source.contact], dtype=np.int32)
        packed.append(rows)
    points = narrowphase_sphere_sphere.candidates(model, inputs)
    candidates = {name: getattr(points, 'cand_' + name) for name in ('dist', 'pos', 'frame')}
    candidates['active'] = points.cand_dist < make_contact_params(model).includemargin
    return sources, packed, candidates


def _check_slots(source, env, layout, fixed_dim, candidate, before, data, address):
    fixed = sorted((index, key) for key, index in candidate.items() if key[2] == fixed_dim)
    by_key = {(*row.geom, row.dim): row for row in source.contact}
    assert len(by_key) == source.ncon
    expected = [None] * layout.ncon_max
    for slot, (_, key) in zip(np.flatnonzero(layout.contact_dim == fixed_dim), fixed, strict=True):
        expected[slot] = by_key.get(key)

    ranked = sorted((row for row in source.contact if row.dim != fixed_dim), key=lambda row: row.dist)
    selected = set()
    for slot, row in zip(np.flatnonzero(layout.contact_dim != fixed_dim), ranked, strict=False):
        if data.dtype == np.float32:
            band = 16 * np.finfo(np.float32).eps * abs(row.dist)
            legal = [item for item in ranked if abs(item.dist - row.dist) <= band
                     and np.array_equal(item.geom, data.contact_geom[env, slot])]
            assert len(legal) == 1
            row = legal[0]
        assert tuple(row.geom) not in selected
        selected.add(tuple(row.geom))
        expected[slot] = row

    assert data.ncon[env] == sum(row is not None for row in expected)
    for slot, row in enumerate(expected):
        saved = ('geom', 'friction', 'solref', 'solreffriction', 'solimp')
        if row is None:
            want = {key: getattr(before, 'contact_' + key)[env, slot] for key in saved}
            want.update(cand=-1, dim=layout.contact_dim[slot], dist=CONTACT_INACTIVE_DIST, includemargin=0.,
                        pos=np.zeros(3), frame=np.zeros((3, 3)), efc_address=-1)
        else:
            want = {key: getattr(row, key) for key in (*saved, 'dist', 'includemargin', 'pos', 'dim', 'efc_address')}
            want.update(cand=candidate[*row.geom, row.dim], frame=row.frame.reshape(3, 3))
        actual = {key: getattr(data, 'contact_' + key)[env, slot] for key in want if key != 'efc_address'}
        actual['efc_address'] = address[env, slot]
        actual['active'] = actual['cand'] >= 0
        want['active'] = row is not None
        testing.assert_fields({'contact_' + key: value for key, value in actual.items()},
                              {'contact_' + key: value for key, value in want.items()},
                              'narrowphase_sphere_sphere', dtype=data.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed_dim,capped_dim', [(3, 1), (1, 3)], ids=['capped-first', 'fixed-first'])
@pytest.mark.parametrize('scenario', ['exchange', 'cutoff-tie', 'retire-refill'])
def test_mixed_group_forward_records(monkeypatch, dtype, fixed_dim, capped_dim, scenario):
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    mjm.pair_dim[:] = (fixed_dim, capped_dim, capped_dim, fixed_dim, capped_dim)
    mjm.jnt_axis[4] = (-1, 0, 0)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    capped = np.flatnonzero(layout.contact_dim == capped_dim)
    assert len(candidate) == 5 and len(capped) == 2 and layout.ncon_max == 4

    first = (1.5, 1.03, 1.18, 1.08, 1.10)
    swapped = (1.5, 1.10, 1.03, 1.08, 1.18)
    if scenario == 'exchange':
        stationary = (1.5, 1.18, 1.10, 1.08, 1.03)
        frames = [(first, stationary), (swapped, stationary)]
    elif scenario == 'cutoff-tie':
        frames = [((1.5, 1.03, 1.10, 1.08, 1.10),), (swapped,)]
    else:
        frames = [((1.08, *first[1:]),), ((1.5,) * 5,), (first,)]
    data = loader.make_data(model, len(frames[0]), dtype)
    for poses in frames:
        sources, packed, candidates = _frame(mjm, model, poses, dtype, candidate)
        before = data
        data, address = uncapped_contact_import(data, layout, fixed_dim, candidates, packed)
        data, address = capped_contact_import(data, packed, capped[0], len(capped), capped_dim, address)
        for env, source in enumerate(sources):
            assert source.ncon == sum(height < 1.25 for height in poses[env])
            _check_slots(source, env, layout, fixed_dim, candidate, before, data, address)
