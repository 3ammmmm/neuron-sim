import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_plane_sphere import reference as narrowphase_plane_sphere
from neuron_sim.constraint.contact_rows.elliptic_slot_rows import elliptic_slot_rows
from tests.constraint.contact_rows.test_elliptic_slot_finish_behaviour_3 import _scene


def _source(mjm, dtype, env, dim):
    source = mujoco.MjData(mjm)
    heights = source.qpos.reshape(-1, 7)[:, 2]
    heights[0] = .23 + env / 100000
    if dim == 'tie':
        heights[1:] = (.232, .21, .24, .24)
    else:
        heights[1 if dim == 3 else 3] = .222
    source.qpos[:] = source.qpos.astype(dtype)
    mujoco.mj_forward(mjm, source)
    return source


def _import(mjm, model, data, sources):
    from tests.support.mujoco_reference import mjref

    layout = make_contact_layout(model)
    candidates = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    packed = []
    types = np.full((data.nenv, max(source.nefc for source in sources)), -1, np.int32)
    ids = np.full_like(types, -1)
    for env, source in enumerate(sources):
        data.geom_xpos[env] = source.geom_xpos
        data.geom_xmat[env] = source.geom_xmat.reshape(-1, 3, 3)
        records = mjref.contacts(mjm, source)
        records['cand'] = np.array([candidates[*row.geom, row.dim] for row in source.contact], np.int32)
        packed.append(records)
        types[env, :source.nefc] = source.efc_type
        ids[env, :source.nefc] = source.efc_id
    points = narrowphase_plane_sphere.candidates(model, data)
    fields = dict(dist=points.cand_dist, pos=points.cand_pos, frame=points.cand_frame,
                  active=points.cand_dist < make_contact_params(model).includemargin)
    return contact_row_identity(data, layout, 3, 6, fields, packed, types, ids)


def _jacobians(mjm, sources, data):
    jac = np.zeros((2, 2, *data.contact_dim.shape, mjm.nv, 3), data.dtype)
    for env, slot in np.argwhere(data.contact_cand >= 0):
        point = data.contact_pos[env, slot].astype(np.float64)
        for side, geom in enumerate(data.contact_geom[env, slot]):
            linear, angular = np.empty((2, 3, mjm.nv))
            mujoco.mj_jac(mjm, sources[env], linear, angular, point, mjm.geom_bodyid[geom])
            jac[side, :, env, slot] = linear.T, angular.T
    return jac


def _reference(mjm, model, sources, data, address, owners):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    expected, replay = [], []
    starts = np.full_like(address, -1)
    slots = np.full_like(owners, -1)
    jac = np.zeros((*owners.shape, mjm.nv))
    for env, source in enumerate(sources):
        records = mjref.contacts(mjm, source)
        if data.dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records))
        fixed = np.flatnonzero(records['dim'] == 3)
        capped = np.flatnonzero(records['dim'] == 6)
        ranked = capped[np.argsort(records['dist'][capped], kind='stable')]
        if len(ranked) == 3:
            assert records['dist'][ranked[0]] < records['dist'][ranked[1]] == records['dist'][ranked[2]]
            if data.dtype == np.float32 and np.array_equal(data.contact_geom[env, 3], records['geom'][ranked[2]]):
                ranked[1], ranked[2] = ranked[2], ranked[1]
        kept = np.concatenate((fixed, ranked[:2]))
        expected.append({name: value[kept] for name, value in records.items()})
        fixed_slots = records['geom'][fixed, 1] - mjm.geom('b0').id
        kept_slots = [*fixed_slots, *range(2, 2 + len(ranked[:2]))]
        for record, slot in zip(kept, kept_slots, strict=True):
            contact = source.contact[record]
            rows = np.flatnonzero((source.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC) &
                                  (source.efc_id == record))
            np.testing.assert_array_equal(rows, contact.efc_address + np.arange(contact.dim))
            np.testing.assert_array_equal(data.contact_geom[env, slot], contact.geom)
            assert data.contact_dim[env, slot] == contact.dim
            starts[env, slot] = contact.efc_address
            slots[env, rows] = slot
            jac[env, rows] = source.efc_J.reshape(-1, mjm.nv)[rows]
    got = loader.get_data(model, data)
    match = metrics.match_contacts(mjm, expected, got, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(data.dtype).name, data.dtype, params=True, pointwise=True,
                                   replay=replay or None)
    assert all(item.ok for item in match.results), [item.line() for item in match.results if not item.ok]
    np.testing.assert_array_equal(data.contact_cand >= 0, starts >= 0)
    np.testing.assert_array_equal(address, starts)
    return slots, jac


def _generate(data, dims, address, points, shape):
    return elliptic_slot_rows(np.full(shape, np.nan, data.dtype), data.contact_frame, dims, address,
                              data.contact_cand >= 0, *points[0], *points[1])


def _check(rows, owners, slots, jac):
    active = slots >= 0
    np.testing.assert_array_equal(~np.isnan(rows), np.broadcast_to(active[..., None], rows.shape), err_msg='row span')
    testing.assert_fields(dict(efc_id=owners, efc_J=rows[active]), dict(efc_id=slots, efc_J=jac[active]),
                          'constraint_contact_elliptic', dtype=rows.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,tail', [(1, 3), (1, 6), (1, 'tie'), (129, 3), (129, 6)])
def test_imported_rotational_rows(monkeypatch, dtype, nenv, tail):
    from tests.support.mujoco_reference import mjref

    mjm = _scene(2)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, nenv, dtype)
    first = 6 if tail == 3 else 3
    sources = [_source(mjm, dtype, env, first) for env in range(nenv - 1)]
    for dim in ([first, tail] if nenv > 1 else [tail]):
        batch = [*sources, _source(mjm, dtype, 128, dim)]
        if dim != 'tie':
            np.testing.assert_array_equal(batch[-1].contact.dim, [3, dim])
        data, address, owners = _import(mjm, model, data, batch)
        slots, jac = _reference(mjm, model, batch, data, address, owners)
        points = _jacobians(mjm, batch, data)
        rows = _generate(data, data.contact_dim, address, points, jac.shape)
        _check(rows, owners, slots, jac)
        if nenv > 1 and dim == tail:
            valid = data.contact_cand >= 0
            wrong = data.contact_dim.copy()
            wrong[-1, valid[-1]] = data.contact_dim[0, valid[0]]
            faulty = _generate(data, wrong, address, points, jac.shape)
            delta = np.isfinite(faulty).all(axis=-1).astype(int) - (slots >= 0)
            np.testing.assert_array_equal(delta[:-1], 0)
            np.testing.assert_array_equal(delta[-1, :-3], 0)
            np.testing.assert_array_equal(delta[-1, -3:], np.sign(first - tail))
            with pytest.raises(AssertionError, match='row span'):
                _check(faulty, owners, slots, jac)
