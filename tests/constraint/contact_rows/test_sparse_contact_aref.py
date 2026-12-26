"""Replay sparse rows with independently constructed plane-sphere contact inputs."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.constraint.core.constraint_limit_joint import reference as constraint_limit_joint
from neuron_sim.types import ConstraintType


def _scene(cone, dtype):
    bodies = ''.join(f'<body pos="{slot} 0 .25"><freejoint/><geom name="ball{slot}" size=".25"/></body>'
                     for slot in range(4))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{slot}" condim="{dim}" gap=".03125"/>'
                    for slot, dim in enumerate((3, 4, 4, 6)))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}" jacobian="sparse" timestep=".001953125"/>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom type="plane" name="floor" size="5 1 .25"/>
      <body><joint type="slide" range="-1 1"/><geom size=".1"/></body>{bodies}</worldbody>
      <contact>{pairs}</contact></mujoco>''')
    assert mujoco.mj_isSparse(mjm)
    for slot in range(4):
        mjm.pair_margin[slot] = dtype(.006 + .002 * slot)
        mjm.pair_solref[slot] = np.array([.016 + .012 * slot, .75 + .1 * slot], dtype)
        mjm.pair_solimp[slot] = np.array([.25 + .2 * slot, .95, .08, .47, 2], dtype)
    mjm.pair_solreffriction[1] = np.array([.072, 1.1], dtype)
    for field in (mjm.pair_friction, mjm.jnt_solref, mjm.jnt_solimp):
        field[:] = field.astype(dtype)
    return mjm


def _contacts(mjm, model, data, sources):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    centers = data.qpos[:, 1:].reshape(data.nenv, 4, 7)[..., :3]
    dist = centers[..., 2] - data.dtype.type(.25)
    detected = dist < mjm.pair_margin.astype(data.dtype) + mjm.pair_gap.astype(data.dtype)
    data.contact_cand[:] = np.where(detected, np.arange(4), -1)
    data.contact_geom[:] = np.column_stack((mjm.pair_geom1, mjm.pair_geom2))
    data.contact_dim[:] = mjm.pair_dim
    data.contact_dist[:] = dist
    data.contact_pos[:] = centers
    data.contact_pos[..., 2] = dist / 2
    data.contact_frame[:] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    data.contact_includemargin[:] = mjm.pair_margin
    for field in ('friction', 'solref', 'solreffriction', 'solimp'):
        getattr(data, 'contact_' + field)[:] = getattr(mjm, 'pair_' + field)
    data.ncon[:] = detected.sum(axis=1)
    records = [mjref.contacts(mjm, source) for source in sources]
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, record)
                  for source, record in zip(sources, records, strict=True)]
    match = metrics.match_contacts(mjm, records, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True,
                                   pointwise=data.dtype == np.float64, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    assert match.count == np.count_nonzero(dist < data.contact_includemargin)


def _order(source, rows, env, kind):
    limit = np.flatnonzero(rows.efc_active[env] & (rows.efc_type[env] == ConstraintType.LIMIT_JOINT))
    order = list(limit)
    slots = {tuple(rows.contact_geom[env, slot]): slot for slot in np.flatnonzero(rows.contact_cand[env] >= 0)}
    assert len(slots) == source.ncon
    for record, contact in enumerate(source.contact):
        slot = slots.pop(tuple(contact.geom))
        fixed = np.flatnonzero((rows.efc_type[env] == kind) & (rows.efc_id[env] == slot))
        compact = np.flatnonzero((source.efc_type == kind) & (source.efc_id == record))
        if contact.efc_address < 0:
            assert not compact.size and not rows.efc_active[env, fixed].any()
            continue
        assert contact.efc_address == len(order)
        np.testing.assert_array_equal(compact, contact.efc_address + np.arange(len(fixed)))
        order.extend(fixed)
    order = np.asarray(order, dtype=int)
    np.testing.assert_array_equal(np.sort(order), np.flatnonzero(rows.efc_active[env]))
    np.testing.assert_array_equal(rows.efc_type[env, order], source.efc_type)
    return order


def _frame(mjm, sources, dtype, writer, kind):
    model = loader.put_model(mjm).cast(dtype)
    layout = make_constraint_layout(model)
    data = loader.make_data(model, len(sources), dtype)
    data.efc_type[:], data.efc_id[:] = layout.efc_type, layout.efc_id
    for env, source in enumerate(sources):
        mujoco.mj_fwdPosition(mjm, source)
        mujoco.mj_referenceConstraint(mjm, source)
        for name in ('qpos', 'qvel', 'cdof', 'subtree_com'):
            getattr(data, name)[env] = getattr(source, name)
    _contacts(mjm, model, data, sources)
    rows = writer.run(model, constraint_limit_joint.run(model, data))
    jacobian = np.zeros_like(rows.efc_J)
    orders = []
    for env, source in enumerate(sources):
        order = _order(source, rows, env, kind)
        orders.append(order)
        velocity = np.empty(source.nefc, dtype)
        for row, fixed in enumerate(order):
            start = source.efc_J_rowadr[row]
            span = slice(start, start + source.efc_J_rownnz[row])
            columns = source.efc_J_colind[span]
            values = source.efc_J[span].astype(dtype)
            jacobian[env, fixed, columns] = values
            velocity[row] = values @ data.qvel[env, columns]
        if order.size:
            testing.assert_fields({'efc_J': rows.efc_J[env, order], 'efc_vel': velocity},
                                  {'efc_J': jacobian[env, order], 'efc_vel': source.efc_vel},
                                  'constraint_assemble', dtype=dtype)
    result = constraint_assemble.finish(model, rows.replace(efc_J=jacobian))
    assert result.efc_aref.dtype == dtype
    np.testing.assert_array_equal(result.efc_aref[~rows.efc_active], 0)
    for env, order in enumerate(orders):
        if order.size:
            _check(result.efc_aref[env, order], sources[env].efc_aref)
    return result


def _check(actual, expected):
    testing.assert_fields({'efc_aref': actual}, {'efc_aref': expected}, 'constraint_assemble', dtype=actual.dtype)


@pytest.mark.parametrize('cone,writer,kind', [
    ('pyramidal', constraint_contact_pyramidal, ConstraintType.CONTACT_PYRAMIDAL),
    ('elliptic', constraint_contact_elliptic, ConstraintType.CONTACT_ELLIPTIC),
])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('change', ['velocity', 'solref', 'solimp', 'slots', 'limit'])
def test_sparse_contact_aref(monkeypatch, cone, writer, kind, dtype, change):
    mjm = _scene(cone, dtype)
    source = mujoco.MjData(mjm)
    source.qpos[0] = 1.125
    source.qpos[3::7] = np.array([.27, .239, .247, .5], dtype)
    source.qvel[:] = np.linspace(-.83, 1.17, mjm.nv).astype(dtype)
    sources = [source]
    if change == 'limit':
        full, empty = mujoco.MjData(mjm), mujoco.MjData(mjm)
        full.qpos[0] = 1
        empty.qpos[3::7] = .5
        sources.extend([full, empty])
    before = _frame(mjm, sources, dtype, writer, kind)
    np.testing.assert_array_equal(source.contact.efc_address[:2], [-1, 1])
    if change == 'velocity':
        source.qvel[mjm.jnt_dofadr[2] + 2] = dtype(1.35)
    elif change in ('solref', 'solimp'):
        field = getattr(mjm, 'pair_' + change)
        field[[1, 2]] = field[[2, 1]]
    elif change == 'slots':
        source.qpos[3::7] = np.array([.27, .5, .247, .239], dtype)
    else:
        source.qpos[0] = 0
    after = _frame(mjm, sources, dtype, writer, kind)
    active = after.efc_active[0] & (after.efc_type[0] == kind)
    owners = after.efc_id[0]
    np.testing.assert_array_equal(np.unique(owners[active]), [2, 3] if change == 'slots' else [1, 2])
    if change == 'limit':
        assert source.contact.efc_address[1] == 0
        assert full.ncon == 4 and empty.ncon == empty.nefc == 0
    if change in ('velocity', 'limit', 'slots'):
        other = active & (owners == 2)
        np.testing.assert_array_equal(before.efc_aref[0, other], after.efc_aref[0, other])
    if change in ('solref', 'solimp', 'velocity'):
        np.testing.assert_array_equal(before.efc_J, after.efc_J)
        for slot in ([1] if change == 'velocity' else [1, 2]):
            target = active & (owners == slot)
            record, = np.flatnonzero(source.contact.geom[:, 1] == mjm.geom(f'ball{slot}').id)
            compact = (source.efc_type == kind) & (source.efc_id == record)
            with pytest.raises(AssertionError, match='^efc_aref: '):
                _check(before.efc_aref[0, target], source.efc_aref[compact])
