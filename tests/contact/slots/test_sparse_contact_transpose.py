# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: selected CSR rows.
"""Check fixed-slot force exchange against both C Jacobian storage modes."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from tests.support.contact.fixed_contact_to_dense_record import _check_export, fixed_contact_to_dense_record
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.solver.core.test_capped_detect_only_force_reference import _check_contacts
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_mixed_width_slot_map_behaviour_3 import _contacts
from tests.contact.slots.test_mixed_group_forward_records import _frame


def sparse_contact_transpose(nv, rowadr, rownnz, colind, values, rows, force):
    """Accumulate selected original CSR rows with one compact multiplier per selected row."""
    result = np.zeros(nv, dtype=force.dtype)
    for row, weight in zip(rows, force, strict=True):
        start = rowadr[row]
        stop = start + rownnz[row]
        assert 0 <= start <= stop <= len(values)
        columns = colind[start:stop]
        assert np.all((0 <= columns) & (columns < nv)) and np.all(np.diff(columns) > 0)
        result[columns] += values[start:stop] * weight
    return result


def _scene(storage, fixed, capped, gap, dtype):
    from tests.support.mujoco_reference import mjref

    bodies, pairs = [], []
    for index, dim in enumerate((fixed, capped, capped, fixed, capped)):
        lateral = '<joint axis="1 0 0"/>' if index == 2 else ''
        bodies.append(f'<body><joint/>{lateral}<geom name="ball{index}" size=".25"/></body>')
        pairs.append(f'<pair geom1="base" geom2="ball{index}" condim="{dim}"/>')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="{storage}" solver="CG"/>
        <default><joint type="slide" axis="0 0 1"/><geom contype="0" conaffinity="0"/></default>
        <custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><body><joint/><geom name="base" size="1"/></body>{''.join(bodies)}</worldbody>
        <contact>{''.join(pairs)}</contact></mujoco>''')
    if gap:
        mjm.pair_margin[[1, 2, 4]] = .15625
        mjm.pair_margin[1], mjm.pair_gap[1] = .015625, .125
    return mjref.round_model_f32(mjm) if dtype == np.float32 else mjm


def _check_force(actual, expected, dtype):
    assert actual.dtype == dtype
    testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': expected}, 'solve_cg@training', dtype=dtype)


def _product(source, rows):
    weights = np.zeros(source.nefc)
    weights[rows] = source.efc_force[rows]
    result = np.zeros(source.model.nv)
    mujoco.mj_mulJacTVec(source.model, source, result, weights)
    return result


def _verify(sparse, dense, keep, data, env, constraints, address, owners, previous, hole):
    dtype = data.dtype
    nv = sparse.model.nv
    for name in ('efc_id', 'efc_type'):
        np.testing.assert_array_equal(getattr(sparse, name), getattr(dense, name))
    np.testing.assert_array_equal(sparse.contact.geom, dense.contact.geom)
    np.testing.assert_array_equal(sparse.contact.efc_address, dense.contact.efc_address)
    rows = np.flatnonzero(np.isin(sparse.efc_id, keep))
    np.testing.assert_array_equal(np.flatnonzero(owners >= 0), rows)
    slots = owners[rows]
    dest = constraints.contact_efc_address[slots] + rows - address[slots]
    np.testing.assert_array_equal(np.sort(dest), np.flatnonzero(data.efc_active[env]))
    np.testing.assert_array_equal(constraints.efc_id[dest], slots)
    np.testing.assert_array_equal(constraints.efc_type[dest], sparse.efc_type[rows])
    jac = dense.efc_J[:dense.nefc * nv].reshape(dense.nefc, nv)
    if rows.size:
        testing.assert_fields({'efc_J': data.efc_J[env, dest]}, {'efc_J': jac[rows]},
                              'constraint_contact_pyramidal', dtype=dtype)
        shared = jac[rows, 0] * dense.efc_force[rows]
        assert np.unique(dense.efc_id[rows[shared != 0]]).size >= 2
    if rows.size < sparse.nefc:
        assert np.any(sparse.efc_force[owners < 0])
    data.efc_force[env].fill(np.nan)
    for record in keep:
        original = np.flatnonzero(sparse.efc_id == record)
        slot, = np.flatnonzero(np.all(data.contact_geom[env] == sparse.contact.geom[record], axis=1)
                               & (data.contact_cand[env] >= 0))
        np.testing.assert_array_equal(address[slot], sparse.contact.efc_address[record])
        fixed = np.flatnonzero((constraints.efc_id == slot) & data.efc_active[env])
        assert fixed.size == original.size
        data.efc_force[env, fixed] = sparse.efc_force[original]
    force = data.efc_force[env, dest]
    np.testing.assert_array_equal(force, sparse.efc_force[rows].astype(dtype))
    values = sparse.efc_J[:sparse.nJ].astype(dtype)
    columns = sparse.efc_J_colind[:sparse.nJ].copy()

    def transpose(indices, weights):
        return sparse_contact_transpose(nv, sparse.efc_J_rowadr, sparse.efc_J_rownnz, indices, values, rows, weights)

    actual = transpose(columns, force)
    expected = _product(sparse, rows)
    _check_force(actual, expected, dtype)
    _check_force(actual, _product(dense, rows), dtype)
    _check_force(jac[rows].astype(dtype).T @ dense.efc_force[rows].astype(dtype), expected, dtype)
    if previous is not None:
        assert previous.shape == columns.shape and np.any(previous != columns)
        stale = transpose(previous, force)
        with pytest.raises(AssertionError, match='qfrc_constraint'):
            _check_force(stale, expected, dtype)
    if hole:
        padded = np.zeros_like(data.efc_force[env])
        padded[:sparse.nefc] = sparse.efc_force
        assert np.any(dest != rows)
        with pytest.raises(AssertionError, match='qfrc_constraint'):
            _check_force(transpose(columns, padded[dest]), expected, dtype)
    return columns, expected


HOLE = (0, 1.5, 1.20, 1.5, 0, 1.08, 1.5)
SWAP = (0, 1.5, 1.5, 1.5, 0, 1.08, 1.20)
FULL = (0, 1.13, 1.03, 1.16, 0, 1.08, 1.5)
EMPTY = (0, 1.5, 1.5, 1.5, 0, 1.5, 1.5)
CUT = (0, 1.5, 1.18, 1.03, .0625, 1.08, 1.10)
TIE = (0, 1.5, 1.10, 1.03, 0, 1.08, 1.10)
GAP = (0, 1.5, 1.29, 1.32, 0, 1.08, 1.36)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('fixed,capped', [(3, 6), (6, 3)])
@pytest.mark.parametrize('frames', [(HOLE, SWAP), (FULL, EMPTY), (CUT,), (TIE,), (GAP,)],
                         ids=['swap', 'full-empty', 'cut', 'tie', 'detect'])
def test_sparse_contact_transpose(monkeypatch, dtype, fixed, capped, frames):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    sparse, dense = [_scene(storage, fixed, capped, frames == (GAP,), dtype) for storage in ('sparse', 'dense')]
    assert mujoco.mj_isSparse(sparse) and not mujoco.mj_isSparse(dense)
    model = loader.put_model(sparse).cast(dtype)
    layout = make_contact_layout(model)
    constraints = make_constraint_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    data = loader.make_data(model, 2 if frames[0] == HOLE else 1, dtype)
    previous = None
    for pose in frames:
        sources, packed, points = _frame(sparse, model, [pose, HOLE][:data.nenv], dtype, candidate)
        types = np.stack([source.efc_type for source in sources])
        ids = np.stack([source.efc_id for source in sources])
        data, address, owners = contact_row_identity(data, layout, fixed, capped, points, packed, types, ids)
        groups = [_group(layout, sources, data, dim, fixed) for dim in (fixed, capped)]
        maps = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
        exports = fixed_contact_to_dense_record(data, address, *maps)
        for env, source in enumerate(sources):
            data.cdof[env], data.subtree_com[env] = source.cdof, source.subtree_com
        data = constraint_contact_pyramidal.run(model, data)
        expected = []
        for env, (source, exported) in enumerate(zip(sources, exports, strict=True)):
            other = mujoco.MjData(dense)
            other.qpos[:] = source.qpos
            mujoco.mj_forward(dense, other)
            if pose in (CUT, TIE, GAP):
                geom = data.contact_geom[env, layout.contact_dim == capped]
                check = _check_contacts if pose == GAP else _check_export
                keep = check(sparse, source, exported, capped, geom, dtype, metrics.Tolerances.load())
            else:
                keep = np.arange(source.ncon)
                assert source.ncon == (4 if pose == FULL else 0 if pose == EMPTY else 2)
                exported['contact_solreffriction'] = data.contact_solreffriction[env, maps[1][env, keep]]
                _contacts(sparse, source, mjref.contacts(sparse, source), exported, dtype)
            np.testing.assert_array_equal(np.flatnonzero(maps[1][env] >= 0), keep)
            np.testing.assert_array_equal(owners[env], maps[1][env, source.efc_id])
            columns, result = _verify(source, other, keep, data, env, constraints, address[env], owners[env],
                                      previous if pose == SWAP and env == 0 else None, pose == HOLE)
            if pose == HOLE and env == 0:
                previous = columns
            expected.append(result)
        _check_force(final_generalized_force(data.efc_force, data.efc_active, data.efc_J), np.stack(expected), dtype)
