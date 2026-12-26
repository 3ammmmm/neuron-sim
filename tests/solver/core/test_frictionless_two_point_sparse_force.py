"""Compare two capsule/box point loads, fixed rows and C Jacobian products."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from neuron_sim.primitives.support.reference import apply_ft
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness
from tests.contact.slots.test_sparse_contact_transpose import sparse_contact_transpose
from tests.constraint.contact_rows.test_frictionless_pair_normal_rows import _assemble, _check_slots, _match


def _check_force(actual, expected, dtype):
    testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': expected},
                          'solve_cg@training', model='primitives', dtype=dtype)


def _product(source, rows, force):
    weights = np.zeros(source.nefc)
    weights[rows] = force
    result = np.empty(source.model.nv)
    mujoco.mj_mulJacTVec(source.model, source, result, weights)
    return result


def _check_jacobian(source, rows, fixed_jac, bodies):
    model = source.model
    reference = np.stack([_product(source, rows, unit) for unit in np.eye(2)])
    rotation = model.body_dofadr[bodies[0]] + np.arange(3, 6)
    assert np.any(reference[0, rotation] * reference[1, rotation] < 0)
    testing.assert_fields({'efc_J': fixed_jac}, {'efc_J': reference}, 'constraint_assemble', dtype=fixed_jac.dtype)
    if not mujoco.mj_isSparse(model):
        np.testing.assert_array_equal(source.efc_J.reshape(-1, model.nv)[rows], reference)
        return
    support = np.sort(np.concatenate([model.body_dofadr[body] + np.arange(model.body_dofnum[body])
                                      for body in bodies]))
    assert support.size < model.nv
    for row, expected in zip(rows, reference, strict=True):
        start = source.efc_J_rowadr[row]
        stop = start + source.efc_J_rownnz[row]
        assert 0 <= start < stop <= source.nJ
        columns = source.efc_J_colind[start:stop]
        values = source.efc_J[start:stop]
        np.testing.assert_array_equal(columns, support)
        np.testing.assert_array_equal(columns[values != 0], np.flatnonzero(expected))
        np.testing.assert_array_equal(values, expected[columns])


def _transpose(source, rows, force, *, nonzero_only=False):
    model = source.model
    if mujoco.mj_isSparse(model):
        rowadr, rownnz = source.efc_J_rowadr, source.efc_J_rownnz
        columns, values = source.efc_J_colind[:source.nJ], source.efc_J[:source.nJ]
        if nonzero_only:
            keep = np.flatnonzero(values)
            assert 0 < keep.size < source.nJ
            starts = keep.searchsorted(rowadr)
            rownnz = keep.searchsorted(rowadr + rownnz) - starts
            rowadr, columns, values = starts, columns[keep], values[keep]
        return sparse_contact_transpose(model.nv, rowadr, rownnz, columns, values.astype(force.dtype), rows, force)
    return source.efc_J.reshape(-1, model.nv)[rows].astype(force.dtype).T @ force


def _point_force(model, data, bodies, points, force):
    torque = np.zeros_like(force)
    first, second = (apply_ft(model, data, force, torque, points, np.repeat(body, 2)) for body in bodies)
    return second - first


@pytest.mark.parametrize('nenv', [1, 2])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('storage', ['dense', 'sparse'])
@pytest.mark.parametrize('case', ['first', 'second', 'both', 'swapped', 'solved'])
def test_two_point_force(monkeypatch, nenv, dtype, storage, case):
    witness = build_witness(dtype)
    mjm = witness.mjm
    mjm.opt.jacobian = getattr(mujoco.mjtJacobian, 'mjJAC_' + storage.upper())
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    assert mujoco.mj_isSparse(mjm) == (storage == 'sparse')
    mjm.geom_condim[:] = 1
    pair = witness.source.contact.geom[0]
    bodies = mjm.geom_bodyid[pair]
    mjm.geom_margin[pair[0]] = dtype(.005)
    position = mjm.jnt_qposadr[mjm.body_jntadr[bodies[0]]]
    rotation = mjm.body_dofadr[bodies[0]] + np.arange(3, 6)
    sources = []
    for lateral, height in ((0, 2.10), (.015625, 2.09375))[:nenv]:
        source = mujoco.MjData(mjm)
        source.qpos[:] = witness.source.qpos
        source.qpos[position + 1:position + 3] = np.array([lateral, height], dtype=dtype)
        mujoco.mj_forward(mjm, source)
        assert source.ncon == source.nefc == 2 and np.all(source.contact.dim == 1)
        assert np.all(source.contact.geom == pair) and np.all(source.efc_force > 0)
        assert np.any(source.contact.pos[0] != source.contact.pos[1])
        sources.append(source)
    if nenv > 1:
        assert np.any((sources[0].efc_J != 0) != (sources[1].efc_J != 0))

    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, len(sources), dtype)
    for name in ('cdof', 'subtree_com', 'geom_xpos', 'geom_xmat'):
        field = getattr(data, name)
        field[:] = np.stack([getattr(source, name) for source in sources]).reshape(field.shape)
    data = contact_assemble.run(model, data)
    mappings = _match(mjm, model, data, sources)
    layout = make_constraint_layout(model)
    _assemble(model, data, layout)
    data.efc_force.fill(np.nan)
    expected, points, vectors = [], [], []
    for env, source in enumerate(sources):
        fixed = _check_slots(witness, layout, data, data, env, source, mappings[env])
        rows = source.contact.efc_address
        np.testing.assert_array_equal(np.sort(rows), np.arange(2))
        np.testing.assert_array_equal(source.efc_id[rows], np.arange(2))
        dest = fixed[rows]
        _check_jacobian(source, rows, data.efc_J[env, dest], bodies)
        loads = np.array([3.25 + env, 9.5 + 2 * env], dtype=dtype)
        if case == 'first':
            loads[1] = 0
        elif case == 'second':
            loads[0] = 0
        elif case == 'swapped':
            loads = loads[::-1]
        elif case == 'solved':
            loads = source.efc_force[rows].astype(dtype)
        data.efc_force[env, dest] = loads
        force = data.efc_force[env, dest]
        want = source.qfrc_constraint.copy() if case == 'solved' else _product(source, rows, loads)
        expected.append(want)
        actual = _transpose(source, rows, force)
        _check_force(actual, want, dtype)
        if storage == 'sparse':
            _check_force(_transpose(source, rows, force, nonzero_only=True), want, dtype)
        np.testing.assert_array_equal(actual[want == 0], 0)
        slots = layout.efc_id[dest]
        points.append(data.contact_pos[env, slots])
        vectors.append(data.contact_frame[env, slots, 0] * force[:, None])
        if case in ('both', 'swapped'):
            swapped = _product(source, rows, loads[::-1])
            assert np.any(actual[rotation] * swapped[rotation] < 0)
            with pytest.raises(AssertionError, match='qfrc_constraint'):
                _check_force(_transpose(source, rows[[0, 0]], force), want, dtype)

    expected = np.stack(expected)
    _check_force(final_generalized_force(data.efc_force, data.efc_active, data.efc_J), expected, dtype)
    points, vectors = np.stack(points), np.stack(vectors)
    _check_force(_point_force(model, data, bodies, points, vectors), expected, dtype)
    if case in ('both', 'swapped'):
        with pytest.raises(AssertionError, match='qfrc_constraint'):
            _check_force(_point_force(model, data, bodies, points[:, [0, 0]], vectors), expected, dtype)
