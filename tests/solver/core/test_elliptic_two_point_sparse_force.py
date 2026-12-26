# Copyright 2021 DeepMind Technologies Limited
# Copyright 2025 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c, src/engine/engine_core_util.c (MuJoCo 4.1.0).
# Changes: per-point CSR blocks; isolate elliptic wrenches.
"""Compare per-point sparse transpose products and fixed-slot assembly with the same C frame."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.contact.convex_ccd.narrowphase_capsule_convex import reference as narrowphase_capsule_convex
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness
from tests.constraint.contact_rows.test_elliptic_pair_point_jacobian import _check, _match


def _frame(mjm, initial, capsule, pose, load, dtype):
    source = mujoco.MjData(mjm)
    source.qpos[:] = initial
    start = mjm.jnt_qposadr[mjm.body_jntadr[mjm.geom_bodyid[capsule]]]
    if pose == 'single':
        source.qpos[start:start + 7] = [.03, -.02, 2.175, 1, 0, 0, 0]
    elif pose == 'empty':
        source.qpos[start + 2] = 2.3
    elif pose == 'shifted':
        source.qpos[start:start + 3] = [.055, .025, 2.095]
    source.qpos[:] = source.qpos.astype(dtype)
    if load == 'solved':
        source.qvel[:] = np.linspace(-.4, .5, mjm.nv).astype(dtype)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == {'single': 1, 'empty': 0}.get(pose, 2)
    assert source.nefc == sum(source.contact.dim)
    if source.ncon == 2:
        assert np.array_equal(*source.contact.pos) == (pose == 'tie')
    if load == 'solved':
        addresses = source.contact.efc_address
        assert np.all(source.efc_force[addresses] > 0)
        tangents = source.efc_force[addresses[:, None] + np.array([1, 2])]
        assert np.all(tangents != 0) and not np.array_equal(*tangents)
        return source

    loads = np.array([[7, 2, -3, .25, -.5, .75], [11, -4, 1, -.75, .375, .5]], dtype=dtype)
    if load == 'first':
        loads[1] = 0
    elif load == 'second':
        loads[0] = 0
    elif load == 'torque':
        loads[:, :3] = 0
    elif load == 'offset':
        loads[:, 3:] = 0
    for index, contact in enumerate(source.contact):
        address = contact.efc_address
        source.efc_force[address:address + contact.dim] = loads[index, :contact.dim]
    return source


def _reference(source, force):
    result = np.zeros(source.model.nv)
    mujoco.mj_mulJacTVec(source.model, source, result, force.astype(np.float64))
    return result


def _force_check(actual, expected, dtype):
    testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': expected},
                          'solve_cg@training', model='primitives', dtype=dtype)


def _sparse_block(source, rows):
    block = np.zeros((len(rows), source.model.nv))
    for local, row in enumerate(rows):
        start = source.efc_J_rowadr[row]
        stop = start + source.efc_J_rownnz[row]
        assert 0 <= start < stop <= source.nJ
        columns = source.efc_J_colind[start:stop]
        assert np.all(np.diff(columns) > 0) and np.any(np.diff(columns) > 1)
        assert 0 <= columns[0] and columns[-1] < source.model.nv
        block[local, columns] = source.efc_J[start:stop]
    return block


def _point_force(source, index, rows, block, force, load):
    wrench = np.empty(6)
    mujoco.mj_contactForce(source.model, source, index, wrench)
    np.testing.assert_array_equal(wrench[:len(rows)], source.efc_force[rows])
    np.testing.assert_array_equal(wrench[len(rows):], 0)
    weights = wrench[:len(rows)].astype(force.dtype)
    selected = np.zeros_like(force)
    selected[rows] = force[rows]
    expected = _reference(source, selected)
    offset = weights[:3] @ block[:3]
    torque = weights[3:] @ block[3:]
    if len(rows) > 3:
        selected[rows[3:]] = 0
        _force_check(offset, _reference(source, selected), force.dtype)
        selected[rows[:3]] = 0
        selected[rows[3:]] = force[rows[3:]]
        _force_check(torque, _reference(source, selected), force.dtype)
        for body in source.model.geom_bodyid[source.contact[index].geom]:
            start = source.model.body_dofadr[body]
            np.testing.assert_array_equal(torque[start:start + 3], 0)
            rotation = slice(start + 3, start + 6)
            if load in ('both', 'offset'):
                assert np.any(offset[rotation])
            if load in ('both', 'torque'):
                assert np.any(torque[rotation])
    _force_check(offset + torque, expected, force.dtype)
    return offset + torque, weights, expected


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('case', ['first', 'second', 'both', 'solved', 'tie', 'batch'])
def test_sparse_point_force(monkeypatch, dtype, dim, case):
    witness = build_witness(dtype, tied=case == 'tie')
    mjm = witness.mjm
    mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    mjm.geom_condim[:] = dim
    assert mujoco.mj_isSparse(mjm)
    pair = witness.source.contact.geom[0]
    slots = np.flatnonzero(witness.row_at_slot >= 0)
    assert len(slots) == 2 and slots[0] > 0
    cases = [('double', case)]
    if case == 'tie':
        cases = [('tie', 'both')]
    elif case == 'batch':
        cases = [('single', 'first'), ('shifted', 'solved'), ('empty', 'both'), ('double', 'second')]
        if dim > 3:
            cases.extend([('double', 'torque'), ('shifted', 'offset')])
    sources = [_frame(mjm, witness.source.qpos, pair[0], pose, load, dtype) for pose, load in cases]
    model = loader.put_model(mjm).cast(dtype)
    inputs = loader.make_data(model, len(cases), dtype)
    for name in ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com'):
        target = getattr(inputs, name)
        target[:] = np.stack([getattr(source, name) for source in sources]).reshape(target.shape)
    contacts = narrowphase_capsule_convex.run(model, broadphase.run(model, inputs))
    matches = _match(mjm, sources, contacts)
    result = constraint_contact_elliptic.run(model, contacts)
    layout = make_constraint_layout(model)
    active = np.zeros_like(result.efc_active)
    fixed_force = np.full_like(result.efc_force, np.nan)
    references = []
    for env, source in enumerate(sources):
        pose, load = cases[env]
        mapping = matches[env]
        assert sorted(mapping) == list(slots[:source.ncon])
        assert sorted(mapping.values()) == list(range(source.ncon))
        force = source.efc_force.astype(dtype)
        total = np.zeros(mjm.nv, dtype=dtype)
        for slot, index in mapping.items():
            if dtype == np.float64 or pose != 'tie':
                assert index == witness.row_at_slot[slot]
            contact = source.contact[index]
            np.testing.assert_array_equal(contact.geom, pair)
            assert contact.dim == dim and 0 <= contact.efc_address <= source.nefc - dim
            rows = contact.efc_address + np.arange(contact.dim)
            np.testing.assert_array_equal(source.efc_id[rows], index)
            np.testing.assert_array_equal(source.efc_type[rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
            fixed = layout.contact_efc_address[slot] + np.arange(contact.dim)
            np.testing.assert_array_equal(layout.efc_id[fixed], slot)
            active[env, fixed] = True
            block = _sparse_block(source, rows)
            _check(result.efc_J[env, fixed], block)
            contribution, weights, expected = _point_force(source, index, rows, block.astype(dtype), force, load)
            _force_check(weights @ result.efc_J[env, fixed], expected, dtype)
            fixed_force[env, fixed] = weights
            total += contribution
        references.append(_reference(source, force))
        _force_check(total, references[-1], dtype)
        if load == 'solved':
            _force_check(total, source.qfrc_constraint, dtype)
    np.testing.assert_array_equal(result.efc_active, active)
    np.testing.assert_array_equal(result.efc_J[~active], 0)
    actual = final_generalized_force(fixed_force, result.efc_active, result.efc_J)
    _force_check(actual, np.stack(references), dtype)
