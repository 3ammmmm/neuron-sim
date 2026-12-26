# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
# Changes: fixed-slot Jacobian probes.
"""Compare independently assembled C Jacobians by contact pair and candidate slot."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model
from tests.constraint.contact_rows.test_elliptic_slot_finish_behaviour import _match
from tests.support.contact.contact_import_env import _prepare

NORMAL = mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS
FRICTION = mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF


def _products(mjm, source):
    probes = np.vstack((np.eye(mjm.nv), source.qvel))
    result = np.empty((len(probes), source.nefc))
    for vector, output in zip(probes, result, strict=True):
        mujoco.mj_mulJacVec(mjm, source, output, vector)
    return result[:-1].T, result[-1]


def _compare(actual, expected, dtype):
    np.testing.assert_array_equal(actual['efc_J'] != 0, expected['efc_J'] != 0)
    testing.assert_fields(actual, expected, 'constraint_assemble', dtype=dtype)


def _frame(mjm, model, source, batch, env, writer):
    data, address, owners = contact_import_env(model, loader.make_data(model, 1, batch.dtype), source)
    mapping = _match(mjm, source, data)
    data.cdof[0], data.subtree_com[0] = source.cdof, source.subtree_com
    layout = make_constraint_layout(model)
    rows = writer.run(model, data)
    jacobian, velocity = _products(mjm, source)
    prefix = np.flatnonzero(source.efc_type == FRICTION)
    np.testing.assert_array_equal(prefix, np.arange(source.nf))
    np.testing.assert_array_equal(owners[0, prefix], source.efc_id[prefix])
    np.testing.assert_array_equal(batch.efc_id[env, prefix], source.efc_id[prefix])
    np.testing.assert_array_equal(batch.efc_type[env, prefix], FRICTION)
    order = np.argsort(mjm.pair_dim, kind='stable')
    pairs = np.column_stack((mjm.pair_geom1, mjm.pair_geom2))[order]
    expected_active = np.zeros(layout.nefc_max, bool)
    expected_address = np.full(len(pairs), -1)
    blocks = {}
    for record, contact in enumerate(source.contact):
        slot, = np.flatnonzero((pairs == contact.geom).all(axis=1))
        assert mapping[slot] == record and data.contact_cand[0, slot] == order[slot]
        assert contact.dim == data.contact_dim[0, slot] == mjm.pair_dim[order[slot]]
        expected_address[slot] = contact.efc_address
        kind = source.efc_type[contact.efc_address]
        compact = np.flatnonzero((source.efc_type == kind) & (source.efc_id == record))
        fixed = np.flatnonzero((layout.efc_type == kind) & (layout.efc_id == slot))
        assert len(compact) == len(fixed) > 0
        np.testing.assert_array_equal(compact, contact.efc_address + np.arange(len(fixed)))
        np.testing.assert_array_equal(owners[0, compact], slot)
        expected_active[fixed] = True
        if kind == NORMAL:
            normal, _, _ = frictionless_slot_row(model, data, slot)
            rows.efc_J[0, fixed] = normal
            rows.efc_active[0, fixed] = True

        host_slot, = np.flatnonzero((batch.contact_geom[env] == contact.geom).all(axis=1))
        host = np.flatnonzero(batch.efc_active[env] & (batch.efc_type[env] == kind) &
                              (batch.efc_id[env] == host_slot))
        expected = {'efc_J': jacobian[compact], 'efc_vel': velocity[compact]}
        block = batch.efc_J[env, host]
        actual = {'efc_J': block, 'efc_vel': block @ batch.qvel[env]}
        _compare(actual, expected, batch.dtype)
        rebuilt = rows.efc_J[0, fixed]
        testing.assert_fields({'efc_J': rebuilt, 'efc_vel': rebuilt @ batch.qvel[env]}, expected,
                              'constraint_assemble', dtype=batch.dtype)
        blocks[tuple(contact.geom), slot, kind] = actual
    np.testing.assert_array_equal(address[0], expected_address)
    np.testing.assert_array_equal(data.contact_cand[0] >= 0, expected_address >= 0)
    np.testing.assert_array_equal(rows.efc_active[0], expected_active)
    assert expected_active.sum() + len(prefix) == source.nefc == batch.efc_active[env].sum()
    return blocks


def _run(monkeypatch, dims, cone, dtype, prefix, sparse):
    mjm = _model(dims)
    mjm.opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE if sparse else mujoco.mjtJacobian.mjJAC_DENSE
    mjm.opt.cone = getattr(mujoco.mjtCone, 'mjCONE_' + cone.upper())
    mjm.pair_friction[:] = np.arange(1, 4)[:, None] * [.73, .42, .31, .24, .17]
    mjm.dof_frictionloss[prefix:] = 0
    mjm, _, model, _ = _prepare(monkeypatch, mjm, dtype)
    assert bool(mujoco.mj_isSparse(mjm)) == sparse
    sources = []
    for count in (3, 2, 0):
        source = mujoco.MjData(mjm)
        heights = np.array([.19, .21, .17], dtype=dtype)
        if count == 2:
            heights[dims.index(dims[-1])] = .5
        elif not count:
            heights[:] = .5
        source.qpos[2::7] = heights
        if count == 2:
            source.qvel[:] = np.linspace(-.87, 1.34, mjm.nv).astype(dtype)
        mujoco.mj_forward(mjm, source)
        assert source.ncon == count and source.nf == prefix
        if count:
            assert source.contact[0].efc_address == prefix
        if sparse and count:
            assert source.efc_J.size == source.efc_J_rownnz.sum() < source.nefc * mjm.nv
        elif not sparse:
            assert source.efc_J.size >= source.nefc * mjm.nv
        sources.append(source)
    batch = loader.put_data(mjm, sources, model, dtype)
    writer = constraint_contact_pyramidal if cone == 'pyramidal' else constraint_contact_elliptic
    return [_frame(mjm, model, source, batch, env, writer) for env, source in enumerate(sources)]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('normal_first', [True, False], ids=['normal-first', 'friction-first'])
def test_jacobian_storage(monkeypatch, dtype, cone, dim, normal_first):
    dims = (1, dim, dim) if normal_first else (dim, 1, dim)
    baseline = None
    for prefix in (0, 2):
        dense = _run(monkeypatch, dims, cone, dtype, prefix, False)
        sparse = _run(monkeypatch, dims, cone, dtype, prefix, True)
        if baseline is None:
            baseline = dense
        for left, right, original in zip(dense, sparse, baseline, strict=True):
            assert left.keys() == right.keys() == original.keys()
            for key in left:
                _compare(left[key], right[key], dtype)
                if prefix:
                    _compare(left[key], original[key], dtype)
