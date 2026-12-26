# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: fixed-slot row matching; per-contact transpose products.
"""Compare mixed fixed-slot force contributions with compact C Jacobian products."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.solver.core.solver_final_generalized_force import final_generalized_force
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model
from tests.constraint.contact_rows.test_pyramid_slot_rows_behaviour_2 import _assemble as pyramid_rows
from tests.constraint.contact_rows.test_pyramid_slot_rows_behaviour_2 import _match
from tests.constraint.contact_rows.test_elliptic_slot_finish_behaviour_2 import _assemble as elliptic_rows
from tests.support.contact.contact_import_env import _prepare


def _check_force(actual, expected, dtype):
    testing.assert_fields({'qfrc_constraint': actual}, {'qfrc_constraint': expected},
                          'solve_cg@training', dtype=dtype)


def _check_frame(mjm, source, rows, owners, spans, frame):
    order = np.argsort(mjm.pair_dim, kind='stable')
    pairs = np.column_stack((mjm.pair_geom1, mjm.pair_geom2))[order]
    indices = np.arange(source.nefc)
    multipliers = ((indices + 1)**2 + frame * .375 + 32 * (indices % 2 == 0)).astype(rows.dtype)
    source.efc_force[:] = multipliers
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    force = np.full_like(rows.efc_force, -37)
    active = np.zeros_like(rows.efc_active)
    contributions = np.zeros((len(pairs), mjm.nv), rows.dtype)
    expected = np.zeros_like(contributions, dtype=np.float64)
    for record, contact in enumerate(source.contact):
        slot, = np.flatnonzero((pairs == contact.geom).all(axis=1))
        kind = source.efc_type[contact.efc_address]
        compact = np.flatnonzero((source.efc_type == kind) & (source.efc_id == record))
        start, stop = spans[slot]
        np.testing.assert_array_equal(np.arange(start, stop), compact)
        np.testing.assert_array_equal(owners[0, compact], slot)
        fixed = np.flatnonzero((rows.efc_type[0] == kind) & (rows.efc_id[0] == slot) & rows.efc_active[0])
        assert len(fixed) == len(compact)
        active[0, fixed] = True
        force[0, fixed] = multipliers[start:stop]
        testing.assert_fields({'efc_force': force[0, fixed]}, {'efc_force': source.efc_force[compact]},
                              'solve_cg@training', dtype=rows.dtype)
        testing.assert_fields({'efc_J': rows.efc_J[0, fixed]}, {'efc_J': jac[compact]},
                              'constraint_assemble', dtype=rows.dtype)
        contributions[slot] = rows.efc_J[0, fixed].T @ force[0, fixed]
        isolated = np.zeros(source.nefc)
        isolated[compact] = source.efc_force[compact]
        mujoco.mj_mulJacTVec(mjm, source, expected[slot], isolated)
        selected = rows.efc_active & (rows.efc_id == slot)
        _check_force(final_generalized_force(force, selected, rows.efc_J)[0], expected[slot], rows.dtype)
    np.testing.assert_array_equal(active, rows.efc_active)
    np.testing.assert_array_equal(spans[rows.contact_cand[0] < 0], -1)
    assert active.sum() == source.nefc
    total = np.zeros(mjm.nv)
    if source.nefc:
        mujoco.mj_mulJacTVec(mjm, source, total, source.efc_force)
    _check_force(contributions, expected, rows.dtype)
    _check_force(contributions.sum(axis=0), total, rows.dtype)
    _check_force(final_generalized_force(force, rows.efc_active, rows.efc_J)[0], total, rows.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('normal_first', [True, False], ids=['normal-first', 'friction-first'])
def test_mixed_force(monkeypatch, dtype, dim, cone, normal_first):
    dims = (1, dim, 1) if normal_first else (dim, 1, dim)
    mjm = _model(dims)
    mjm.dof_frictionloss[:] = 0
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    mjm.opt.cone = getattr(mujoco.mjtCone, 'mjCONE_' + cone.upper())
    mjm.pair_friction[:] = np.arange(1, 4)[:, None] * [.73, .42, .31, .24, .17]
    mjm, source, model, _ = _prepare(monkeypatch, mjm, dtype)
    starts = []
    for frame, count in enumerate((3, 2, 3, 0)):
        source.qpos[2::7] = np.where(np.arange(3) < 3 - count, .5, [.19, .21, .17]).astype(dtype)
        mujoco.mj_forward(mjm, source)
        np.testing.assert_array_equal(source.contact.dim, dims[3 - count:])
        data, address, owners = contact_import_env(model, loader.make_data(model, 1, dtype), source)
        _match(mjm, source, model, data)
        data.cdof[0] = source.cdof
        data.subtree_com[0] = source.subtree_com
        if cone == 'pyramidal':
            rows, spans = pyramid_rows(model, data, address, source.nefc)
        else:
            intervals = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
            rows = elliptic_rows(mjm, model, source, data, address, owners, intervals)
            spans = intervals[0]
        _check_frame(mjm, source, rows, owners, spans, frame)
        if count:
            last, = np.flatnonzero(data.contact_geom[0, :, 1] == mjm.geom('ball2').id)
            starts.append(spans[last, 0])
    assert starts[0] == starts[2] > starts[1]
