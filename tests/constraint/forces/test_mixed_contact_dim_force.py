# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c, src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: fixed-slot row matching; per-contact transpose products.
"""Exercise mixed compact rows with stale storage, independent C identities and isolated loads."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model
from tests.constraint.contact_rows.test_pyramid_slot_rows_behaviour_2 import _assemble as pyramid_rows
from tests.constraint.contact_rows.test_pyramid_slot_rows_behaviour_2 import _match
from tests.constraint.contact_rows.test_elliptic_slot_finish_behaviour_2 import _assemble as elliptic_rows
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_mixed_dimension_constraint_force import _check_force
from tests.support.contact.contact_import_env import _prepare

ORDERS = [(1, 3, 6), (6, 1, 4), (4, 3, 1)]


def _frames(monkeypatch, dims, cone, dtype):
    mjm = _model(dims)
    mjm.dof_frictionloss[:] = 0
    mjm.opt.solver = mujoco.mjtSolver.mjSOL_CG
    mjm.opt.cone = getattr(mujoco.mjtCone, 'mjCONE_' + cone.upper())
    mjm.pair_friction[:] = np.arange(1, 4)[:, None] * [.73, .42, .31, .24, .17]
    mjm, source, model, initial = _prepare(monkeypatch, mjm, dtype)
    jac = initial.efc_J[0].copy()
    force = initial.efc_force[0].copy()
    frames = []
    for step, present in enumerate(((0, 1, 2), (1, 2), (2,), (), (0, 1, 2))):
        source.qpos[2::7] = np.asarray([.17 + .021 * body if body in present else .5 for body in range(3)], dtype)
        mujoco.mj_forward(mjm, source)
        np.testing.assert_array_equal(source.contact.dim, np.asarray(dims)[list(present)])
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
        indices = np.arange(source.nefc)
        force[:source.nefc] = (indices + 1)**2 + step * .375 + 32 * (indices % 2 == 0)
        source.efc_force[:] = force[:source.nefc]
        expected = np.full(len(force), -1, np.int32)
        for record, contact in enumerate(source.contact):
            slot, = np.flatnonzero((data.contact_geom[0] == contact.geom).all(axis=1))
            kind = source.efc_type[contact.efc_address]
            compact = np.flatnonzero((source.efc_type == kind) & (source.efc_id == record))
            fixed = np.flatnonzero(rows.efc_active[0] & (rows.efc_type[0] == kind) & (rows.efc_id[0] == slot))
            np.testing.assert_array_equal(compact, np.arange(*spans[slot]))
            np.testing.assert_array_equal(owners[0, compact], slot)
            assert len(compact) == len(fixed)
            expected[compact] = slot
            jac[compact] = rows.efc_J[0, fixed]
        assert np.all(expected[:source.nefc] >= 0)
        testing.assert_fields({'efc_J': jac[:source.nefc]}, {'efc_J': source.efc_J.reshape(-1, model.nv)},
                              'constraint_assemble', dtype=dtype)
        selections = [None, *range(source.ncon)] if step == 4 else [None]
        for selected in selections:
            cand, starts, identity = data.contact_cand[0].copy(), address[0].copy(), expected.copy()
            loads = source.efc_force.copy()
            if selected is not None:
                excluded = np.arange(len(cand)) != selected
                if selected == 0:
                    cand[excluded] = -1
                else:
                    starts[excluded] = -1
                identity[identity != selected] = -1
                loads[identity[:source.nefc] < 0] = 0
            reference = np.zeros(model.nv)
            if source.nefc:
                mujoco.mj_mulJacTVec(mjm, source, reference, loads)
            active = identity >= 0
            numpy_ref = jac[active].T @ force[active]
            _check_force(numpy_ref, reference, dtype)
            inputs = cand, data.contact_dim[0].copy(), starts, jac.copy(), force.copy()
            frames.append((inputs, identity, numpy_ref, reference))
    return model, frames


def _check(outputs, batch):
    from tests.support import kernel_contract_checks as _testing

    owners, active, force = (field.reshape(-1, field.shape[2])[:len(batch)] for field in outputs)
    expected, numpy_ref, reference = (np.stack(column) for column in zip(*(frame[1:] for frame in batch), strict=True))
    np.testing.assert_array_equal(owners, expected)
    np.testing.assert_array_equal(active, expected >= 0)
    np.testing.assert_array_equal(force[(expected < 0).all(axis=1)], 0)
    _check_force(force, reference, np.float32)
    _testing.assert_kernel_fields('solve_cg@training', '*', {'qfrc_constraint': force}, {'qfrc_constraint': numpy_ref})


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dims', ORDERS)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_force(monkeypatch, tmp_path, cone, dims, nenv):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.forces import mixed_contact_dim_force as device

    model, frames = _frames(monkeypatch, dims, cone, np.float32)
    kernel = device.build(model, (nenv + 127) // 128)
    batch = [frames[index % len(frames)] for index in range(nenv)]
    args = []
    for index, (shape, dtype) in enumerate(zip(kernel.shapes, kernel.dtypes, strict=True)):
        padded = np.full(shape, -1 if dtype == np.int32 else 0, dtype)
        padded.reshape(128 * kernel.G, -1)[:nenv] = np.stack([frame[0][index] for frame in batch]).reshape(nenv, -1)
        args.append(padded)
    with _testing.simulator_only():
        simulated = kernel.simulate_batch(*args)
    _check(simulated, batch)
    if nenv == 129 or (nenv == 7 and dims == (6, 1, 4)):
        compiled, _, _ = compile_program(kernel, args, tmp_path / 'mixed')
        _check(compiled, batch)


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dims', ORDERS)
def test_float64_source(monkeypatch, cone, dims):
    _frames(monkeypatch, dims, cone, np.float64)
