# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: contact rows only.
"""Run the mass and contact emits together at the humanoid's selected Newton start."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.solver.newton_directions.newton_initial_limit_direction.reference import newton_initial_limit_direction
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from neuron_sim.types import make_data_class
from tests.support.cases.humanoid_contact_trace import HUMANOID, INTEGRATION, record
from tests.solver.newton_directions.test_newton_initial_limit_direction_behaviour import PYRAMID, TABLE, _contact_force_changes, metrics, mjref
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_newton_initial_choice import _candidate_cost


def _program(model, group, sizes):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.newton_mass_base import kernel as _newton_mass_base
    from neuron_sim.solver.newton import newton_pyramid_curvature as _newton_pyramid_curvature

    cx = _conv.Context(group)
    count = sum(sizes)
    raw = cx.temp(model.nC, 1)
    jac = cx.temp(count, model.nv)
    diagonal = cx.temp(count, 1)
    quadratic = cx.temp(count, 1, nl.int32)
    base = _newton_mass_base.emit_mass_base(cx, model, raw)
    total = cx.temp(model.nv, model.nv)
    cx.issue('copy', total, base)
    offset = 0
    for size in sizes:
        block = _newton_pyramid_curvature.emit(cx, *(tile.rows(offset, size) for tile in (jac, diagonal, quadratic)))
        cx.issue('add', total, total, block)
        cx.release(block)
        offset += size
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = base.slot, total.slot

    @nki.jit
    def kernel(matrix, jacobian, weights, states):
        slots = [nl.ndarray(shape, dtype=types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((matrix, jacobian, weights, states)):
            nisa.dma_copy(dst=slots[index], src=source.reshape(shapes[index]))
        _newton_pyramid_curvature.execute_ops(slots, ops)
        outputs = []
        for target in targets:
            output = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[target])
            outputs.append(output)
        return tuple(outputs)

    cx.instructions['DMA'] = 6
    input_shapes = (shapes[0][:3], shapes[1], shapes[2][:3], shapes[3][:3])
    return _conv.Kernel('mass_contact_curvature', ('M', 'efc_J', 'efc_D', 'quadratic'), ('mass', 'hessian'), group,
                        cx.instructions, cx.peak, kernel, input_shapes, types[:4])


@pytest.fixture(scope='module')
def snapshot():
    dtype = np.float32
    recipe, = (case for case in HUMANOID if case.solver == mujoco.mjtSolver.mjSOL_NEWTON)
    initial, trace = record(recipe, dtype)
    mjm, source = initial.restore()
    assert mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    reference, = testing.staged(mjm, [source], 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')
    before = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, before, initial.state.astype(np.float64), INTEGRATION)
    mujoco.mj_fwdKinematics(mjm, before)
    mujoco.mj_makeM(mjm, before)
    mujoco.mj_factorM(mjm, before)
    assert before.ncon == before.nefc == 0
    model = loader.put_model(mjm).cast(dtype)
    inputs = loader.put_data(mjm, [before], model, dtype).replace(
        qfrc_smooth=reference.qfrc_smooth[None].astype(dtype), qacc_smooth=reference.qacc_smooth[None].astype(dtype))
    contacts = run_segment(model, inputs, 'contact_assemble', device='reference')
    rows = run_segment(model, contacts, 'constraint_assemble', device='reference')
    selected = newton_initial_limit_direction(model, rows)
    warm, smooth = (value.astype(dtype).astype(np.float64)
                    for value in (reference.qacc_warmstart, reference.qacc_smooth))
    use_warm = _candidate_cost(mjm, copy.copy(reference), warm) <= _candidate_cost(mjm, copy.copy(reference), smooth)
    start = warm if use_warm else smooth
    assert selected.use_warmstart[0] == use_warm
    np.testing.assert_array_equal(selected.qacc[0], start)

    mass = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(mjm, reference, mass)
    jacobian = mjref.efc_J_dense(mjm, reference)
    owners = np.flatnonzero(reference.contact.efc_address >= 0)
    np.testing.assert_array_equal(reference.contact.geom[owners], trace.active_geom_pairs)
    present = rows.efc_active[0] & (rows.efc_type[0] == PYRAMID)
    groups, contributions = [], []
    for owner in owners:
        pair = reference.contact.geom[owner]
        slot, = np.flatnonzero((contacts.contact_cand[0] >= 0) & (contacts.contact_geom[0] == pair).all(axis=1))
        edges = np.flatnonzero(present & (rows.efc_id[0] == slot))
        indices = np.flatnonzero((reference.efc_type == PYRAMID) & (reference.efc_id == owner))
        assert len(edges) == len(indices) == 2 * (reference.contact.dim[owner] - 1)
        active, changes = _contact_force_changes(mjm, reference, start, indices, jacobian)
        np.testing.assert_array_equal(selected.active[0, edges], active)
        groups.append(edges)
        contributions.append(-changes.T)
    ordered = np.concatenate(groups)
    np.testing.assert_array_equal(np.sort(ordered), np.flatnonzero(present))
    assert any(block.any() for block in contributions), 'no contact changes the frozen C force'
    removed = next(index for index, block in enumerate(contributions) if block.any())
    mask = selected.active[0, ordered].astype(np.int32)
    omitted = mask.copy()
    omitted[np.isin(ordered, groups[removed])] = 0
    fields = dict(M=rows.M[0], efc_J=rows.efc_J[0, ordered], efc_D=rows.efc_D[0, ordered], quadratic=mask)
    intact = mass + sum(contributions)
    reduced = mass + sum(block for index, block in enumerate(contributions) if index != removed)
    reference_matrices = mass, intact, reduced, contributions[removed]
    return model, fields, omitted, tuple(map(len, groups)), mass_base(model, rows)[0], reference_matrices


def _check(actual, expected, segment, field):
    result = metrics.check_array(field, actual, np.broadcast_to(expected, actual.shape),
                                 *TABLE.lookup(segment, field, 'kernel'), np.float32)
    assert result.ok, result.line()


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_initial_contact_curvature(snapshot, nenv, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    model, fields, omitted, sizes, reference_mass, (mass, intact, reduced, difference) = snapshot
    program = _program(model, (nenv + 127) // 128, sizes)
    batch = {name: np.repeat(value[None], nenv, axis=0) for name, value in fields.items()}
    original = make_data_class(batch)(nenv=nenv, dtype=np.float32, **batch)
    derived = original.replace(quadratic=np.repeat(omitted[None], nenv, axis=0))
    totals = []
    for data, expected, label in ((original, intact, 'original'), (derived, reduced, 'removed')):
        args, = program.batches(data)
        if level == 'nki':
            with _testing.simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            outputs, _, _ = compile_program(program, args, tmp_path / label)
        for output in outputs:
            assert output.shape == (128, program.G, model.nv, model.nv) and output.dtype == np.float32
        base, total = (output.reshape(-1, model.nv, model.nv)[:nenv] for output in outputs)
        jac = data.efc_J[0]
        weights = data.efc_D[0] * data.quadratic[0].astype(np.float32)
        reference_total = reference_mass + jac.T @ (weights[:, None] * jac)
        np.testing.assert_array_equal(base, np.broadcast_to(reference_mass, base.shape))
        _check(base, mass, 'crb', 'M')
        _check(total.swapaxes(1, 2), reference_total.T, 'acceleration', 'qfrc_smooth')
        _check(total.swapaxes(1, 2), expected.T, 'acceleration', 'qfrc_smooth')
        totals.append(total)
    delta = totals[0] - totals[1]
    assert difference.any() and np.any(delta, axis=(1, 2)).all()
    _check(-delta.swapaxes(1, 2), -difference.T, 'solve_newton@training', 'qfrc_constraint')
