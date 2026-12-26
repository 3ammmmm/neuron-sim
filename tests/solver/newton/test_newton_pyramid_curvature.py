# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: replay assembled edge rows.
"""Freeze physical ports; grade their replay against force probes."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core import test_newton_pyramidal_curvature

MODULE = 'tests.solver.newton.test_newton_pyramid_curvature'
assembled = test_newton_pyramidal_curvature.assembled


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope='module', params=[1, 7, 129])
def frozen(assembled, request, tmp_path_factory):
    return freeze_batch(assembled, request.param, tmp_path_factory)


def freeze_batch(assembled, count, tmp_path_factory):
    from neuron_sim.solver.newton import newton_pyramid_curvature as curvature

    mjm, source = assembled
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    contact = source.contact[0]
    assert source.ncon == 1 and contact.dim == 3
    rows = contact.efc_address + np.arange(2 * (contact.dim - 1))
    np.testing.assert_array_equal(rows, np.arange(source.nefc))
    np.testing.assert_array_equal(source.efc_id[rows], 0)
    np.testing.assert_array_equal(source.efc_type[rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
    frame = contact.frame.reshape(3, 3)
    centers = np.zeros((2, mjm.nv))
    centers[:, :3] = np.array([[16], [-16]]) * frame[1] - 4 * frame[0]
    bases = [test_newton_pyramidal_curvature.c_probe(mjm, source, center) for center in centers]
    env = np.arange(count) % 2
    qacc = centers[env].astype(np.float32)
    ctx = init_context(model, data, qacc)
    masks = np.stack([base.efc_state[rows] == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC for base, _ in bases])
    np.testing.assert_array_equal(masks, [[False, True, True, True], [True, False, True, True]])
    np.testing.assert_array_equal(ctx.active[:, rows], masks[env])
    fields = dict(efc_J=data.efc_J[:, rows], efc_D=data.efc_D[:, rows], quadratic=ctx.active[:, rows])
    packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    kernel = curvature.build(model, (count + 127) // 128, dim=contact.dim)
    ports, = kernel.batches(packet)
    path = tmp_path_factory.mktemp(f'pyramid-{count}') / 'ports.npz'
    np.savez(path, **dict(zip(kernel.reads, ports, strict=True)))
    path.chmod(0o444)
    identity = dict(sha256=digest(path), nenv=count, dim=int(contact.dim), contact_id=0,
                    efc_rows=rows.tolist(), witness_pair=rows[-2:].tolist())
    path.with_name('input.json').write_text(json.dumps(identity, indent=2))
    probes = []
    for tangent in (1, 2):
        step = np.zeros(mjm.nv, np.float32)
        step[:3] = frame[tangent]
        endpoints = []
        for center, (base, residual) in zip(centers, bases, strict=True):
            shifted, shifted_residual = test_newton_pyramidal_curvature.c_probe(mjm, source, center + step)
            assert np.all(np.abs(residual) > 2 * np.abs(shifted_residual - residual))
            np.testing.assert_array_equal(shifted.efc_state, base.efc_state)
            if tangent == 2:
                pair = rows.reshape(-1, 2)[1]
                delta = shifted.efc_force[pair] - base.efc_force[pair]
                assert delta[0] * delta[1] < 0
            endpoints.append(shifted.qfrc_constraint)
        probes.append((step, np.stack(endpoints)[env], init_context(model, data, qacc + step).qfrc_constraint))
    base_force = np.stack([base.qfrc_constraint for base, _ in bases])[env]
    return path, identity['sha256'], base_force, ctx.qfrc_constraint, probes


def replay(path, level, records):
    from neuron_sim.solver.newton import newton_pyramid_curvature as curvature
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as saved:
        assert tuple(saved.files) == curvature.BINDING.reads
        jac, weights, mask = (saved[name] for name in curvature.BINDING.reads)
    partitions, group, rows, dofs = jac.shape
    assert partitions == 128 and rows == 4
    assert weights.shape == mask.shape == (partitions, group, rows, 1)
    assert jac.dtype == weights.dtype == np.float32 and mask.dtype == np.int32
    kernel = curvature._build(dofs, group, rows)
    records.mkdir()
    report = dict(level=level, input_sha256=digest(path), **_testing.instruction_report(kernel))
    if level == 'nki':
        with _testing.simulator_only():
            actual = kernel.simulate_batch(jac, weights, mask)
    elif level == 'compiled':
        actual, report['seconds'], report['opcodes'] = compile_program(kernel, (jac, weights, mask), records)
    else:
        raise ValueError(level)
    assert actual.shape == (partitions, group, dofs, dofs) and actual.dtype == np.float32
    reference = jac.swapaxes(-1, -2) @ (np.where(mask, weights, 0) * jac)
    np.save(records / 'curvature.npy', actual)
    np.save(records / 'row_reference.npy', reference)
    (records / 'record.json').write_text(json.dumps(report, indent=2))


def grade(matrix, base, numpy_ref, probes):
    from tests.support import kernel_contract_checks as _testing

    matrix = matrix.reshape(-1, *matrix.shape[-2:])[:len(base)]
    errors = []
    for step, endpoint, reference_endpoint in probes:
        action = matrix @ step
        np.testing.assert_array_equal(np.sign(-action), np.sign(endpoint - base), err_msg='force increment sign')
        test_newton_pyramidal_curvature.check_force((base - action).astype(np.float32), endpoint)
        _testing.assert_kernel_fields('solve_newton@training', '*', {'qfrc_constraint': numpy_ref - action},
                                      {'qfrc_constraint': reference_endpoint})
        errors.append(dict(c=float(abs(base - action - endpoint).max()),
                           numpy_ref=float(abs(numpy_ref - action - reference_endpoint).max())))
    return errors


def run(path, level, records):
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command, str(path), level, str(records)], check=True,
                   cwd=Path(__file__).resolve().parents[3])
    return np.load(records / 'curvature.npy', allow_pickle=False)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_replay(frozen, level):
    path, identity, base, numpy_ref, probes = frozen
    records = path.parent / level
    actual = run(path, level, records)
    assert json.loads((records / 'record.json').read_text())['input_sha256'] == identity == digest(path)
    reference = np.load(records / 'row_reference.npy', allow_pickle=False)
    errors = dict(actual=grade(actual, base, numpy_ref, probes), rows=grade(reference, base, numpy_ref, probes))
    (records / 'force_errors.json').write_text(json.dumps(errors, indent=2))


@pytest.mark.parametrize('fault', ['omit-plus', 'omit-minus', 'first-mask'])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_reject_wrong_mask(assembled, tmp_path_factory, fault, level):
    path, _, base, numpy_ref, probes = freeze_batch(assembled, 7, tmp_path_factory)
    with np.load(path, allow_pickle=False) as saved:
        ports = dict(saved)
    mask = ports['quadratic']
    if fault == 'first-mask':
        mask[:] = mask[0, 0].copy()
    else:
        mask[:, :, 2 if fault == 'omit-plus' else 3] = 0
    wrong = path.with_name('wrong.npz')
    np.savez(wrong, **ports)
    actual = run(wrong, level, path.parent / fault)
    with pytest.raises(AssertionError, match='force increment sign'):
        grade(actual, base, numpy_ref, probes)


def evaluate(model, jac, weights, quadratic, dim, group, level, tmp_path):
    from neuron_sim.solver.newton import newton_pyramid_curvature as curvature
    from tests.support import kernel_contract_checks as _testing

    count = len(jac)
    fields = dict(efc_J=jac, efc_D=weights, quadratic=quadratic,
                  curvature=np.zeros((count, model.nv, model.nv), np.float32))
    data = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    kernel = curvature.build(model, group, dim=dim)
    if level == 1:
        with _testing.simulator_only():
            return kernel.simulate(data).curvature
    batch, = kernel.batches(data)
    output, seconds, counts = compile_program(kernel, batch, tmp_path)
    return output.reshape(-1, model.nv, model.nv)[:count]


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
def test_frozen_force(assembled, count, group, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm, source = assembled
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    contact = source.contact[0]
    rows = contact.efc_address + np.arange(2 * (contact.dim - 1))
    assert source.ncon == 1 and contact.dim == 3 and source.nefc == len(rows)
    np.testing.assert_array_equal(source.efc_type[rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
    np.testing.assert_array_equal(source.efc_id[rows], 0)
    frame = contact.frame.reshape(3, 3)
    centers = np.zeros((2, model.nv))
    centers[:, :3] = np.array([[16], [-16]]) * frame[1] - 4 * frame[0]
    env = np.arange(count) % 2
    bases = [test_newton_pyramidal_curvature.c_probe(mjm, source, trial) for trial in centers]
    state = np.stack([base.efc_state[rows] for base, _ in bases])
    quadratic = state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
    np.testing.assert_array_equal(quadratic, [[False, True, True, True], [True, False, True, True]])
    qacc = centers[env].astype(np.float32)
    ctx = init_context(model, data, qacc)
    np.testing.assert_array_equal(ctx.active[:, rows], quadratic[env])
    matrix = evaluate(model, data.efc_J[:, rows], data.efc_D[:, rows], ctx.active[:, rows],
                      contact.dim, group, level, tmp_path)
    base_force = np.stack([base.qfrc_constraint for base, _ in bases])[env]
    for tangent in (1, 2):
        step = np.zeros(model.nv, np.float32)
        step[:3] = frame[tangent]
        endpoints = []
        for trial, (base, residual) in zip(centers, bases, strict=True):
            shifted, shifted_residual = test_newton_pyramidal_curvature.c_probe(mjm, source, trial + step)
            assert np.all(np.abs(residual) > 2 * np.abs(shifted_residual - residual))
            np.testing.assert_array_equal(shifted.efc_state, base.efc_state)
            endpoints.append(shifted.qfrc_constraint.copy())
        target = np.stack(endpoints)[env]
        action = matrix @ step
        np.testing.assert_array_equal(np.sign(-action), np.sign(target - base_force))
        test_newton_pyramidal_curvature.check_force((base_force - action).astype(np.float32), target)
        numpy_ref = init_context(model, data, qacc + step).qfrc_constraint
        prediction = ctx.qfrc_constraint - action
        _testing.assert_kernel_fields('solve_newton@training', '*', {'qfrc_constraint': prediction},
                                      {'qfrc_constraint': numpy_ref})


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('dim', [4, 6])
def test_individual_edges(assembled, dim, level, tmp_path):
    model = loader.put_model(assembled[0])
    rows = 2 * (dim - 1)
    count = rows + 2
    rng = np.random.default_rng(157)
    jac = rng.integers(-4, 5, (count, rows, model.nv)).astype(np.float32)
    weights = rng.integers(1, 10, (count, rows)).astype(np.float32)
    mask = np.eye(count, rows, dtype=np.int32)
    mask[-1] = 1
    actual = evaluate(model, jac, weights, mask, dim, 1, level, tmp_path)
    expected = np.einsum('eri,er,erj->eij', jac, weights * mask, jac)
    np.testing.assert_array_equal(actual, expected.astype(np.float32), strict=True)


@pytest.mark.simulator
def test_resident_views():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_pyramid_curvature as curvature

    cx = _conv.Context(2)
    jac, weights, mask = (cx.temp(8, width, dtype) for width, dtype in
                          [(5, np.float32), (1, np.float32), (1, np.int32)])
    before = cx.live
    result = curvature.emit(cx, *(tile.rows(2, 4) for tile in (jac, weights, mask)))
    assert result.shape == (5, 5) and not cx.instructions['DMA']
    cx.release(result)
    assert cx.live == before and all(tile.slot not in cx.free for tile in (jac, weights, mask))


@pytest.mark.simulator
@pytest.mark.compiled
def test_build_contract():
    from neuron_sim.solver.newton import newton_pyramid_curvature as curvature
    from tests.support import kernel_contract_checks as _testing

    name = curvature.BINDING.segment
    peak = _testing.check_capacity(name, 'humanoid', 1)
    assert 0 < 2 * peak == _testing.check_capacity(name, 'humanoid', 2)
    seconds = _testing.check_compiles(name, 'humanoid')
    assert seconds > 0
