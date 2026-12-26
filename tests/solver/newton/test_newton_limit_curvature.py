# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: verify NKI row action against the reference; replay the kernel against the reference.
"""Replay a frozen physical batch, with the answers kept outside the worker."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m, mul_m
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.constraint.core import test_newton_limit_curvature_reference
from tests.support import fixtures as testing

MODULE = 'tests.solver.newton.test_newton_limit_curvature'
limit_problem = test_newton_limit_curvature_reference.limit_problem
newton_limit_curvature_replay_limit_problem = limit_problem


def packet(active, diagonal, jacobian):
    count, dofs = jacobian.shape
    fields = dict(active=active, efc_D=diagonal, efc_J=jacobian,
                  limit_curvature=np.zeros((count, dofs, dofs), np.float32))
    return make_data_class(fields)(nenv=count, dtype=np.float32, **fields)


def run(model, data, group, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_limit_curvature as curvature

    kernel = curvature.build(model, group)
    if level == 'sim':
        with _testing.simulator_only():
            return kernel.simulate(data).limit_curvature
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        path = tmp_path / str(index)
        path.mkdir()
        output, _, counts = compile_program(kernel, args, path)
        chunks.append(output.reshape(-1, model.nv, model.nv))
    return np.concatenate(chunks)[:data.nenv]


@pytest.mark.parametrize('limit_problem', [np.float32], indirect=True)
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
@pytest.mark.parametrize('level', [pytest.param('sim', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_same_branch_difference(limit_problem, count, group, level, tmp_path):
    model, source, row = limit_problem
    data = layout._select(source, np.zeros(count, dtype=int), count)
    sign = np.where(np.arange(count) % 2, 1, -1).astype(np.float32)

    def trial(free_acc, distance):
        qacc = np.empty((count, model.nv), np.float32)
        qacc[:, 0] = free_acc
        qacc[:, 1] = -(data.efc_aref[:, row] + sign * distance)
        ctx = init_context(model, data, qacc)
        assert (sign * ctx.Jaref[:, row] >= 1).all()
        np.testing.assert_array_equal(ctx.active[:, row], sign < 0)
        return ctx

    first, second = trial(1, 2), trial(-2, 6)
    inputs = packet(first.active[:, row], data.efc_D[:, row], data.efc_J[:, row])
    matrix = run(model, inputs, group, level, tmp_path)
    delta = second.qacc - first.qacc
    predicted = ((full_m(model, data) + matrix) @ delta[..., None])[..., 0]
    reference = mul_m(model, data, delta) - (second.qfrc_constraint - first.qfrc_constraint)
    testing.assert_fields({'qfrc_smooth': predicted}, {'qfrc_smooth': reference}, 'acceleration', dtype=np.float32)


@pytest.mark.parametrize('level', [pytest.param('sim', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_dense_row(level, tmp_path):
    model = loader.put_model(testing.model('pendula'))
    rng = np.random.default_rng(149)
    count = 2049 if level == 'sim' else 129
    jacobian = rng.integers(-8, 9, size=(count, model.nv)).astype(np.float32)
    weight = rng.integers(0, 32, size=count).astype(np.float32)
    active = rng.integers(0, 2, size=count, dtype=np.int32)
    matrix = run(model, packet(active, weight, jacobian), 2, level, tmp_path)
    expected = np.einsum('ni,nj,n->nij', jacobian, jacobian, np.where(active, weight, 0))
    np.testing.assert_array_equal(matrix, expected)


@pytest.mark.simulator
def test_caller_ownership():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_limit_curvature as curvature

    cx = _conv.Context(2)
    fields = [cx.temp(3, width) for width in (1, 1, 5)]
    original = cx.live
    matrix = curvature.emit(cx, *(field.rows(1, 1) for field in fields))
    assert matrix.shape == (5, 5) and not cx.instructions['DMA']
    cx.release(matrix)
    assert cx.live == original and all(field.slot not in cx.free for field in fields)


@pytest.mark.simulator
@pytest.mark.compiled
def test_build_contract():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_limit_curvature as curvature

    name = curvature.BINDING.segment
    peak = _testing.check_capacity(name, 'humanoid', 1)
    assert _testing.check_capacity(name, 'humanoid', 4) == 4 * peak
    assert _testing.check_compiles(name, 'humanoid') > 0


def freeze(problem, case, count, path):
    from neuron_sim.solver.newton import newton_limit_curvature as curvature

    model, source, row = problem
    data = layout._select(source, np.zeros(count, dtype=int), count)
    index = np.arange(count)
    sign = np.where(index % 2, 1, -1).astype(np.float32)

    def trial(free_acc, distance):
        qacc = np.empty((count, model.nv), np.float32)
        qacc[:, 0] = free_acc
        qacc[:, 1] = -(data.efc_aref[:, row] + sign * distance)
        ctx = init_context(model, data, qacc)
        assert (sign * ctx.Jaref[:, row] >= 1).all()
        np.testing.assert_array_equal(ctx.active[:, row], sign < 0)
        return ctx

    if case == 'signed':
        active = index % 3 != 1
        weight = (2 + index % 5).astype(np.float32)
        jac = np.column_stack((1 + index % 4, -2 - index % 7)).astype(np.float32)
        reference = {}
    else:
        first, second = trial(1, 2), trial(-2, 6)
        active, weight, jac = first.active[:, row], data.efc_D[:, row], data.efc_J[:, row]
        delta = second.qacc - first.qacc
        reference = dict(mass=full_m(model, data), delta=delta,
                         qfrc_smooth=mul_m(model, data, delta) - (second.qfrc_constraint - first.qfrc_constraint))

    kernel = curvature.build(model, (count + 127) // 128)
    ports, = kernel.batches(packet(active, weight, jac))
    np.savez(path, **dict(zip(kernel.reads, ports, strict=True)))
    reference['limit_curvature'] = np.einsum('ni,nj,n->nij', jac, jac, active * weight)
    return reference


def replay(path, level, records):
    from tests.support import kernel_contract_checks as _testing
    import nki

    from neuron_sim.solver.newton import newton_limit_curvature as curvature

    with np.load(path, allow_pickle=False) as saved:
        assert tuple(saved.files) == curvature.BINDING.reads
        state, weight, row = (saved[name] for name in curvature.BINDING.reads)
    partitions, group, rows, dofs = row.shape
    assert partitions == 128 and rows == 1
    assert state.shape == weight.shape == (128, group, 1, 1)
    assert state.dtype == np.int32 and weight.dtype == row.dtype == np.float32
    kernel = curvature._build(dofs, group)
    records.mkdir()
    if level == 'nki':
        with _testing.simulator_only():
            matrix = nki.simulate(kernel.function)(state, weight, row)
    elif level == 'compiled':
        matrix, _, counts = compile_program(kernel, (state, weight, row), records)
    else:
        raise ValueError(level)
    assert matrix.shape == (128, group, dofs, dofs) and matrix.dtype == np.float32
    output, = kernel.writes
    np.save(records / output, matrix, allow_pickle=False)


def compare(records, reference):
    expected = reference['limit_curvature']
    count, dofs, _ = expected.shape
    measured = np.load(records / 'limit_curvature.npy', allow_pickle=False).reshape(-1, dofs, dofs)[:count]
    if 'delta' in reference:
        action = ((reference['mass'] + measured) @ reference['delta'][..., None])[..., 0]
        force = reference['qfrc_smooth']
        testing.assert_fields({'qfrc_smooth': action}, {'qfrc_smooth': force}, 'acceleration', dtype=np.float32)
    np.testing.assert_array_equal(measured, expected, strict=True, err_msg='limit_curvature')


@pytest.fixture(scope='module', params=[('limit', 1), ('limit', 7), ('signed', 129)],
                ids=['one-restoring', 'same-row-on-off', 'signed-129'])
def frozen(request, newton_limit_curvature_replay_limit_problem, tmp_path_factory):
    case, count = request.param
    path = tmp_path_factory.mktemp(f'{case}-{count}') / 'ports.npz'
    return path, freeze(newton_limit_curvature_replay_limit_problem, case, count, path)


@pytest.mark.parametrize('newton_limit_curvature_replay_limit_problem', [np.float32], indirect=True)
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_frozen_replay(frozen, level):
    path, reference = frozen
    records = path.parent / level
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    result = subprocess.run([sys.executable, '-c', command, str(path), level, str(records)],
                            cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    compare(records, reference)


@pytest.mark.simulator
@pytest.mark.parametrize('newton_limit_curvature_replay_limit_problem', [np.float32], indirect=True)
@pytest.mark.parametrize('fault,case,field', [('always_on', 'limit', 'qfrc_smooth'),
                                             ('diagonal_only', 'signed', 'limit_curvature')])
def test_reject_fault(newton_limit_curvature_replay_limit_problem, fault, case, field, tmp_path, monkeypatch):
    from neuron_sim.solver.newton import newton_limit_curvature as curvature

    path, records = tmp_path / 'ports.npz', tmp_path / 'mutant'
    reference = freeze(newton_limit_curvature_replay_limit_problem, case, 7, path)
    emit = curvature.emit

    def faulty_emit(cx, active, weight, row):
        if fault == 'always_on':
            cx.issue('fill', active, active, 1)
        matrix = emit(cx, active, weight, row)
        if fault == 'diagonal_only':
            for first, second in ((0, 1), (1, 0)):
                entry = matrix.rows(first, 1).cols(second)
                cx.issue('fill', entry, entry, 0.)
        return matrix

    monkeypatch.setattr(curvature, 'emit', faulty_emit)
    replay(path, 'nki', records)
    with pytest.raises(AssertionError, match=field):
        compare(records, reference)
