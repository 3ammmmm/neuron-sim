"""Replay the control and the caller of the first CG direction from separate, answer-free packets."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime import layout
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m, mul_m
from tests.solver.core.test_cg_initial_direction import initial_direction_case

PORTS = ('grad_warm', 'grad_smooth', 'use_warm', 'qLD', 'qLDiagInv')
MODULE = 'tests.solver.cg.test_cg_first_direction'


def freeze(directory, nenv, changed):
    from neuron_sim.runtime import layout
    from tests.support import fixtures as testing
    from neuron_sim.solver.core.solver_common.reference import init_context
    from neuron_sim.primitives.support.reference import full_m, mul_m
    from tests.solver.core.test_cg_initial_direction import initial_direction_case

    model, pair, reference = initial_direction_case(np.float32)
    order = (np.arange(nenv) % 3 != 0).astype(int)
    data = layout._select(pair, order, nenv)
    if changed:
        warm = data.qacc_warmstart.copy()
        warm[0] = [.75, -.75]
        data = data.replace(qacc_warmstart=warm)
    warm, smooth = (init_context(model, data, start) for start in (data.qacc_warmstart, data.qacc_smooth))
    choice = warm.cost < smooth.cost
    np.testing.assert_array_equal(choice, order == 0)
    qacc = np.where(choice[:, None], warm.qacc, smooth.qacc)
    selected = init_context(model, data, qacc)
    control = dict(M=full_m(model, data), qacc=qacc, qfrc_smooth=data.qfrc_smooth,
                   qfrc_constraint=selected.qfrc_constraint)
    expected = {name: field[order] for name, field in reference.items()}
    if changed:
        expected['qacc'][0] = [.75, -.75]
        expected['qfrc_constraint'][0] = [-1.5, 0]
        expected['grad'][0] = [-1, 0]
        expected['search'][0] = [.5, -.5]
    for segment, names in [('solve_cg@training', ('qacc', 'qfrc_constraint')), ('acceleration', ('qfrc_smooth',))]:
        testing.assert_fields(control, {name: expected[name] for name in names}, segment, dtype=np.float32)
    np.savez(directory / 'control.npz', **control)
    structure = {name: getattr(model, name) for name in ('nv', 'nC', 'M_rowadr', 'M_rownnz', 'M_colind')}
    np.savez(directory / 'structure.npz', **structure, enableflags=model.opt.enableflags)
    gradients = [mul_m(model, data, ctx.qacc) - data.qfrc_smooth - ctx.qfrc_constraint for ctx in (warm, smooth)]
    group = (nenv + 127) // 128
    fields = {}
    for name, value in zip(PORTS, (*gradients, choice.astype(np.float32), data.qLD, data.qLDiagInv), strict=True):
        padded = np.pad(value.reshape(nenv, -1), ((0, 128 * group - nenv), (0, 0)))
        fields[name] = padded.reshape(128, group, -1, 1)
    np.savez(directory / 'caller.npz', **fields)
    return expected, control['M']


def replay(directory, backend):
    if backend == 'control':
        from tests.primitives.test_cg_preconditioned_gradient import reconstruct

        with np.load(directory / 'control.npz', allow_pickle=False) as inputs:
            result = reconstruct(**inputs)
        grad, search = result['grad'], -result['Mgrad']
    else:
        import nki

        from neuron_sim.solver.cg import cg_first_direction as _cg_first_direction
        from tests.support import kernel_contract_checks as _testing

        with np.load(directory / 'structure.npz', allow_pickle=False) as structure:
            model = SimpleNamespace(**{name: structure[name] for name in ('M_rowadr', 'M_rownnz', 'M_colind')},
                                    nv=int(structure['nv']), nC=int(structure['nC']),
                                    opt=SimpleNamespace(enableflags=int(structure['enableflags'])))
        with np.load(directory / 'caller.npz', allow_pickle=False) as inputs:
            assert set(inputs.files) == set(PORTS)
            args = [inputs[name] for name in PORTS]
        group = args[0].shape[1]
        kernel = _cg_first_direction.build(model, group)
        for tile, shape in zip(args, kernel.shapes, strict=True):
            assert tile.shape == shape and tile.dtype == np.float32
        if backend == 'nki':
            with _testing.simulator_only():
                outputs = nki.simulate(kernel.function)(*args)
        elif backend == 'trn2':
            from tests.support.compiled import compile_trn2

            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(directory / 'trn2'),
                                         simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        else:
            raise ValueError(backend)
        for tile in outputs:
            assert tile.shape == (128, group, model.nv, 1) and tile.dtype == np.float32
        grad, search = (tile.reshape(-1, model.nv) for tile in outputs)
    np.savez(directory / f'{backend}-out.npz', grad=grad, search=search)


def check(grad, search, expected, matrix):
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    _testing.assert_kernel_fields('solve_m', '*', {'qacc_smooth': -search}, {'qacc_smooth': -expected['search']})
    residual = metrics.backward_error(matrix, search, -expected['grad'])
    floor, tol = metrics.Tolerances.load().lookup('solve_m', 'solve_m_residual', 'kernel')
    result = metrics.check_array('solve_m_residual', residual, np.zeros_like(residual), floor,
                                 max(tol, 4 * matrix.shape[-1] * metrics.EPS32), np.float64)
    assert result.ok, result.line()
    np.testing.assert_array_equal(grad, expected['grad'], strict=True)
    np.testing.assert_array_equal(search, expected['search'], strict=True)
    np.testing.assert_array_equal((matrix @ search[..., None])[..., 0], -expected['grad'], strict=True)
    assert np.all(np.sum(grad * search, axis=1) < 0)


@pytest.fixture(scope='module', params=[1, 7, 129])
def packets(request, tmp_path_factory):
    packets = []
    for changed in (False, True):
        directory = tmp_path_factory.mktemp('cg-first-direction')
        expected, matrix = freeze(directory, request.param, changed)
        packets.append((directory, expected, matrix))
    with (np.load(packets[0][0] / 'caller.npz') as base, np.load(packets[1][0] / 'caller.npz') as variant):
        for name in PORTS:
            different = (base[name] != variant[name]).reshape(-1, base[name].shape[2]).any(axis=1)
            np.testing.assert_array_equal(np.flatnonzero(different), [0] if name == 'grad_warm' else [])
    return packets


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['control', 'nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_first_direction_replay(packets, backend, monkeypatch):
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; replay(Path(sys.argv[1]), sys.argv[2])')
    for directory, expected, matrix in packets:
        subprocess.run([sys.executable, '-c', command, str(directory), backend],
                       cwd=Path(__file__).resolve().parents[3], check=True)
        with np.load(directory / f'{backend}-out.npz', allow_pickle=False) as outputs:
            grad, search = (outputs[name][:len(matrix)] for name in ('grad', 'search'))
        check(grad, search, expected, matrix)
        if len(matrix) > 1:
            for wrong in (-search, np.broadcast_to(search[:1], search.shape)):
                with pytest.raises(AssertionError, match='qacc_smooth:'):
                    check(grad, wrong, expected, matrix)


def _case(nenv):
    model, pair, ref = initial_direction_case(np.float32)
    indices = np.arange(nenv)
    order = indices % 2
    data = layout._select(pair, order, nenv)
    candidates = [init_context(model, pair, start) for start in (pair.qacc_warmstart, pair.qacc_smooth)]
    warm, smooth = [(mul_m(model, pair, ctx.qacc) - pair.qfrc_smooth - ctx.qfrc_constraint)[order]
                    for ctx in candidates]
    use_warm = (candidates[0].cost < candidates[1].cost)[order]
    grad, search = ref['grad'][order], ref['search'][order]

    reverse = indices % 6 >= 2
    for column in (warm, smooth, grad, search):
        column[reverse] *= -1
    zero = indices % 6 == 4
    warm[zero] = grad[zero] = search[zero] = 0
    offset = (indices % 6 == 5).astype(np.float32) * (indices + 1).astype(np.float32)
    for column in (warm, smooth, grad):
        column[:, 1] += offset
    search[:, 0] += offset / 2
    search[:, 1] -= offset
    return model, data, (warm, smooth, use_warm.astype(np.float32), data.qLD, data.qLDiagInv), grad, search


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_first_direction(nenv, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.solver.cg import cg_first_direction as _cg_first_direction
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    model, data, inputs, grad, search = _case(nenv)
    group = (nenv + 127) // 128
    kernel = _cg_first_direction.build(model, group)
    args = [np.pad(field.reshape(nenv, -1), ((0, 128 * group - nenv), (0, 0))).reshape(shape)
            for field, shape in zip(inputs, kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    for output in outputs:
        assert output.shape == (128, group, model.nv, 1)
    actual_grad, actual = (output.reshape(-1, model.nv)[:nenv] for output in outputs)
    np.testing.assert_array_equal(actual_grad, grad, strict=True)
    np.testing.assert_array_equal(actual, search, strict=True)
    np.testing.assert_array_equal(mul_m(model, data, actual), -grad, strict=True)
    np.testing.assert_array_equal(np.sum(actual_grad * actual, axis=1) < 0, grad.any(axis=1))
    _testing.assert_kernel_fields('solve_m', '*', {'qacc_smooth': -actual}, {'qacc_smooth': -search})
    residual = metrics.backward_error(full_m(model, data), actual, -grad)
    floor, tol = metrics.Tolerances.load().lookup('solve_m', 'solve_m_residual', 'kernel')
    result = metrics.check_array('solve_m_residual', residual, np.zeros_like(residual), floor,
                                 max(tol, 4 * model.nv * metrics.EPS32), np.float64)
    assert result.ok, result.line()


@pytest.mark.simulator
@pytest.mark.compiled
def test_compile_and_capacity():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('_cg_first_direction', 'pendula') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity('_cg_first_direction', 'pendula', group) > 0
