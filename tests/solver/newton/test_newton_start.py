"""Replay the Newton start selection from its pre-selection ports; keep the C witness outside the packet."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import Model, Option
from tests.solver.core.test_newton_initial_choice import rebuild_newton_initial_choice
from tests.support import fixtures as testing

SEGMENT = 'solve_newton@training'
MODULE = 'tests.solver.newton.test_newton_start'


def freeze(path, nenv, swapped):
    from neuron_sim.solver.core.solver_common.reference import init_context
    from neuron_sim.solver.newton import newton_start as _newton_start
    from tests.solver.core.test_newton_initial_choice import rebuild_newton_initial_choice

    PORTS = _newton_start.BINDING.reads
    model, data, witness = rebuild_newton_initial_choice(np.float32, swapped=swapped)
    warm, smooth = data.qacc_warmstart, data.qacc_smooth
    costs = [init_context(model, data, candidate).cost for candidate in (warm, smooth)]
    for cost, expected in zip(costs, (witness.cost_warmstart, witness.cost_smooth), strict=True):
        testing.assert_fields({'solver_cost': cost}, {'solver_cost': expected}, SEGMENT, dtype=np.float32)
    assert np.all(np.any(warm != smooth, axis=1)) and np.all(costs[0] != costs[1])
    np.testing.assert_array_equal(costs[0] < costs[1], witness.use_warmstart)
    np.testing.assert_array_equal(witness.use_warmstart, [not swapped, swapped])

    group = (nenv + 127) // 128
    rows = np.resize([0, 1, 1], 128 * group)
    shapes = _newton_start.build(model, group).shapes
    fields = dict(qacc_warmstart=warm, qacc_smooth=smooth, cost_warmstart=costs[0], cost_smooth=costs[1])
    np.savez(path, **{name: fields[name][rows].reshape(shape) for name, shape in zip(PORTS, shapes, strict=True)})
    return witness.qacc[rows[:nenv]]


def replay(path, backend, output):
    import nki

    from neuron_sim.solver.newton import newton_start as _newton_start
    from tests.support import kernel_contract_checks as _testing

    PORTS = _newton_start.BINDING.reads
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == set(PORTS)
        args = tuple(saved[name] for name in PORTS)
    _, group, nv, _ = args[0].shape
    model = Model(Option(), {'nv': nv}, {}, {}, np.float32)
    kernel = _newton_start.build(model, group)
    for name, tile, shape in zip(PORTS, args, kernel.shapes, strict=True):
        assert tile.shape == shape and tile.dtype == np.float32, name

    if backend == 'reference':
        warm, smooth, warm_cost, smooth_cost = args
        actual = np.where(warm_cost <= smooth_cost, warm, smooth)
    elif backend == 'nki':
        with _testing.simulator_only():
            actual = nki.simulate(kernel.function)(*args)
    elif backend == 'trn2':
        from tests.constraint.core.test_efc_jac import compile_program

        artifacts = output.with_suffix('.artifacts')
        artifacts.mkdir(exist_ok=True)
        actual, _, _ = compile_program(kernel, args, artifacts)
    else:
        raise ValueError(backend)
    assert actual.shape == args[0].shape and actual.dtype == np.float32
    np.save(output, actual, allow_pickle=False)


def compare(output, witness, backend):
    from tests.support import kernel_contract_checks as _testing

    actual = np.load(output, allow_pickle=False).reshape(-1, witness.shape[1])[:len(witness)]
    if backend == 'reference':
        testing.assert_fields({'qacc': actual}, {'qacc': witness}, SEGMENT, dtype=np.float32)
    else:
        expected = witness.astype(np.float32)
        _testing.assert_kernel_fields(SEGMENT, '*', {'qacc': actual}, {'qacc': expected})
        np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('swapped', [False, True], ids=['original', 'swapped-warmstart'])
def test_replay(tmp_path, nenv, swapped):
    path = tmp_path / 'ports.npz'
    witness = freeze(path, nenv, swapped)
    for backend in ('reference', 'nki', 'trn2'):
        output = tmp_path / f'{backend}.npy'
        command = ('import sys; from pathlib import Path; '
                   f'from {MODULE} import replay; '
                   'replay(Path(sys.argv[2]), sys.argv[1], Path(sys.argv[3]))')
        subprocess.run([sys.executable, '-c', command, backend, path, output],
                       cwd=Path(__file__).resolve().parents[3], check=True)
        compare(output, witness, backend)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['swap_candidates', 'broadcast_choice'])
def test_reject_miswired_ports(tmp_path, fault):
    path = tmp_path / 'ports.npz'
    witness = freeze(path, 7, False)
    with np.load(path, allow_pickle=False) as saved:
        fields = dict(saved)
    if fault == 'swap_candidates':
        fields['qacc_warmstart'], fields['qacc_smooth'] = fields['qacc_smooth'], fields['qacc_warmstart']
    else:
        for name in ('cost_warmstart', 'cost_smooth'):
            fields[name].fill(fields[name][0, 0].item())
    corrupt, output = tmp_path / 'miswired.npz', tmp_path / 'actual.npy'
    np.savez(corrupt, **fields)
    replay(corrupt, 'nki', output)
    with pytest.raises(AssertionError, match='qacc:'):
        compare(output, witness, 'nki')


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,swapped', [(2, False), (2, True), (1, True), (129, False)])
def test_start(nenv, swapped, compiled, tmp_path):
    import nki

    from neuron_sim.solver.newton import newton_start as _newton_start
    from tests.support import kernel_contract_checks as _testing

    model, data, witness = rebuild_newton_initial_choice(np.float32, swapped=swapped)
    warm, smooth = data.qacc_warmstart, data.qacc_smooth
    warm_cost = init_context(model, data, warm).cost
    smooth_cost = init_context(model, data, smooth).cost
    assert np.all(np.any(warm != smooth, axis=1))
    assert np.all(warm_cost != smooth_cost)
    np.testing.assert_array_equal(witness.use_warmstart, [not swapped, swapped])
    np.testing.assert_array_equal(warm_cost < smooth_cost, witness.use_warmstart)

    group = (nenv + 127) // 128
    kernel = _newton_start.build(model, group)
    order = np.arange(128 * group) % 2
    args = [field[order].reshape(shape) for field, shape in
            zip((warm, smooth, warm_cost, smooth_cost), kernel.shapes, strict=True)]
    if compiled:
        from tests.support.compiled import compile_trn2

        neff, actual = compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            actual = nki.simulate(kernel.function)(*args)

    assert actual.shape == args[0].shape
    actual = actual.reshape(-1, model.nv)[:nenv]
    expected = witness.qacc[order[:nenv]].astype(np.float32)
    _testing.assert_kernel_fields('solve_newton@training', '*', {'qacc': actual}, {'qacc': expected})
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.compiled
def test_compile_and_capacity():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles('_newton_start', 'boxstack') > 0
    for group in (1, 2, 4):
        assert _testing.check_capacity('_newton_start', 'boxstack', group) > 0
