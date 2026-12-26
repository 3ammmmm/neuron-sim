"""Replay the four wrapper arguments of the CG start selection, independently of their producer."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

PORTS = ('qacc_warmstart', 'qacc_smooth', 'cost_warmstart', 'cost_smooth')
MODULE = 'tests.solver.cg.test_cg_start'


def freeze(path, nenv, swap):
    from neuron_sim.solver.cg import cg_start_select as _cg_start_select
    from neuron_sim.solver.core.solver_common.reference import init_context
    from tests.solver.core.test_cg_warmstart_inputs import cg_warmstart_inputs

    model, data, expected = cg_warmstart_inputs(np.float32)
    warm, smooth = data.qacc_warmstart, data.qacc_smooth
    warm_cost, smooth_cost = (init_context(model, data, candidate).cost for candidate in (warm, smooth))
    assert np.all(np.any(warm != smooth, axis=1))
    assert warm_cost[0] < smooth_cost[0] and warm_cost[1] > smooth_cost[1]
    if swap:
        warm_cost, smooth_cost = smooth_cost, warm_cost
        expected = np.where((warm_cost < smooth_cost)[:, None], warm, smooth)

    group = (nenv + 127) // 128
    kernel = _cg_start_select.build(model, group)
    rows = np.resize([0, 1, 1], 128 * group)
    payload = {name: value[rows].reshape(shape) for name, shape, value in
               zip(PORTS, kernel.shapes, (warm, smooth, warm_cost, smooth_cost), strict=True)}
    np.savez(path, **payload)
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(PORTS)
        for name, shape in zip(PORTS, kernel.shapes, strict=True):
            loaded = packet[name]
            assert loaded.shape == shape and loaded.dtype == np.float32, name
            assert loaded.tobytes() == payload[name].tobytes(), name
    return expected[rows[:nenv]]


def replay(path, backend, output):
    import nki

    from neuron_sim.solver.cg import cg_start_select as _cg_start_select
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(PORTS)
        args = tuple(packet[name] for name in PORTS)
    _, group, nv, _ = args[0].shape
    kernel = _cg_start_select.build(SimpleNamespace(nv=nv), group)
    for arg, shape in zip(args, kernel.shapes, strict=True):
        assert arg.dtype == np.float32 and arg.shape == shape
    if backend == 'sim':
        with _testing.simulator_only():
            actual = nki.simulate(kernel.function)(*args)
    elif backend == 'compiled':
        from tests.support.compiled import compile_trn2

        with TemporaryDirectory() as artifacts:
            neff, actual = compile_trn2(kernel.function, *args, artifacts_dir=artifacts, simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)
    assert actual.shape == args[0].shape and actual.dtype == np.float32
    np.save(output, actual, allow_pickle=False)


def run_child(path, backend, nenv):
    output = path.with_suffix(f'.{backend}.npy')
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[2]), sys.argv[1], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command, backend, str(path), str(output)],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    tile = np.load(output, allow_pickle=False)
    return tile.reshape(-1, tile.shape[2])[:nenv]


def check(actual, reference):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields('solve_cg@training', 'boxstack', {'qacc': actual}, {'qacc': reference})
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_two_levels(tmp_path, nenv):
    original = tmp_path / 'original.npz'
    swapped = tmp_path / 'swapped.npz'
    for path in (original, swapped):
        reference = freeze(path, nenv, path == swapped)
        for backend in ('sim', 'compiled'):
            check(run_child(path, backend, nenv), reference)
    with np.load(original, allow_pickle=False) as before, np.load(swapped, allow_pickle=False) as after:
        for old, new in zip(PORTS, (*PORTS[:2], PORTS[3], PORTS[2]), strict=True):
            assert before[old].tobytes() == after[new].tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['always_warm', 'broadcast_first'])
def test_reject_fault(tmp_path, fault):
    path = tmp_path / 'original.npz'
    reference = freeze(path, 7, False)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if fault == 'always_warm':
        changed['cost_warmstart'] = changed['cost_smooth'] - np.float32(1)
    else:
        for value in changed.values():
            value[:] = value[0:1]
    corrupt = tmp_path / 'fault.npz'
    np.savez(corrupt, **changed)
    actual = run_child(corrupt, 'sim', 7)
    with pytest.raises(AssertionError, match='qacc:'):
        check(actual, reference)
