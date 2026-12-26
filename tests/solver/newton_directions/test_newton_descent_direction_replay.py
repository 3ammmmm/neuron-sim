"""Freeze reference Newton direction answers, then replay the direction kernel from curvature and gradient alone."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.primitives.test_chol import compile_and_simulate
from tests.primitives.test_chol import _assert_close, check_residual

MODULE = 'tests.solver.newton_directions.test_newton_descent_direction_replay'


def freeze(path, nenv):
    from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction

    rng = np.random.default_rng(8008)
    h = np.empty((nenv, 2, 2), np.float32)
    h[:, 0, 1] = h[:, 1, 0] = rng.uniform(.5, 2, nenv)
    h[:, 0, 0], h[:, 1, 1] = rng.uniform(3, 6, (2, nenv))
    grad = rng.normal(size=(nenv, 2)).astype(np.float32)
    witnesses = min(nenv, 4)
    h[:witnesses] = [[4, 2], [2, 5]]
    grad[:witnesses] = np.array([[-4, 2], [-4, 2], [4, -2], [0, 0]])[:witnesses]
    if witnesses >= 2:
        h[1, 0, 1] = h[1, 1, 0] = -2
    np.savez(path, h=h, grad=grad, direction=newton_direction(h, grad))


def replay(path, level, records):
    import nki

    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction
    from tests.support import kernel_contract_checks as _testing

    records.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as packet:
        h, grad = packet['h'], packet['grad']
        nenv, size = grad.shape
        group = (nenv + 127) // 128
        rows = np.arange(128 * group).reshape(128, group) % nenv
        program = _newton_direction.build(nv=size, G=group)
        ports = h[rows], grad[rows]
        if level == 'nki':
            with _testing.simulator_only():
                output = nki.simulate(program.function)(*ports)
        elif level == 'compiled':
            output = compile_and_simulate(program, *ports, records)
        else:
            raise ValueError(level)
        np.save(records / 'direction.npy', output, allow_pickle=False)
        assert output.shape == ports[1].shape and output.dtype == np.float32
        direction = output.reshape(-1, size)[:nenv]
        expected = packet['direction']
        _assert_close(direction, expected)
        check_residual(h, direction[..., None], -grad[..., None], 'kernel')


def run_replay(path, level):
    records = path.parent / level
    records.mkdir()
    code = ('import sys; from pathlib import Path; '
            f'from {MODULE} import replay; replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    result = subprocess.run([sys.executable, '-c', code, str(path), level, str(records)],
                            cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
    (records / 'stdout.log').write_text(result.stdout)
    (records / 'stderr.log').write_text(result.stderr)
    return result


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_replay(tmp_path, nenv):
    path = tmp_path / 'system.npz'
    freeze(path, nenv)
    for level in ('nki', 'compiled'):
        result = run_replay(path, level)
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fault', ['diagonal', 'gradient_sign'])
def test_changed_input(tmp_path, level, fault):
    path = tmp_path / 'system.npz'
    freeze(path, 7)
    with np.load(path, allow_pickle=False) as packet:
        changed = dict(packet)
    if fault == 'diagonal':
        changed['h'] *= np.eye(changed['h'].shape[-1], dtype=np.float32)
    else:
        changed['grad'] *= -1
    corrupted = tmp_path / 'changed.npz'
    np.savez(corrupted, **changed)
    result = run_replay(corrupted, level)
    assert result.returncode == 1, result.stdout + result.stderr
    assert 'AssertionError: solve_m_residual:' in result.stderr, result.stderr
