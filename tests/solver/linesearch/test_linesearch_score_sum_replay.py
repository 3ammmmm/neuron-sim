# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: batched PrimalSearch/PrimalEval sum.
"""Replay the line-search delta sum from frozen candidate contributions; keep the reference in the parent."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def freeze(path, count, change):
    from neuron_sim.solver.linesearch import linesearch_delta_sum as score
    from neuron_sim.solver.linesearch.search_delta_sum import search_delta_sum

    index = np.arange(count)
    mass = (index % 7 - 4).astype(np.float32)
    rows = np.column_stack((index + 8, -index - 3.75)).astype(np.float32)
    active = np.column_stack((index % 3 != 1, index % 3 != 2))
    baseline = search_delta_sum(mass, rows, active)
    if change == 'mass':
        mass[-1] += .125
    elif change == 'masked-row':
        assert not active[-1, 1]
        rows[-1, 1] += 256
    expected = search_delta_sum(mass, rows, active)
    delta = np.zeros_like(mass)
    if change == 'mass':
        delta[-1] = .125
    np.testing.assert_array_equal(expected - baseline, delta, strict=True)

    group = (count + 127) // 128
    ports = {}
    for name, field, width, dtype in zip(score.BINDING.reads, (mass, rows, active), (1, 2, 2),
                                         (np.float32, np.float32, np.int32), strict=True):
        padded = np.zeros((128 * group, width), dtype)
        padded[:count] = field.reshape(count, width)
        ports[name] = padded.reshape(128, group, width, 1)
    np.savez(path, **ports)
    return expected


def replay(path, level, directory):
    from neuron_sim.solver.linesearch import linesearch_delta_sum as score
    from tests.support import kernel_contract_checks as _testing
    with np.load(path, allow_pickle=False) as packet:
        assert tuple(packet.files) == score.BINDING.reads
        args = tuple(packet[name] for name in score.BINDING.reads)
    _, group, rows, _ = args[1].shape
    kernel = score._build(rows, group)
    for field, shape, dtype in zip(args, kernel.shapes, kernel.dtypes, strict=True):
        assert field.shape == shape and field.dtype == dtype
    if level == 'nki':
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)
    elif level == 'trn2':
        from tests.constraint.core.test_efc_jac import compile_program

        actual, _, counts = compile_program(kernel, args, directory)
    else:
        raise ValueError(level)
    assert actual.shape == (128, group, 1, 1) and actual.dtype == np.float32
    np.save(directory / 'delta_sum.npy', actual, allow_pickle=False)


@pytest.mark.parametrize('count,change', [(1, 'base'), (7, 'base'), (129, 'base'), (129, 'mass'), (129, 'masked-row')])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_score_replay(tmp_path, count, change, level):
    packet = tmp_path / 'ports.npz'
    expected = freeze(packet, count, change)
    directory = tmp_path / level
    directory.mkdir()
    command = ('import sys; from pathlib import Path; '
               'from tests.solver.linesearch.test_linesearch_score_sum_replay import replay; '
               'packet, level, directory = sys.argv[1:]; replay(Path(packet), level, Path(directory))')
    result = subprocess.run([sys.executable, '-c', command,
                             str(packet), level, str(directory)], cwd=Path(__file__).resolve().parents[3],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    actual = np.load(directory / 'delta_sum.npy', allow_pickle=False).ravel()[:count]
    np.testing.assert_array_equal(actual, expected, strict=True)
