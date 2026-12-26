# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
"""Scalar friction witness of the accepted-improvement stop, replayed at the post-search boundary."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch import test_newton_accepted_improvement_stop

MODULE = 'tests.solver.newton.test_newton_stop_replay'
FIELDS = {'start', 'weight', 'alpha', 'delta', 'slope', 'valid_count', 'tolerance', 'ls_iterations',
          'iterations', 'completed'}


def freeze(path, count, last_first):
    starts = np.array([15 / 32, 5 / 32], np.float32)
    start = starts[(np.arange(count) + last_first) % 2]
    alpha = np.tile(np.array([0, 1, 1/3, 2/3], np.float32), (count, 1))
    alpha[start < 1/3, -1] = alpha[0, 2] * (np.float32(0.5) / (1.5 + alpha[0, 2]))
    position = start[:, None] - alpha
    weight = np.float32(32)
    assert np.all(np.abs(position) * weight > 1)
    delta = alpha**2 / 2 + np.where(position > 0, -alpha, np.abs(position) - start[:, None])
    slope = alpha - np.sign(position)
    np.savez(path, start=start, weight=weight, alpha=alpha, delta=delta, slope=slope,
             valid_count=np.full(count, alpha.shape[1], np.int32), tolerance=np.float32(3/32),
             ls_iterations=np.int32(4), iterations=np.int32(100), completed=np.int32(1))


def load(path):
    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == FIELDS
        return SimpleNamespace(**dict(packet))


def exact(metrics, name, actual, expected):
    result = metrics.check_array(name, actual, expected, 1, 0, np.float32)
    assert result.ok and result.n == expected.size, result.line()


def reference(packet, metrics, monkeypatch):
    model, data, _ = test_newton_accepted_improvement_stop.scalar_problem(packet.start, packet.start, np.float32, iterations=int(packet.ls_iterations),
                                         tolerance=float(packet.tolerance))
    model = replace(model, opt=replace(model.opt, iterations=int(packet.iterations)))
    data = data.replace(efc_D=np.full_like(data.efc_D, packet.weight))
    ctx = test_newton_accepted_improvement_stop.init_context(model, data, data.qacc_smooth)
    endpoint, alpha, delta, trace = test_newton_accepted_improvement_stop.observe((model, data, replace(ctx, search=-np.ones_like(ctx.qacc))),
                                               monkeypatch)
    for field, column in [('alpha', packet.alpha), ('cost', packet.delta), ('deriv_0', packet.slope)]:
        exact(metrics, field, np.stack([getattr(point, field) for point in trace], axis=1), column)
    matches = (packet.alpha == alpha[:, None]) & (packet.delta == delta[:, None])
    assert np.all(matches.sum(axis=1) == 1)
    index = matches.argmax(axis=1).astype(np.int32)
    lanes = np.arange(index.size)
    step = packet.alpha[lanes, index]

    def decision(source):
        return test_newton_accepted_improvement_stop.another_round(model, data, endpoint, int(packet.completed), (step, packet.delta[lanes, source]))

    last = packet.valid_count - 1
    earlier = packet.start == 15/32
    np.testing.assert_array_equal(index, np.where(earlier, 2, 3))
    np.testing.assert_array_equal(decision(last), np.zeros_like(earlier))
    np.testing.assert_array_equal(decision(last - 1), np.ones_like(earlier))
    bit = decision(index)
    np.testing.assert_array_equal(bit, earlier)
    return index, alpha, delta, bit.astype(np.int32)


def launch(kernel, operands, count, backend, folder):
    """Physical tile convention; independent simulator/NEFF paths."""
    from tests.support import kernel_contract_checks as _testing

    lanes = np.arange(128 * kernel.G) % count
    args = tuple(value[lanes].reshape(shape) for value, shape in zip(operands, kernel.shapes, strict=True))
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = kernel.simulate_batch(*args)
    elif backend == 'trn2':
        folder.mkdir()
        outputs, _, _ = compile_program(kernel, args, folder)
    else:
        raise ValueError(backend)
    if not isinstance(outputs, tuple):
        outputs = (outputs,)
    assert all(out.shape == (128, kernel.G, 1, 1) for out in outputs)
    return tuple(out.reshape(-1)[:count] for out in outputs)


def replay(path, backend, output):
    from neuron_sim.solver.linesearch import budget_batch_exit as _budget_batch_exit
    from neuron_sim.solver.newton import newton_continue as _newton_continue

    packet = load(path)
    count = len(packet.start)
    group = (count + 127) // 128
    model = SimpleNamespace(opt=SimpleNamespace(ls_iterations=1,
                                                tolerance=float(packet.tolerance)))
    columns = [np.pad(values, ((0, 0), (0, 1))) for values in (packet.alpha, packet.delta, packet.slope)]
    done = (np.arange(5) >= packet.valid_count[:, None]).astype(np.int32)
    operands = (*columns, done, packet.valid_count)
    index, alpha, delta = launch(_budget_batch_exit.build(model, group), operands, count, backend,
                                 output.with_suffix('.select'))
    assert index.dtype == np.int32 and np.all((0 <= index) & (index < packet.valid_count))
    position = packet.start - alpha
    row_force = -np.clip(position * packet.weight, -1, 1)
    grad = -alpha - row_force
    stiffness = np.where(np.abs(position * packet.weight) < 1, packet.weight, np.float32(0))
    remaining = np.full(count, packet.completed < packet.iterations, np.int32)
    operands = (alpha, delta, np.ones_like(alpha), np.abs(grad), 0.5 * grad**2 / (1 + stiffness), remaining)
    bit, = launch(_newton_continue.build(model, group), operands, count, backend, output.with_suffix('.stop'))
    np.savez(output, index=index, alpha=alpha, delta=delta, bit=bit)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('count,last_first', [(1, False), (1, True), (7, False), (129, True)])
def test_frozen_stop(tmp_path, monkeypatch, count, last_first):
    from tests.support.mujoco_reference.kernel_compare import metrics

    path = tmp_path / 'input.npz'
    freeze(path, count, last_first)
    path.chmod(0o444)
    index, alpha, delta, bit = reference(load(path), metrics, monkeypatch)
    command = (f'import sys; from pathlib import Path; from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    for backend in ('nki', 'trn2'):
        output = tmp_path / f'{backend}.npz'
        subprocess.run([sys.executable, '-c', command, path, backend, output], check=True,
                       cwd=Path(__file__).resolve().parents[3])
        with np.load(output, allow_pickle=False) as actual:
            np.testing.assert_array_equal(actual['index'], index, strict=True)
            np.testing.assert_array_equal(actual['bit'], bit, strict=True)
            exact(metrics, 'alpha', actual['alpha'], alpha)
            exact(metrics, 'delta_cost', actual['delta'], delta)


@pytest.mark.simulator
@pytest.mark.parametrize('offset,last_first', [(-1, False), (-2, True)])
def test_miswired_gain(tmp_path, monkeypatch, offset, last_first):
    """Change only the gain wire; the accepted index, step and endpoint gates stay intact."""
    from neuron_sim.solver.linesearch import budget_batch_exit as _budget_batch_exit

    select = _budget_batch_exit.emit

    def miswire(context, steps, costs, slopes, done, budget):
        index, alpha, delta = select(context, steps, costs, slopes, done, budget)
        context.issue('copy', delta, costs.rows(4 + offset, 1))
        return index, alpha, delta

    path, output = tmp_path / 'input.npz', tmp_path / 'fault.npz'
    freeze(path, 1, last_first)
    monkeypatch.setattr(_budget_batch_exit, 'emit', miswire)
    replay(path, 'nki', output)
    with np.load(output, allow_pickle=False) as actual:
        assert actual['index'].item() == (3 if last_first else 2)
        expected = np.array([not last_first], np.int32)
        np.testing.assert_array_equal(actual['bit'], 1 - expected, strict=True)
