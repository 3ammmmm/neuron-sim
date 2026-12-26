"""Standalone implicit PD: independent balances and real NKI launches.

Compiled implicit PD: rebind one scalar in the last real environment.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.pd import implicit_pd_scalar

CASES = {
    "free": (2, -1, 3, 4, -2, 0, 0, 0, 0.25),
    "external_only": (4, 1, -1, 3, 1, 0, 0, -8, 0.5),
    "damping": (1, 2, -3, -1, 0, 0, 6, 0, 0.5),
    "position": (2, -1, 2, 4, 5, 12, 0, 0, 0.125),
    "moving_target": (0.75, 1, -2, -3, 2.5, 4, 3, 1, 0.25),
    "small_step": (0.12, -0.3, 0.6, 1.1, -0.9, 31, 1.3, -2.1, 0.003),
    "heavy": (37, 2.5, -4, -1, 3, 17, 8, -11, 0.75),
    "stiff": (1, 0, 0, 1057 / 1024, 0, 65536, 256, 0, 0.125),
    "balanced": (3, 1, 0, 2, -1, 6, 2, -4, 0.5),
    "tracking": (2, 1, -2, 0, -2, 4, 2, 0, 0.5),
    "joint": (1, 0, 1, 5, 0, 2, 1, 1, 1),
}

CHANGES = {"inertia": 5, "target_qpos": -3, "target_qvel": -4, "kp": 0, "kd": 0}


def _solve(row):
    mass, pos, vel, goal, speed, kp, kd, load, dt = row.astype(np.float64)
    matrix = [[1, -dt, 0], [0, mass, -dt], [kp, kd, 1]]
    rhs = [pos, mass * vel + dt * load, kp * goal + kd * speed]
    return np.linalg.solve(matrix, rhs)


def _compare(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields("integrate_euler", "*", {"qpos": actual[0], "qvel": actual[1]},
                                  {"qpos": expected[0], "qvel": expected[1]})
    _testing.assert_kernel_fields("actuation", "*", {"actuator_force": actual[2]}, {"actuator_force": expected[2]})


def _check(inputs, actual):
    numpy_ref = np.asarray(implicit_pd_scalar.step(*inputs))
    solved = np.apply_along_axis(_solve, 0, inputs).astype(np.float32)
    _compare(actual, numpy_ref)
    _compare(actual, solved)
    mass, pos, vel, goal, speed, kp, kd, load, dt = inputs
    end_pos, end_vel, force = actual
    _compare(actual, (pos + dt * end_vel, vel + dt * (force + load) / mass,
                      kp * (goal - end_pos) + kd * (speed - end_vel)))
    return np.max(abs(actual - numpy_ref).reshape(3, -1), axis=1)


@pytest.mark.simulator
@pytest.mark.parametrize("case", CASES)
def test_equations(case):
    from neuron_sim.actuation.pd import implicit_pd
    from tests.support import kernel_contract_checks as _testing

    inputs = np.array(CASES[case], np.float32)
    with _testing.simulator_only():
        actual = np.asarray(implicit_pd.step(*inputs))
    _check(inputs, actual)
    if case in ("free", "external_only", "tracking"):
        assert actual[2] == 0
    if case in ("position", "damping"):
        assert actual[1] > inputs[2] and actual[2] > 0
    if case == "balanced":
        np.testing.assert_array_equal(actual, [1, 0, 4])


@pytest.mark.simulator
def test_feedback_time_exact():
    from neuron_sim.actuation.pd import implicit_pd
    from tests.support import kernel_contract_checks as _testing

    inputs = np.array(CASES["joint"], np.float32)
    mass, pos, vel, goal, speed, kp, kd, load, dt = inputs
    explicit = vel + dt * (kp * (goal - pos) + kd * (speed - vel) + load) / mass
    damping_only = (mass * vel + dt * (kp * (goal - pos) + kd * speed + load)) / (mass + dt * kd)
    with _testing.simulator_only():
        result = implicit_pd.step(*inputs)
    assert explicit == 11 and damping_only == 6
    np.testing.assert_array_equal(result, [3, 3, 1])


def _batch(nenv):
    rows = np.array(list(CASES.values()), np.float32)
    return rows[np.arange(nenv) % len(rows)].T


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_runtime_rebind_and_tail(nenv):
    from neuron_sim.actuation.pd import implicit_pd
    from tests.support import kernel_contract_checks as _testing

    inputs = _batch(nenv)
    inputs[:, -1] = CASES["joint"]
    with _testing.simulator_only():
        kernel = implicit_pd.build()
        results = []
        with patch.object(kernel, "simulate_batch", wraps=kernel.simulate_batch) as launch:
            for goal, speed, kp, kd in ((5, 0, 2, 1), (-3, -1, 2, 1), (-3, -1, 0, 0)):
                inputs[3:7, -1] = goal, speed, kp, kd
                before = inputs.copy()
                state = kernel.simulate(implicit_pd.bind(*inputs))
                np.testing.assert_array_equal(inputs, before)
                results.append((before, np.stack([state.next_qpos, state.next_qvel, state.actuator_force])))
        assert launch.call_count == 3 * ((nenv + 127) // 128)
    for sample, actual in results:
        _check(sample, actual)
        np.testing.assert_array_equal(actual[:, :-1], results[0][1][:, :-1])
    first, changed, disabled = (result[:, -1] for sample, result in results)
    assert changed[1] < disabled[1] < first[1]
    assert changed[2] < disabled[2] == 0 < first[2]


@pytest.mark.simulator
def test_broadcast():
    from neuron_sim.actuation.pd import implicit_pd
    from tests.support import kernel_contract_checks as _testing

    inputs = (np.array([[1], [4]], np.float32), 0, 1, np.array([-3, 0, 5], np.float32), 0, 2, 1, 1, 1)
    with _testing.simulator_only():
        actual = np.stack(implicit_pd.step(*inputs))
    assert actual.shape == (3, 2, 3)
    _check(np.stack(np.broadcast_arrays(*inputs)).astype(np.float32), actual)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_padding_isolation(nenv):
    from neuron_sim.actuation.pd import implicit_pd
    from tests.support import kernel_contract_checks as _testing

    inputs = _batch(nenv)
    with _testing.simulator_only():
        kernel = implicit_pd.build()
        args = list(kernel.batches(implicit_pd.bind(*inputs)))[-1]
        valid = nenv % 128
        original = kernel.simulate_batch(*args)
        for field, value in zip(args, CASES["heavy"], strict=True):
            field[valid:] = value
        changed = kernel.simulate_batch(*args)
    for before, after in zip(original, changed, strict=True):
        np.testing.assert_array_equal(before[:valid], after[:valid])
        assert not np.array_equal(before[valid:], after[valid:])


@pytest.mark.simulator
@pytest.mark.parametrize("index,value", [(0, 0), (8, -1), (5, -1), (6, -1)])
def test_invalid_tail(index, value):
    from neuron_sim.actuation.pd import implicit_pd

    inputs = _batch(129)
    inputs[index, -1] = value
    with pytest.raises(ValueError):
        implicit_pd.step(*inputs)


@pytest.mark.simulator
def test_inline_lifetime():
    from neuron_sim.actuation.pd import implicit_pd
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(4)
    for name in implicit_pd.BINDING.reads + implicit_pd.BINDING.writes:
        cx.fields[name] = cx.temp(1, 1)
    resident = cx.live
    implicit_pd.emit(cx, None, ())
    assert cx.live == resident and cx.instructions["DMA"] == 0
    assert all(tile.slot not in cx.free for tile in cx.fields.values())
    assert cx.peak == implicit_pd.build(G=4).sbuf_peak <= _conv.CAPACITY


@pytest.mark.simulator
@pytest.mark.compiled
def test_compiled_batch(tmp_path):
    from neuron_sim.actuation.pd import implicit_pd
    from tests.support import kernel_contract_checks as _testing
    from tests.support.compiled import fresh

    compiler = fresh()
    inputs = _batch(128)
    with _testing.simulator_only():
        kernel = implicit_pd.build()
        args = next(kernel.batches(implicit_pd.bind(*inputs)))
        simulated = kernel.simulate_batch(*args)
    neff, compiled = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    for result in (simulated, compiled):
        _check(inputs, np.stack(result).reshape(3, 128))


def _frames(nenv, field):
    from neuron_sim.actuation.pd import implicit_pd

    env = np.arange(nenv, dtype=np.float32)
    first = np.stack((2 + env / 64, -1 + env / 128, 1 - env / 64, 4 + env / 32,
                      -2 + env / 128, 3 + env / 64, 2 + env / 128, env / 32 - 1, 0.25 + env / 512))
    first[:, -1] = CASES["joint"]
    second = first.copy()
    second[implicit_pd.BINDING.reads.index(field), -1] = CHANGES[field]
    return first, second


def _compiled(kernel, inputs, folder):
    from neuron_sim.actuation.pd import implicit_pd
    from tests.support import compiled

    chunks = []
    batches = kernel.batches(implicit_pd.bind(*inputs))
    for start, args in zip(range(0, inputs.shape[1], 128), batches, strict=True):
        rows = inputs[:, start:start + 128]
        count = rows.shape[1]
        for arg, expected in zip(args, rows, strict=True):
            np.testing.assert_array_equal(arg[:count, 0, 0, 0], expected, strict=True)
        artifacts = folder / str(start // 128)
        artifacts.mkdir(parents=True)
        neff, output = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts), simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        assert len(output) == 3
        for tile in output:
            assert tile.shape == (128, 1, 1, 1) and tile.dtype == np.float32
        actual = np.stack(output)[:, :count, 0, 0, 0]
        _check(rows, actual)
        chunks.append(actual)
    result = np.concatenate(chunks, axis=1)
    assert result.shape == (3, inputs.shape[1])
    _check(inputs, result)
    return result


@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("field", CHANGES)
def test_compiled_rebind(field, nenv, tmp_path):
    from neuron_sim.actuation.pd import implicit_pd

    kernel = implicit_pd.build()
    first, second = _frames(nenv, field)
    before = _compiled(kernel, first, tmp_path / "first")
    after = _compiled(kernel, second, tmp_path / "second")
    np.testing.assert_array_equal(before[:, -1], [3, 3, 1])
    np.testing.assert_array_equal(after[:, :-1], before[:, :-1], strict=True)
    assert np.all(after[:, -1] != before[:, -1])
