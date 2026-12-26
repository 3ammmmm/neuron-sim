"""Analytic shaft momentum and an independent row-space clutch solve, then changing clutch commands replayed through one program per static schedule."""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_clutch.reference import pgs_clutch
from neuron_sim.solver.pgs.pgs_clutch.reference import ClutchResult
from neuron_sim.solver.pgs.pgs_clutch.reference import pgs_clutch as reference
from tests.support import compiled
from tests.support.chip_probe import resources


def _pair(velocity, inverse, ratio, limit, command=1, seed=0, valid=False, rounds=1):
    def row(value):
        return np.full((len(velocity), 1), value, dtype=velocity.dtype)

    return pgs_clutch(velocity, np.broadcast_to(inverse, velocity.shape).astype(velocity.dtype),
                      [[0, 1]], row(ratio), row(limit), row(command), 0.25,
                      row(seed), np.full(row(0).shape, valid), [0], rounds)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('ratio', [-2, 2])
@pytest.mark.parametrize('direction', [-1, 1])
def test_analytic_sync(dtype, ratio, direction):
    free = np.array([[6, -1]], dtype=dtype) * direction
    result = _pair(free, [0.5, 0.125], ratio, 40)
    momentum = 2 * ratio * free[0, 0] + 8 * free[0, 1]
    common = momentum / (2 * ratio**2 + 8)
    np.testing.assert_array_equal(result.qvel, [[ratio * common, common]])
    np.testing.assert_array_equal(result.impulse, [[2 * (ratio * common - free[0, 0])]])
    assert result.connected.item() and result.slip.item() == result.slip_power.item() == 0
    held = _pair(result.qvel, [0.5, 0.125], ratio, 40, seed=result.impulse, valid=True)
    np.testing.assert_array_equal(held.qvel, result.qvel)
    np.testing.assert_array_equal(held.round_delta[:, 0], -result.impulse)
    assert held.impulse.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('ratio', [-2, 2])
def test_slip_budget_both_ends(dtype, ratio):
    free = np.array([[6, -1], [-6, 1]], dtype=dtype)
    result = _pair(free, [0.5, 0.125], ratio, 8, command=0.5, rounds=5)
    np.testing.assert_array_equal(result.impulse, [[-1], [1]])
    change = result.qvel - free
    np.testing.assert_array_equal(2 * change[:, :1], result.impulse)
    np.testing.assert_array_equal(8 * change[:, 1:], -ratio * result.impulse)
    np.testing.assert_array_equal(result.round_delta[:, 1:], 0)
    np.testing.assert_array_equal(result.slip, [[5 + ratio], [-5 - ratio]])
    np.testing.assert_array_equal(result.slip_power, 4 * (5 + ratio))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('inverse', 'expected', 'impulse'), [
    ([0, 0.5], [4, -2], -3), ([1, 0], [-2, 1], -6), ([0, 0], [4, 1], 0),
])
def test_prescribed_speed(dtype, inverse, expected, impulse):
    result = _pair(np.array([[4, 1]], dtype), inverse, -2, 32, seed=2, valid=True)
    np.testing.assert_array_equal(result.qvel, [expected])
    assert result.impulse.item() == impulse
    assert result.connected.item() == bool(impulse)
    assert result.slip_power.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_history_transitions(dtype):
    velocity = np.array([[4, 0]], dtype)
    seed, valid = 7, False
    for command, rounds, impulse, expected in [
        (1, 1, -1, [3, 1]), (0.25, 0, -0.25, [2.75, 1.25]),
        (0, 2, 0, [2.75, 1.25]), (1, 0, 0, [2.75, 1.25]),
        (1, 1, -0.75, [2, 2]), (1, 1, 0, [2, 2]),
    ]:
        result = _pair(velocity, [1, 1], 1, 4, command, seed, valid, rounds)
        np.testing.assert_array_equal(result.qvel, [expected])
        assert result.impulse.item() == impulse
        assert result.connected.item() == bool(command)
        assert result.round_delta.shape == (1, rounds, 1)
        if not command:
            np.testing.assert_array_equal(result.round_delta, 0)
            assert result.slip_power.item() == 0
        velocity, seed, valid = result.qvel, result.impulse, result.connected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_hold_under_load_then_reverse(dtype):
    velocity = np.array([[2, 2]], dtype)
    seed, valid = 0, False
    for load, impulse, expected in [(1, -0.5, [2.5, 2.5]), (1, -0.5, [3, 3]), (-4, 1, [0, 2])]:
        free = velocity + np.array([[load, 0]], dtype)
        result = _pair(free, [1, 1], 1, 4, seed=seed, valid=valid)
        np.testing.assert_array_equal(result.qvel, [expected])
        assert result.impulse.item() == impulse
        assert result.round_delta.item() == impulse - np.asarray(seed).item()
        assert result.slip_power.item() == (8 if load < 0 else 0)
        velocity, seed, valid = result.qvel, result.impulse, result.connected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('seed', 'valid'), [(1, False), (np.nan, True), (np.inf, True)])
def test_revoked_seed(dtype, seed, valid):
    free = np.array([[1, 3]], dtype)
    result = _pair(free, [1, 1], 1, 8, seed=seed, valid=valid, rounds=0)
    np.testing.assert_array_equal(result.qvel, free)
    assert result.impulse.item() == result.slip_power.item() == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('order', 'expected'), [([0, 1], [2, 1, 1]), ([1, 0], [2, 2, 0])])
def test_immediate_middle_shaft(dtype, order, expected):
    free = np.array([[4, 0, 0]], dtype)
    ones = np.ones((1, 2), dtype)
    result = pgs_clutch(free, np.ones_like(free), [[0, 1], [1, 2]], ones, 8 * ones, ones,
                        1, 0 * ones, ones.astype(bool), order, 1)
    np.testing.assert_array_equal(result.qvel, [expected])
    np.testing.assert_array_equal(result.slip, [[expected[0] - expected[1], expected[1] - expected[2]]])


def _reference(free, inverse, ratios, limits, commands, dt, seed, valid, order, rounds):
    left, right = ratios
    jac = np.array([[1, -left, 0], [0, 1, -right]])
    matrix = jac @ np.diag(inverse) @ jac.T
    bias = jac @ free
    bound = limits * commands * dt
    active = (matrix.diagonal() > 0) & (bound > 0)
    force = np.zeros(2)
    for row in range(2):
        if active[row] and valid[row]:
            force[row] = min(bound[row], max(-bound[row], seed[row]))
    history = [force.copy()]
    for _ in range(rounds):
        for row in order:
            if active[row]:
                other = 1 - row
                drive = -bias[row] - matrix[row, other] * force[other]
                force[row] = min(bound[row], max(-bound[row], drive / matrix[row, row]))
        history.append(force.copy())
    velocity = free + inverse * (jac.T @ force)
    slip = jac @ velocity
    trace = np.array(history)
    fields = velocity, force, active, slip, abs(slip * force / dt), trace[1:], np.diff(trace, axis=0)
    sums = {
        'qvel': abs(free) + inverse * (abs(jac.T) @ abs(force)),
        'slip': abs(jac) @ abs(velocity),
        'round_delta': abs(trace[1:]) + abs(trace[:-1]),
    }
    return fields, sums


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 129])
@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
@pytest.mark.parametrize('rounds', [1, 4])
def test_network_replay(dtype, nenv, order, rounds):
    rng = np.random.default_rng(82)
    velocity = rng.uniform(-1, 1, (nenv, 3)).astype(dtype)
    inverse = rng.uniform(0.5, 1, velocity.shape).astype(dtype)
    inverse[1::5, 0] = 0
    inverse[2::7, 1:] = 0
    ratio = rng.uniform(0.5, 1.5, (nenv, 2)).astype(dtype)
    ratio[:, 1] *= -1
    limit = rng.uniform(0.5, 2, ratio.shape).astype(dtype)
    seed = rng.uniform(-1, 1, ratio.shape).astype(dtype)
    valid = np.ones_like(seed, dtype=bool)
    valid[1::3, 0] = False
    dt = 0.5
    peak = 0
    for level in ([1, 1], [0.25, 0], [0, 1], [1, 0.5]):
        command = np.broadcast_to(np.array(level, dtype), ratio.shape).copy()
        command[1::2] = command[1::2, ::-1]
        inputs = velocity, inverse, ratio, limit, command, seed, valid
        saved = [value.copy() for value in inputs]
        result = pgs_clutch(velocity, inverse, [[0, 1], [1, 2]], ratio, limit, command,
                            dt, seed, valid, order, rounds)
        for original, current in zip(saved, inputs, strict=True):
            np.testing.assert_array_equal(original, current)
        references = [_reference(*(field[env].astype(float) for field in inputs[:5]), dt,
                                 seed[env].astype(float), valid[env], order, rounds) for env in range(nenv)]
        fields, sums = zip(*references, strict=True)
        for name, actual, values in zip(result._fields, result, zip(*fields, strict=True), strict=True):
            expected = np.stack(values)
            assert actual.shape == expected.shape
            if expected.dtype == np.bool_:
                assert actual.dtype == np.bool_
                np.testing.assert_array_equal(actual, expected)
            else:
                assert actual.dtype == dtype
                scale = abs(expected)
                count = 1
                if dtype == np.float32 and name in sums[0]:
                    scale = np.stack([terms[name] for terms in sums])
                    count = np.arange(1, rounds + 1)[None, :, None] if name == 'round_delta' else rounds
                error = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * count * (1 + scale))
                assert error.max() <= 1
                peak = max(peak, error.max())
        np.testing.assert_array_equal(result.qvel[inverse == 0], velocity[inverse == 0])
        for field in (result.impulse, result.slip_power):
            np.testing.assert_array_equal(field[~result.connected], 0)
        for field in (result.round_impulse, result.round_delta):
            np.testing.assert_array_equal(field.transpose(0, 2, 1)[~result.connected], 0)
        velocity, seed, valid = result.qvel, result.impulse, result.connected


LIMIT = 16 * np.finfo(np.float32).eps
CASES = [((0,), 0), ((0,), 3), ((0, 1), 1), ((1, 0), 1), ((1, 0), 4)]
FRAMES = ((1.25, 4, .5), (.25, -5, .25), (-.2, 0, .3), (1, 3, .4), (.5, -6, .25), (.5, 8, .25))


def _compiled(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert report['instructions']['DMA'] == kernel.instructions['DMA']
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.output_names))]

    def replay(*batch):
        for name, value in zip(kernel.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in outputs)

    for actual, expected in zip(replay(*args), initial, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    return replay


def _run(kernel, launch, data, rounds, *, disturb_padding=False):
    chunks = []
    rows = data.ratio.shape[1]
    for batch, args in enumerate(kernel.batches(data)):
        count = min(128, data.nenv - 128 * batch)
        if disturb_padding and count < 128:
            args[0][count:] = -31
            args[6][count:] = np.nan
        outputs = launch(*args)
        fields = []
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            width = data.qvel.shape[1] if name == 'qvel' else rows
            trace = name.startswith('round_')
            assert tile.shape == (128, 1, rounds if trace else 1, width)
            assert tile.dtype == (np.int32 if name == 'connected' else np.float32)
            fields.append(tile[:count, 0] if trace else tile[:count, 0, 0])
        chunks.append(fields)
    assert len(chunks) == (data.nenv + 127) // 128
    values = [np.concatenate(parts) for parts in zip(*chunks, strict=True)]
    if not rounds:
        values.extend(np.empty((data.nenv, 0, rows), np.float32) for _ in range(2))
    return ClutchResult(*values)


def _check(data, pairs, order, rounds, actual):
    expected = reference(data.qvel, data.inv_inertia, pairs, data.ratio, data.torque_limit, data.engagement,
                         data.dt[0], data.initial_impulse, data.initial_valid, order, rounds)
    np.testing.assert_array_equal(actual.connected, expected.connected.astype(np.int32), strict=True)
    fixed = data.inv_inertia == 0
    np.testing.assert_array_equal(actual.qvel[fixed].view('u4'), expected.qvel[fixed].view('u4'))
    for name in ('impulse', 'slip_power', 'round_impulse', 'round_delta'):
        value = getattr(actual, name)
        mask = ~expected.connected
        if value.ndim == 3:
            mask = np.broadcast_to(mask[:, None], value.shape)
        np.testing.assert_array_equal(value[mask].view('u4'), getattr(expected, name)[mask].view('u4'))
    worst = (0., '', 0)
    absolute = 0.
    for name in expected._fields:
        if name == 'connected' or not getattr(expected, name).size:
            continue
        target = getattr(expected, name).astype(np.float64)
        error = abs(getattr(actual, name) - target)
        fraction = error / (LIMIT * (abs(target) + 1))
        index = np.unravel_index(fraction.argmax(), fraction.shape)
        assert fraction.max() <= 1, (name, index, fraction.max(), target[index], getattr(actual, name)[index])
        worst = max(worst, (float(fraction.max()), name, int(index[0])))
        absolute = max(absolute, float(error.max()))
    return *worst, absolute


def _exercise(order, rounds, folder=None, sizes=(1, 7, 129)):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_clutch import kernel as pgs_clutch

    rows = len(order)
    pairs = [(row, row + 1) for row in range(rows)]
    kernel = pgs_clutch.build(shaft_id=pairs, order=order, iterations=rounds)
    assert kernel.writes == ClutchResult._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY

    def simulate(*args):
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)

    launch = simulate if folder is None else None
    peak = (0., '', 0, 0, 0)
    absolute = 0.
    for nenv in sizes:
        rng = np.random.default_rng(182 + nenv)
        speed = rng.uniform(-1, 1, (nenv, rows + 1)).astype('f')
        seed = rng.uniform(-2, 2, (nenv, rows)).astype('f')
        valid = np.ones(seed.shape, bool)
        seed[1::5] = np.nan
        seed[2::5] = np.inf
        valid[3::5] = False
        speed[0] = 0
        seed[0] = 9 if not rounds else 0
        for step, (command, load, timestep) in enumerate(FRAMES):
            free = speed.copy()
            free[0, 0] += load
            inverse = rng.uniform(.5, 1, speed.shape).astype('f')
            inverse[1::5, 0] = 0
            inverse[2::7, 1:] = 0
            inverse[4::9] = 0
            inverse[0] = 1
            ratio = rng.uniform(.5, 1.5, seed.shape).astype('f')
            ratio[:, -1] *= -1
            ratio[0] = 1
            limit = rng.uniform(.5, 3, seed.shape).astype('f')
            limit[0] = 8 if rows == 2 else 4
            limit[5::9, 0] = 0
            engagement = np.full(seed.shape, command, 'f')
            engagement[1::3, 0] = 1 - command
            dt = np.full(nenv, timestep, 'f')
            data = SimpleNamespace(nenv=nenv, qvel=free, inv_inertia=inverse, ratio=ratio, torque_limit=limit,
                                   engagement=engagement, dt=dt, initial_impulse=seed, initial_valid=valid)
            if launch is None:
                launch = _compiled(kernel, next(kernel.batches(data)), folder)
            actual = _run(kernel, launch, data, rounds)
            checked = [_check(data, pairs, order, rounds, actual)]
            if rows == 1 and rounds and step in (1, 4, 5):
                assert actual.impulse[0, 0] == {1: .25, 4: .5, 5: -.5}[step]
                assert actual.slip[0, 0] * actual.impulse[0, 0] < 0
                assert actual.slip_power[0, 0] > 0
            if rows == 1 and step == 3 and not rounds:
                assert actual.connected[0, 0] and actual.impulse[0, 0] == 0
            if rows == 2 and rounds == 1 and step == 0:
                np.testing.assert_array_equal(actual.qvel[0], [2, 1, 1] if order[0] == 0 else [2, 2, 0])
            if nenv == 129 and step == 1:
                padded = _run(kernel, launch, data, rounds, disturb_padding=True)
                for before, after in zip(actual, padded, strict=True):
                    np.testing.assert_array_equal(before, after, strict=True)
                free[-1, 0] += 7
                changed = _run(kernel, launch, data, rounds)
                checked.append(_check(data, pairs, order, rounds, changed))
                for before, after in zip(actual, changed, strict=True):
                    np.testing.assert_array_equal(before[:-1], after[:-1])
                assert changed.qvel[-1, 0] != actual.qvel[-1, 0]
            for fraction, name, env, error in checked:
                peak = max(peak, (fraction, name, env, nenv, step))
                absolute = max(absolute, error)
            speed, seed, valid = actual.qvel, actual.impulse, actual.connected.astype(bool)


@pytest.mark.simulator
@pytest.mark.parametrize('order, rounds', CASES)
def test_nki(order, rounds):
    _exercise(order, rounds)


@pytest.mark.compiled
@pytest.mark.parametrize('order, rounds', CASES)
def test_trn2(order, rounds, tmp_path):
    _exercise(order, rounds, tmp_path)


@pytest.mark.simulator
def test_nki_missing_shared_write(monkeypatch):
    from neuron_sim.solver.pgs.pgs_clutch import kernel as pgs_clutch

    commit = pgs_clutch._commit

    def omit_second(cx, velocity, pair, first, second, delta):
        zero = cx.binary('fill', second, 0.)
        commit(cx, velocity, pair, first, zero, delta)
        cx.release(zero)

    monkeypatch.setattr(pgs_clutch, '_commit', omit_second)
    with pytest.raises(AssertionError, match='qvel'):
        _exercise((0, 1), 1, sizes=(1,))
