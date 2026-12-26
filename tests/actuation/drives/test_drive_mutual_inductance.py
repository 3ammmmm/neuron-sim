"""Closed-form pairs and independent dense current-increment solves.

Two independent execution paths against the float32 winding reference.
"""

from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_mutual_inductance import reference as drive
from neuron_sim.actuation.drives.drive_mutual_inductance import reference as numpy_ref
from tests.support import compiled


def _compare(actual, expected, scale=None):
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * np.finfo(actual.dtype).eps * (scale + 1)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0)
    assert ratio <= 1, (ratio, actual, expected)


def _pair(dtype, mutual=1):
    return dict(actuator_moment=np.array([[[[1, -1], [-2, 0]]]], dtype), qvel=np.zeros((1, 2), dtype),
                current=np.zeros((1, 1, 2), dtype), voltage=[6, 0], resistance=[2, 4],
                inductance=[[2, mutual], [mutual, 3]], timestep=0.5, emf_constant=[1, 2], torque_constant=[2, 3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mutual', [0, 1, -1])
def test_reference_pair(dtype, mutual):
    result = drive.run(**_pair(dtype, mutual))
    amps = np.array([15, -3 * mutual]) / (15 - mutual**2)
    _compare(result.current[0, 0], amps)
    _compare(result.actuator_force[0, 0], amps * [2, 3])
    _compare(result.copper_loss[0, 0], amps**2 * [2, 4])
    if not mutual:
        assert result.current[0, 0, 1] == 0
    assert not result.bad_env.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_exchange(dtype):
    state = _pair(dtype)
    state.update(inductance=[[2, -1], [-1, 2]], resistance=2, torque_constant=3, emf_constant=1,
                 current=np.array([[[0.5, -1]]], dtype), qvel=np.array([[1, 3]], dtype))
    first = drive.run(**state)
    for key in ('current', 'actuator_moment'):
        state[key] = state[key][:, :, ::-1]
    state['voltage'] = state['voltage'][::-1]
    second = drive.run(**state)
    assert not first.bad_env.any() and not second.bad_env.any()
    for original, swapped in zip(first[:-2], second[:-2], strict=True):
        _compare(swapped, original[..., ::-1].astype(float))
    _compare(second.qfrc_actuator, first.qfrc_actuator.astype(float))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_feedback_and_commit(dtype):
    state = _pair(dtype)
    state.update(qvel=np.array([[1, -1]], dtype), voltage=[0, 0], current_limit=[0.25, 0.125])
    result = drive.run(**state)
    np.testing.assert_array_equal(result.back_emf[0, 0], [2, -4])
    _compare(result.raw_current[0, 0], np.array([-7, 7]) / 14)
    np.testing.assert_array_equal(result.current[0, 0], [-0.25, 0.125])
    np.testing.assert_array_equal(result.actuator_force[0, 0], [-0.5, 0.375])
    np.testing.assert_array_equal(result.copper_loss[0, 0], [0.125, 0.0625])
    np.testing.assert_array_equal(result.qfrc_actuator[0], [-1.25, 0.5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_limited_history(dtype):
    state = _pair(dtype)
    first = drive.run(**state, current_limit=[0.25, 0])
    _compare(first.raw_current[0, 0], np.array([15, -3]) / 14)
    np.testing.assert_array_equal(first.current[0, 0], [0.25, 0])
    state.update(current=first.current, voltage=0)
    second = drive.run(**state)
    _compare(second.current[0, 0], np.array([2.25, 0.25]) / 14)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_open_and_reconnect(dtype):
    state = _pair(dtype)
    state['current'][0, 0] = [0.75, 9]
    result = drive.run(**state, enabled=[True, False])
    _compare(result.current[0, 0], np.array([1.5, 0]))
    for field in result[:-2]:
        assert field[0, 0, 1] == 0
    state.update(current=result.current, voltage=0)
    reconnected = drive.run(**state)
    _compare(reconnected.current[0, 0], np.array([13.5, 1.5]) / 14)
    opened = drive.run(**state, enabled=False)
    for field in opened:
        assert not field.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reference_zero_step(dtype):
    state = _pair(dtype)
    state.update(timestep=0, current=np.array([[[0.3, -0.2]]], dtype))
    np.testing.assert_array_equal(drive.run(**state).current, state['current'])


def _batch(dtype, nenv):
    rng = np.random.default_rng(77)
    shape = (nenv, 2, 4)

    def sample(size):
        return rng.uniform(-1, 1, size).astype(dtype)

    basis = sample(shape + (4,)).astype(float)
    matrix = np.eye(4) + basis @ basis.swapaxes(-1, -2)
    return dict(actuator_moment=sample(shape + (3,)), qvel=sample((nenv, 3)), current=sample(shape),
                voltage=4 * sample(shape), resistance=np.abs(sample(shape)), inductance=matrix.astype(dtype),
                timestep=dtype(0.2), emf_constant=sample(shape), torque_constant=sample(shape),
                current_limit=np.abs(sample(shape)), enabled=sample(shape) > -0.6)


def _reference_check(state, bad):
    result = drive.run(**state)
    dtype = state['current'].dtype
    assert result.bad_env.dtype == np.bool_
    np.testing.assert_array_equal(result.bad_env, bad)
    inputs = {key: value.astype(float) for key, value in state.items()}
    moment = inputs['actuator_moment']
    terms = moment * inputs['qvel'][:, None, None, :]
    active = state['enabled'] & ~bad[:, None, None]
    velocity = np.where(active, terms.sum(axis=-1), 0)
    emf = velocity * inputs['emf_constant']
    raw = np.zeros_like(velocity)
    for env, group in np.ndindex(velocity.shape[:2]):
        indices = np.flatnonzero(active[env, group])
        if not indices.size:
            continue
        key = env, group, indices
        block = inputs['inductance'][env, group][np.ix_(indices, indices)]
        old = inputs['current'][key]
        ohms = inputs['resistance'][key]
        residual = inputs['voltage'][key] - emf[key] - ohms * old
        raw[key] = old + np.linalg.solve(block / inputs['timestep'] + np.diag(ohms), residual)
    amps = np.sign(raw) * np.minimum(np.abs(raw), inputs['current_limit'])
    force = inputs['torque_constant'] * amps
    loss = inputs['resistance'] * amps**2
    contributions = force[..., None] * moment
    expected = velocity, emf, raw, amps, force, loss, contributions.sum(axis=(1, 2))
    scales = {'actuator_velocity': np.abs(terms).sum(axis=-1), 'qfrc_actuator': np.abs(contributions).sum(axis=(1, 2))}
    for name, actual, target in zip(result._fields[:-1], result[:-1], expected, strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        _compare(actual, target, scales.get(name))
        assert not actual[bad if name == 'qfrc_actuator' else ~active].any()
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_dense_steps(dtype, nenv):
    state = _batch(dtype, nenv)
    bad = np.zeros(nenv, bool)
    for step in range(4):
        snapshot = {key: value.copy() for key, value in state.items()}
        result = _reference_check(state, bad)
        for key, value in state.items():
            np.testing.assert_array_equal(value, snapshot[key])
        state['current'] = result.current
        state['voltage'] *= -1
        state['enabled'][:, :, step] = True


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mixed_invalid(dtype):
    state = _batch(dtype, 129)
    blocks = state['inductance']
    blocks[0, 0, 0, 1] += 1
    blocks[1, 1] = np.eye(4)
    blocks[1, 1, :2, :2] = 2
    blocks[2, 0, 1, 1] = -1
    blocks[3, 1, 3, 3] = np.inf
    blocks[4, 0, 1, 2] = np.nan
    blocks[128, 1] = np.eye(4)
    blocks[128, 1, 0, 1] = blocks[128, 1, 1, 0] = 1.125
    state['resistance'][128, 1] = 4
    state['enabled'][128] = True
    state['enabled'][2, 0] = False
    bad = np.zeros(129, bool)
    bad[[0, 1, 2, 3, 4, 128]] = True
    with np.errstate(all='raise'):
        _reference_check(state, bad)


def _launch(level, state, folder):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.drive_mutual_inductance import kernel as drive

    nenv, groups, width = shape = state['current'].shape
    nv = state['qvel'].shape[-1]
    sizes = {'actuator_moment': (*shape, nv), 'qvel': (nenv, nv), 'inductance': (*shape, width),
             'timestep': (nenv,)}
    values = dict(current_limit=np.inf, enabled=True) | state
    data = SimpleNamespace(nenv=nenv, **{
        name: np.broadcast_to(np.asarray(values[name], bool if name == 'enabled' else np.float32),
                              sizes.get(name, shape)) for name in drive.BINDING.reads})
    with _testing.simulator_only() if level == 'nki' else nullcontext():
        kernel = drive.build(groups=groups, width=width, nv=nv)
        assert kernel.writes == numpy_ref.WindingResult._fields
        batches = []
        for index, args in enumerate(kernel.batches(data)):
            if level == 'nki':
                results = kernel.simulate_batch(*args)
            else:
                compiler = compiled.namespace()
                artifacts = folder / str(index)
                artifacts.mkdir(parents=True)
                neff, results = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(artifacts),
                                                         simulate_compiled=True)
                counts = Counter()
                for line in (artifacts / 'sg00/instruction_stats.txt').read_text().splitlines():
                    cells = line.split('│')
                    if len(cells) >= 3 and cells[2].strip().isdigit():
                        counts[cells[1].strip()] += int(cells[2])
                assert counts and neff and Path(neff).stat().st_size > 0
            assert results[-1].dtype == np.int32
            assert all(tile.dtype == np.float32 for tile in results[:-1])
            batches.append(results)
    shapes = [shape] * 6 + [(nenv, nv), (nenv,)]
    return numpy_ref.WindingResult(*(np.concatenate(parts)[:nenv].reshape(target)
                                     for parts, target in zip(zip(*batches, strict=True), shapes, strict=True)))


def _kernel_check(actual, expected, state):
    np.testing.assert_array_equal(actual.bad_env, expected.bad_env)
    active = np.broadcast_to(state.get('enabled', True), state['current'].shape) & ~expected.bad_env[:, None, None]
    moment = np.where(active[..., None], state['actuator_moment'], 0.).astype(float)
    scales = {'actuator_velocity': abs(moment * state['qvel'][:, None, None, :]).sum(axis=-1),
              'qfrc_actuator': abs(moment * expected.actuator_force[..., None]).sum(axis=(1, 2))}
    for name in expected._fields[:-1]:
        got, target = getattr(actual, name), getattr(expected, name).astype(float)
        inactive = expected.bad_env if name == 'qfrc_actuator' else ~active
        np.testing.assert_array_equal(got[inactive], 0)
        error = abs(got - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scales.get(name, abs(target))))
        assert ratio.max() <= 1, (name, ratio.max())


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
@pytest.mark.parametrize('mutual', [-1, 0, 1])
def test_kernel_pair(level, tmp_path, mutual):
    state = _pair(np.float32, mutual)
    actual = _launch(level, state, tmp_path)
    _kernel_check(actual, numpy_ref.run(**state), state)
    assert np.sign(actual.current[0, 0, 1]) == -mutual


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_missing_coupling(level, tmp_path, monkeypatch):
    from neuron_sim.actuation.drives.drive_mutual_inductance import kernel as drive

    state = _pair(np.float32)
    validate = drive._validate

    def drop_mutual(cx, good, block):
        validate(cx, good, block)
        for row, col in ((0, 1), (1, 0)):
            entry = block.rows(row, 1).cols(col)
            cx.issue('fill', entry, entry, 0.)

    monkeypatch.setattr(drive, '_validate', drop_mutual)
    actual = _launch(level, state, tmp_path)
    with pytest.raises(AssertionError, match='raw_current'):
        _kernel_check(actual, numpy_ref.run(**state), state)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_reconnect(level, tmp_path):
    state = _pair(np.float32)
    state.update(enabled=[True, False], current_limit=[0.25, 0.125], qvel=np.array([[1, -1]], np.float32))
    state['current'][0, 0] = [0.75, 9]
    reference = state['current']
    for step in range(3):
        actual = _launch(level, state, tmp_path / str(step))
        expected = numpy_ref.run(**(state | {'current': reference}))
        _kernel_check(actual, expected, state)
        if step == 0:
            np.testing.assert_array_equal(actual.current[0, 0], [0.25, 0])
        reference = expected.current
        state.update(current=actual.current, enabled=True, voltage=0, current_limit=np.inf)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_kernel_zero_step(level, tmp_path):
    state = _batch(np.float32, 7)
    state.update(timestep=0, current_limit=np.inf)
    actual = _launch(level, state, tmp_path)
    expected = numpy_ref.run(**state)
    _kernel_check(actual, expected, state)
    np.testing.assert_array_equal(actual.current, expected.current)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_mixed(level, tmp_path):
    state = _batch(np.float32, 129)
    blocks = state['inductance']
    blocks[0, 0, 0, 1] += 1
    blocks[1, 1] = np.eye(4)
    blocks[1, 1, :2, :2] = 2
    blocks[2, 0, 1, 1] = -1
    state['enabled'][2, 0] = False
    blocks[3, 1, 3, 3] = np.inf
    blocks[4, 0, 1, 2] = np.nan
    state['voltage'][5, 0, 0] = np.nan
    state['enabled'][5, 0, 0] = True
    blocks[128, 1] = np.eye(4)
    blocks[128, 1, 0, 1] = blocks[128, 1, 1, 0] = 1.125
    state['resistance'][128, 1] = 4
    state['enabled'][128] = True
    actual = _launch(level, state, tmp_path)
    _kernel_check(actual, numpy_ref.run(**state), state)
    np.testing.assert_array_equal(np.flatnonzero(actual.bad_env), [0, 1, 2, 3, 4, 5, 128])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['nki', 'compiled'])
def test_kernel_dense_steps(level, tmp_path):
    state = _batch(np.float32, 7)
    reference = state['current']
    for step in range(4):
        actual = _launch(level, state, tmp_path / str(step))
        expected = numpy_ref.run(**(state | {'current': reference}))
        _kernel_check(actual, expected, state)
        reference = expected.current
        state['current'] = actual.current
        state['voltage'] *= -1
        state['enabled'][:, :, step] = True
