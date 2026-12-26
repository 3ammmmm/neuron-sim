"""Scalar observation timelines and independent end-velocity/force systems.

Independent multiframe rollouts on the NKI simulator and scheduled trn2 BIR.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.pd.pd_observation_gap import reference as pd_observation_gap
from neuron_sim.runtime import launcher
from neuron_sim.actuation.pd.pd_observation_gap import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def _reference_check(actual, expected, dtype):
    expected = np.asarray(expected, np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    ratio = abs(actual - expected) / (16 * np.finfo(dtype).eps * (abs(expected) + 1))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


def _single(dtype, **changes):
    inputs = dict(inertia=np.array([[[2]]], dtype), qpos=1, qvel=2, target_qpos=0, target_qvel=0,
                  kp=4, kd=1, timestep=0.25, valid=True, max_age=2, recovery_frames=2)
    return pd_observation_gap.step(**(inputs | changes))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_first_missing_and_first_sample(dtype):
    state = None
    for _ in range(3):
        result = _single(dtype, state=state, valid=False, qpos=99, qvel=-88, force_min=3, qfrc_applied=5)
        state = result.state
        np.testing.assert_array_equal(state.age, -1)
        for field in (*state[:2], *state[3:], *result[1:-1]):
            np.testing.assert_array_equal(field, 0)
        _reference_check(result.qacc, [[2.5]], dtype)
    result = _single(dtype, state=state, force_min=-1)
    np.testing.assert_array_equal(result.state.qpos, 1)
    np.testing.assert_array_equal(result.state.qvel, 2)
    _reference_check(result.unlimited_force, [[-6.4]], dtype)
    np.testing.assert_array_equal(result.actuator_force, -1)
    _reference_check(result.qacc, [[-0.5]], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('horizon', [0, 1, 2])
def test_prediction_deadline(dtype, horizon):
    state = _single(dtype).state
    for age, timestep in enumerate([0.25, 0.5, 0.125], 1):
        result = _single(dtype, state=state, valid=False, qpos=-100, qvel=99, timestep=timestep, max_age=horizon)
        state = result.state
        np.testing.assert_array_equal(state.age, age)
        np.testing.assert_array_equal(state.qpos, [1, 1.5, 2.5][min(age, horizon)])
        np.testing.assert_array_equal(state.last_qpos, 1)
        np.testing.assert_array_equal(result.predicted, age <= horizon)
        if age > horizon:
            np.testing.assert_array_equal(result.actuator_force, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('frames,positions', [(0, [9, 9, 9]), (1, [9, 9, 9]), (3, [4, 6.5, 9])])
def test_recovery(dtype, frames, positions):
    state = _single(dtype).state
    state = _single(dtype, valid=False, state=state).state
    for position in positions:
        state = _single(dtype, qpos=9, qvel=-1, recovery_frames=frames, state=state).state
        _reference_check(state.qpos, [[position]], dtype)
        np.testing.assert_array_equal(state.last_qpos, 9)
    np.testing.assert_array_equal(state.qvel, -1)
    np.testing.assert_array_equal(state.remaining, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_interrupted_recovery(dtype):
    state = _single(dtype).state
    state = _single(dtype, valid=False, max_age=0, state=state).state
    state = _single(dtype, state=state, qpos=5, qvel=-2).state
    np.testing.assert_array_equal(state.qpos, 3)
    np.testing.assert_array_equal(state.qvel, 0)
    result = _single(dtype, valid=False, state=state)
    np.testing.assert_array_equal(result.state.qpos, 4.5)
    np.testing.assert_array_equal(result.state.qvel, -2)
    np.testing.assert_array_equal(result.state.remaining, 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('bad_pos,bad_vel,bit', [(999, -999, False), (np.nan, 3, True), (2, np.inf, True)])
def test_invalid_observation_isolation(dtype, bad_pos, bad_vel, bit):
    with np.errstate(all='raise'):
        result = _single(dtype, inertia=np.array([[[2, 1], [1, 2]]], dtype), qpos=[bad_pos, 1],
                         qvel=[bad_vel, 0], valid=[bit, True], force_min=[1, -2], qfrc_applied=[3, 0])
    np.testing.assert_array_equal(result.enabled, [[False, True]])
    np.testing.assert_array_equal(result.state.last_qpos, [[0, 1]])
    np.testing.assert_array_equal(result.state.last_qvel, [[0, 0]])
    _reference_check(result.unlimited_force, [[0, -21 / 8]], dtype)
    np.testing.assert_array_equal(result.actuator_force, [[0, -2]])
    _reference_check(result.qacc, [[8 / 3, -7 / 3]], dtype)


def _timeline(samples, bits, times, horizon, recovery):
    last_frame = None
    finish = 0
    raw = estimate = np.zeros(2)
    for frame, (sample, bit) in enumerate(zip(samples, bits, strict=True)):
        valid = bool(bit and np.isfinite(sample).all())
        predicted = False
        if valid:
            if last_frame is not None and last_frame < frame - 1:
                finish = frame + recovery - 1
            last_frame = frame
            raw = sample.astype(float)
            if frame < finish:
                estimate = estimate + (raw - estimate) / (finish - frame + 1)
            else:
                estimate = raw
        else:
            finish = frame
            if last_frame is not None and frame - last_frame <= horizon:
                predicted = True
                estimate = raw.copy()
                estimate[0] += raw[1] * (times[frame] - times[last_frame])
        age = -1 if last_frame is None else frame - last_frame
        elapsed = 0 if last_frame is None else times[frame] - times[last_frame]
        yield (*raw, age, elapsed, *estimate, max(0, finish - frame), valid, predicted, valid or predicted)


def _mechanics(mass, position, velocity, enabled, dt, applied):
    identity = np.eye(len(position))
    stiffness = np.diag([3., 4., 2.]) * enabled
    damping = np.diag([1., 0.5, 2.]) * enabled
    system = np.block([[mass, -dt * identity], [dt * stiffness + damping, identity]])
    demand = stiffness @ (0.25 - position) + damping @ np.full(3, -0.5)
    rhs = np.concatenate((mass @ velocity + dt * applied, demand))
    raw = np.linalg.solve(system, rhs)[3:]
    force = np.where(enabled, np.clip(raw, -1.5, 2), 0)
    return raw, force, np.linalg.solve(mass, applied + force)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_asynchronous_history_and_feedback(dtype, nenv):
    rng = np.random.default_rng(340)
    shape = (12, nenv, 3)
    samples = rng.uniform(-1, 1, (*shape, 2)).astype(dtype)
    bits = rng.random(shape) < 0.55
    bits[:, 0] = [[1, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 1]] * 2
    samples[~bits] = [np.nan, -np.inf]
    dt = rng.integers(1, 6, shape[:2]).astype(dtype) / 64
    times = dt.cumsum(axis=0, dtype=float)
    applied = rng.uniform(-1, 1, shape).astype(dtype)
    mass = np.tile(np.array([[2, 0.5, -0.25], [0.5, 3, 1], [-0.25, 1, 2]], dtype), (nenv, 1, 1))
    mass[:, 0, 0] += rng.random(nenv).astype(dtype)
    horizon, recovery = [0, 1, 2], [2, 0, 3]
    reference = np.empty((*shape, 10))
    for env, axis in np.ndindex(nenv, 3):
        reference[:, env, axis] = list(_timeline(samples[:, env, axis], bits[:, env, axis], times[:, env],
                                                 horizon[axis], recovery[axis]))
    state = None
    peak = 0
    for frame, expected in enumerate(reference):
        if state is not None:
            for field in state:
                field.flags.writeable = False
        with np.errstate(all='raise'):
            result = pd_observation_gap.step(
                mass, samples[frame, ..., 0], samples[frame, ..., 1], 0.25, -0.5, [3, 4, 2], [1, 0.5, 2],
                dt[frame], valid=bits[frame], max_age=horizon, recovery_frames=recovery, state=state,
                qfrc_applied=applied[frame], force_min=-1.5, force_max=2)
        state = result.state
        for index, field in enumerate((*state, *result[1:4])):
            if index in (4, 5):
                peak = max(peak, _reference_check(field, expected[..., index], dtype))
            else:
                assert field.dtype == (bool if index >= 7 else np.int64 if index in (2, 6) else dtype)
                np.testing.assert_array_equal(field, expected[..., index])
        solutions = [_mechanics(mass[env].astype(float), row[:, 4], row[:, 5], row[:, 9].astype(bool),
                                float(dt[frame, env]), applied[frame, env].astype(float))
                     for env, row in enumerate(expected)]
        for field, wanted in zip(result[-3:], np.array(solutions).transpose(1, 0, 2), strict=True):
            peak = max(peak, _reference_check(field, wanted, dtype))
        np.testing.assert_array_equal(result.actuator_force[~result.enabled], 0)


def _compile(program, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.pd.pd_observation_gap import kernel

    compile_trn2 = compiled.namespace()['compile_trn2']
    initial = next(program.batches(data))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == len(program.reads) + len(program.writes)
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in paths)

    for output, target in zip(replay(initial), first, strict=True):
        assert_array_equal(output, target, strict=True)

    def run(bound):
        batches = [replay(batch) for batch in program.batches(bound)]
        assert len(batches) == (bound.nenv + 127) // 128
        changes = {}
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            host = getattr(bound, name)
            for part in parts:
                assert part.shape == (128, 1, host.shape[1] if host.ndim == 2 else 1, 1)
                assert part.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
                if host.dtype == bool:
                    assert np.isin(part, [0, 1]).all()
            changes[name] = np.concatenate(parts)[:bound.nenv].reshape(host.shape).astype(host.dtype)
        return kernel.unpack(bound.replace(**changes))

    return run


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.pd.pd_observation_gap import kernel

    cache = {}

    def cached(key, factory):
        if key not in cache:
            cache[key] = factory()
        return cache[key]

    def run(data):
        size = data.inertia.shape[1]
        model = SimpleNamespace(nv=size, cache=lambda key, factory: cached((size, key), factory))
        program = kernel.build(model)
        if request.param == 'trn2':
            replay = cached(('replay', size), lambda: _compile(program, data, tmp_path_factory.mktemp('gap')))
            return replay(data)
        with _testing.simulator_only(), patch.object(program, 'simulate_batch', wraps=program.simulate_batch) as launch:
            result = launcher.run_segment(model, data, kernel.BINDING.segment, device='sim')
        info = launcher.last_run()
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('pd_observation_gap', 'kernel')
        assert launch.call_count == (data.nenv + 127) // 128
        assert info['instructions']['DMA'] == launch.call_count * program.instructions['DMA']
        return kernel.unpack(result)

    return run


def _check(actual, expected, inputs):
    peak = ratio = 0.
    for group, reference in ((actual.state, expected.state), (actual, expected)):
        for name in reference._fields:
            if name == 'state':
                continue
            value, target = getattr(group, name), getattr(reference, name)
            assert value.dtype == target.dtype and value.shape == target.shape
            if target.dtype != np.float32 or name.startswith('last_'):
                assert_array_equal(value, target, strict=True, err_msg=name)
                continue
            error = abs(value.astype(float) - target)
            bound = 16 * np.finfo(np.float32).eps * (abs(target.astype(float)) + 1)
            assert (error <= bound).all(), (name, np.max(error / bound))
            peak = max(peak, error.max())
            ratio = max(ratio, (error / bound).max())
    for name in ('unlimited_force', 'actuator_force'):
        assert_array_equal(getattr(actual, name)[~expected.enabled], 0)
    for name in ('qpos', 'qvel'):
        direct = expected.valid & (expected.state.remaining == 0)
        assert_array_equal(getattr(actual.state, name)[direct], getattr(expected.state, name)[direct])
    limited = (expected.unlimited_force < inputs['force_min']) | (expected.unlimited_force > inputs['force_max'])
    assert_array_equal(actual.actuator_force[limited], expected.actuator_force[limited])
    return peak, ratio


def _frame(nenv, frame):
    row = np.arange(nenv)[:, None]
    axis = np.arange(3)
    inertia = np.broadcast_to(np.array([[3, .5, -.25], [.5, 2, .125], [-.25, .125, 4]], np.float32),
                              (nenv, 3, 3)).copy()
    inertia[:, 0, 0] += row[:, 0] / 128
    return dict(inertia=inertia, qpos=(row / 64 + axis + frame * .375).astype(np.float32),
                qvel=(row / 128 - axis * .75 + frame / 8).astype(np.float32),
                target_qpos=[1.25, -1., 3.5], target_qvel=[-.5, .125, 1.], kp=[4., 2., 3.], kd=[1., 2., .25],
                timestep=.025 + frame * .015 + row[:, 0] / 4096, valid=np.ones((nenv, 3), bool),
                max_age=[2, 0, 1], recovery_frames=[3, 1, 0], qfrc_applied=[.5, 1., -2.],
                force_min=[.25, -1.5, -np.inf], force_max=[2., .5, np.inf])


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,sequence', [
    ('unseen', 1, '001'), ('expiry', 7, '10000'), ('blend', 1, '1000111'), ('interrupted', 7, '1010111'),
    ('partial', 129, '11111'), ('nonfinite', 7, '1111'), ('disabled_targets', 1, '10'),
    ('selection', 129, '1011'), ('horizon', 7, '10001'), ('wide_counts', 1, '011'),
])
def test_rollout(execute, case, nenv, sequence):
    from neuron_sim.actuation.pd.pd_observation_gap import kernel

    actual_state = reference_state = None
    errors = []
    if case == 'wide_counts':
        zero = np.zeros((1, 3), np.float32)
        age = np.array([[2**24, 2**24 + 1, 0]], np.int64)
        reference_state = numpy_ref.ObservationState(zero, zero, age, zero, zero, zero, np.zeros_like(age))
        actual_state = kernel.ObservationState(*(field.copy() for field in reference_state))
    for frame, bit in enumerate(sequence):
        inputs = _frame(nenv, frame)
        inputs['valid'][:] = bit == '1'
        selected = np.ones(nenv, bool)
        if case == 'partial':
            inputs['valid'][:] = (np.arange(nenv)[:, None] + np.arange(3) + frame) % 4 < 2
            inputs['qpos'][-1, 1] = np.nan
            inputs['qvel'][0, 2] = -np.inf
        elif case == 'nonfinite':
            inputs['qpos'][frame, 0] = np.nan
            inputs['qvel'][-1, 1] = np.inf if frame % 2 else -np.inf
            inputs['valid'][2, 2] = False
            inputs['qpos'][2, 2] = 999
        elif case == 'disabled_targets' and frame:
            inputs.update(target_qpos=[1., np.nan, 0.], target_qvel=[0., -np.inf, 1.])
        elif case == 'selection' and frame:
            selected[:] = False
            selected[-1 if frame != 3 else 0] = True
            inputs['qpos'][~selected] = np.inf
        elif case == 'horizon':
            inputs.update(max_age=[frame, frame // 2, 3 - frame % 4], recovery_frames=frame + 1)
        elif case == 'wide_counts':
            inputs.update(max_age=2**24 + 1, recovery_frames=2**24 + 2)
        before = [field.copy() for field in actual_state] if actual_state else []
        actual = execute(kernel.bind(**inputs, state=actual_state, selected=selected))
        expected = numpy_ref.step(**inputs, state=reference_state)
        if actual_state is not None:
            for old, snapshot, new, ref, prior in zip(actual_state, before, actual.state, expected.state,
                                                       reference_state, strict=True):
                assert_array_equal(old, snapshot, strict=True)
                assert_array_equal(new[~selected], old[~selected], strict=True)
                ref[~selected] = prior[~selected]
            for field in expected[1:]:
                field[~selected] = 0
        errors.append(_check(actual, expected, inputs))
        actual_state, reference_state = actual.state, expected.state


@pytest.mark.simulator
def test_scalar_balance(execute):
    from neuron_sim.actuation.pd.pd_observation_gap import kernel

    inputs = dict(inertia=np.ones((1, 1, 1), np.float32), qpos=0, qvel=1, target_qpos=5, target_qvel=0,
                  kp=2, kd=1, timestep=1, qfrc_applied=1, valid=True, max_age=0, recovery_frames=1,
                  force_min=-1., force_max=.5)
    result = execute(kernel.bind(**inputs))
    _check(result, numpy_ref.step(**inputs), inputs)
    assert_array_equal(result.unlimited_force, 1.)
    assert_array_equal(result.actuator_force, .5)
    assert_array_equal(result.qacc, 1.5)


@pytest.mark.simulator
def test_tail_history_isolation(execute):
    from neuron_sim.actuation.pd.pd_observation_gap import kernel

    first = _frame(129, 0)
    baseline = execute(kernel.bind(**first))
    reference = numpy_ref.step(**first)
    errors = [_check(baseline, reference, first)]
    inputs = _frame(129, 1)
    inputs['valid'][:, 2] = False
    results = []
    for delta in (0., 4.):
        state = kernel.ObservationState(*(field.copy() for field in baseline.state))
        prior = numpy_ref.ObservationState(*(field.copy() for field in reference.state))
        state.last_qpos[-1, 2] += delta
        prior.last_qpos[-1, 2] += delta
        result = execute(kernel.bind(**inputs, state=state))
        errors.append(_check(result, numpy_ref.step(**inputs, state=prior), inputs))
        results.append(result)
    original, changed = results
    assert changed.state.qpos[-1, 2] != original.state.qpos[-1, 2]
    assert changed.qacc[-1, 2] != original.qacc[-1, 2]
    for left, right in zip((*original.state, *original[1:]), (*changed.state, *changed[1:]), strict=True):
        assert left[:-1].tobytes() == right[:-1].tobytes()
