"""Event replay and independent momentum/feedback equations.

Rebind clocks, records and state on one program at each validation level.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.pd.implicit_pd_sample_hold import reference as sampled
from neuron_sim.actuation.pd.implicit_pd_sample_hold import reference as numpy_ref
from neuron_sim.actuation.pd.transmission_pd import reference as transmission_pd
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, nenv=1):
    def batch(values):
        return np.tile(np.array(values, dtype), (nenv,) + (1,) * np.ndim(values))

    def records(times, offset):
        stamps = np.tile(times, (nenv, 1))
        angle = stamps[..., None] * np.array([0.21, -0.17]) + np.arange(nenv)[:, None, None] / 13 + offset
        return sampled.Samples(stamps, (0.5 * np.sin(angle)).astype(dtype), (0.3 * np.cos(angle)).astype(dtype))

    return dict(inertia=batch([[2, 0.25], [0.25, 1.5]]), actuator_moment=batch([[1, 0.5], [-1, 0.25]]),
                qvel=batch([0.25, -0.125]), targets=records([0, 2, 5, 8, 12, 17, 22, 28, 40], 1),
                history=records(np.arange(45), 0), kp=batch([3, 2]), kd=batch([0.75, 0.5]),
                period=np.tile([3, 5], (nenv, 1)), phase=np.tile([0, 1], (nenv, 1)),
                delay=np.tile([1, 3], (nenv, 1)), substep_ticks=np.full(nenv, 2), tick_seconds=dtype(1 / 128),
                force_min=batch([-4, -4]), force_max=batch([4, 4]), enabled=np.ones((nenv, 2), bool),
                qfrc_applied=batch([0.125, -0.25]))


def _reference(inputs, prior):
    shape = inputs['period'].shape

    def empty():
        return sampled.Samples(np.full(shape, -1), np.zeros(shape), np.zeros(shape))

    if prior is None:
        state = sampled.State(np.zeros(shape[0], int), inputs['phase'].copy(), empty(), empty())
    else:
        state = prior
    for row in inputs.get('reset_ids', ()):
        state.time[row] = 0
        state.next_sample[row] = inputs['phase'][row]
        for cache in (state.target, state.feedback):
            cache.time[row], cache.length[row], cache.velocity[row] = -1, 0, 0
    counts = np.zeros(shape, int)
    for row, drive in np.ndindex(shape):
        slot = row, drive
        while state.next_sample[slot] <= state.time[row]:
            event = state.next_sample[slot]
            for stream, cache, lag in ((inputs['targets'], state.target, 0),
                                       (inputs['history'], state.feedback, inputs['delay'][slot])):
                for index, stamp in enumerate(stream.time[row]):
                    if stamp + lag <= event and stamp > cache.time[slot]:
                        cache.time[slot] = stamp
                        cache.length[slot] = stream.length[row, index, drive]
                        cache.velocity[slot] = stream.velocity[row, index, drive]
            counts[slot] += 1
            state.next_sample[slot] += inputs['period'][slot]
    state.time[:] += inputs['substep_ticks']
    outputs = []
    for row in range(shape[0]):
        mass, moment, vel, load, kp, kd = (inputs[key][row].astype(np.float64) for key in
                                          ('inertia', 'actuator_moment', 'qvel', 'qfrc_applied', 'kp', 'kd'))
        duration = float(inputs['tick_seconds']) * inputs['substep_ticks'][row]
        active = inputs['enabled'][row] & (state.target.time[row] >= 0) & (state.feedback.time[row] >= 0)
        kp *= active
        kd *= active
        identity = np.eye(len(kp))
        zero = np.zeros_like(identity)
        cross = np.zeros_like(moment)
        system = np.block([[mass, cross.T, cross.T, -duration * moment.T],
                           [-moment, identity, zero, zero],
                           [cross, -duration * identity, identity, zero],
                           [cross, np.diag(kd), np.diag(kp), identity]])
        rhs = np.concatenate([duration * load, state.feedback.velocity[row], state.feedback.length[row],
                              kp * state.target.length[row] + kd * state.target.velocity[row]])
        raw = np.linalg.solve(system, rhs)[-len(kp):]
        force = np.where(active, np.clip(raw, inputs['force_min'][row], inputs['force_max'][row]), 0)
        generalized = moment.T @ force
        updated = vel + np.linalg.solve(mass, duration * (generalized + load))
        outputs.append((raw, force, generalized, updated))
    return sampled.Result(state, counts, *(np.stack(field) for field in zip(*outputs, strict=True)))


def _run(inputs, steps, change=None):
    dtype = inputs['inertia'].dtype
    reference = None
    peak = 0
    for index in range(steps):
        if change:
            change(index, inputs)
        expected = _reference(inputs, reference)
        result = sampled.step(**inputs)
        reference = expected.state
        for actual, wanted in zip((result.state.time, result.state.next_sample, result.sample_count,
                                   *result.state.target, *result.state.feedback),
                                  (reference.time, reference.next_sample, expected.sample_count,
                                   *reference.target, *reference.feedback), strict=True):
            np.testing.assert_array_equal(actual, wanted)
        for cache in (result.state.target, result.state.feedback):
            assert cache.length.dtype == cache.velocity.dtype == dtype
        for actual, wanted in zip(result[2:], expected[2:], strict=True):
            assert actual.dtype == dtype and actual.shape == wanted.shape
            ratio = np.abs(actual - wanted) / (16 * np.finfo(dtype).eps * (1 + np.abs(wanted)))
            assert ratio.max() <= 1, (index, ratio.max())
            peak = max(peak, ratio.max())
        fixed = (expected.actuator_force != expected.unlimited_force) | (expected.actuator_force == 0)
        np.testing.assert_array_equal(result.actuator_force[fixed], expected.actuator_force[fixed])
        inputs.update(state=result.state, qvel=result.qvel)
    return result


def test_same_rate_live_feedback(dtype):
    inputs = _case(dtype)
    inputs['period'][:] = 2
    inputs['phase'][:] = inputs['delay'][:] = 0
    for index in range(4):
        length = inputs['history'].length[:, 2 * index]
        velocity = (inputs['actuator_moment'] @ inputs['qvel'][..., None])[..., 0]
        inputs['history'].velocity[:, 2 * index] = velocity
        target = [0, 1, 1, 2][index]
        raw, force, generalized, delta = transmission_pd.step(
            inputs['inertia'], inputs['actuator_moment'], length, velocity, inputs['targets'].length[:, target],
            inputs['targets'].velocity[:, target], inputs['kp'], inputs['kd'], dtype(2 / 128),
            qfrc_applied=inputs['qfrc_applied'])
        result = sampled.step(**inputs)
        for actual, wanted in zip(result[2:], (raw, force, generalized, inputs['qvel'] + delta), strict=True):
            np.testing.assert_array_equal(actual, wanted)
        inputs.update(state=result.state, qvel=result.qvel)


def test_same_rate_replay(dtype):
    inputs = _case(dtype)
    inputs['period'][:] = 2
    inputs['phase'][:] = inputs['delay'][:] = 0
    _run(inputs, 12)


def test_staggered_delay(dtype):
    _run(_case(dtype), 16)


def test_reference_multiple_events(dtype):
    inputs = _case(dtype)
    inputs['substep_ticks'][:] = 11
    result = _run(inputs, 4)
    np.testing.assert_array_equal(result.sample_count, [[4, 2]])
    np.testing.assert_array_equal(result.state.feedback.time, [[32, 28]])


def test_one_tick_boundary(dtype):
    inputs = _case(dtype)
    inputs['period'][:] = 1
    inputs['phase'][:] = 0
    inputs['delay'][:] = [1, 2]
    inputs['substep_ticks'][:] = 1
    result = _run(inputs, 3)
    np.testing.assert_array_equal(result.state.feedback.time, [[1, 0]])
    np.testing.assert_array_equal(result.state.target.time, [[2, 2]])


def test_no_target_until_next_sample(dtype):
    inputs = _case(dtype)
    inputs['targets'] = sampled.Samples(*(field[:, 1:] for field in inputs['targets']))
    inputs['delay'][:] = 0
    inputs['force_min'][:] = 0.5
    result = _run(inputs, 2)
    np.testing.assert_array_equal(result.state.feedback.time, [[0, 1]])
    np.testing.assert_array_equal(result.state.target.time, -1)
    np.testing.assert_array_equal(result.actuator_force, 0)


def test_future_measurements_do_not_change_response(dtype):
    inputs = _case(dtype)
    inputs['delay'][:] = [1, 2]
    inputs['substep_ticks'][:] = 7
    inputs['state'] = sampled.step(**inputs).state
    baseline = sampled.step(**inputs)
    np.testing.assert_array_equal(baseline.state.feedback.time, [[5, 4]])
    for drive, first_future in enumerate((6, 5)):
        inputs['history'].length[:, first_future:, drive] = 100
        inputs['history'].velocity[:, first_future:, drive] = -100
    changed = sampled.step(**inputs)
    for actual, wanted in zip(changed[1:], baseline[1:], strict=True):
        np.testing.assert_array_equal(actual, wanted)


def test_long_hold(dtype):
    inputs = _case(dtype)
    inputs['period'][:] = 100
    inputs['delay'][:] = inputs['phase'][:] = 0
    result = _run(inputs, 24)
    np.testing.assert_array_equal(result.state.target.time, 0)
    np.testing.assert_array_equal(result.state.feedback.time, 0)


def test_empty_windows(dtype):
    inputs = _case(dtype)
    inputs['delay'][:] = inputs['phase'][:] = 0

    def empty_after_first(index, data):
        if index == 1:
            for name in ('history', 'targets'):
                data[name] = sampled.Samples(*(field[:, :0] for field in data[name]))

    result = _run(inputs, 8, empty_after_first)
    np.testing.assert_array_equal(result.state.feedback.time, 0)


def test_opposed_limits(dtype):
    inputs = _case(dtype)
    inputs['delay'][:] = inputs['phase'][:] = 0
    inputs['actuator_moment'] = np.array([[[1], [-1]]], dtype)
    inputs['inertia'] = np.array([[[1.5]]], dtype)
    inputs['qvel'] = inputs['qfrc_applied'] = np.zeros((1, 1), dtype)
    inputs['targets'].length[:] = [2, -1]
    inputs['force_max'][0, 0] = 0.25
    inputs['force_min'][0, 1] = -0.5
    result = _run(inputs, 4)
    np.testing.assert_array_equal(result.actuator_force, [[0.25, -0.5]])


def test_mixed_reset(dtype):
    inputs = _case(dtype, 129)
    rows = np.arange(129)
    inputs['substep_ticks'][:] = 1 + rows % 6
    inputs['period'][:, 0] = 1 + rows % 7
    inputs['phase'][:, 1] = rows % 5
    inputs['delay'][:, 1] = rows % 4
    inputs['enabled'][:, 0] = rows % 4 != 0
    inputs['force_min'][:] = [-0.25, -0.75]
    inputs['force_max'][:] = [0.5, 0.25]

    def reset(index, data):
        data['reset_ids'] = [0, 17, 128] if index == 5 else []

    _run(inputs, 11, reset)


@pytest.mark.parametrize(('name', 'value'), [('period', 0), ('phase', 3), ('delay', -1), ('substep_ticks', 0)])
def test_bad_clock(dtype, name, value):
    inputs = _case(dtype)
    inputs[name] = value
    with pytest.raises(ValueError):
        sampled.step(**inputs)


NT, NH = 9, 45


def _compiled(kernel, folder):
    from nki import _config

    from neuron_sim.actuation.pd.implicit_pd_sample_hold import kernel as device
    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    data = device.bind(**_case(np.float32, 7))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def execute(data):
        chunks = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            for name, value in zip(kernel.reads, args, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in outputs:
                path.unlink()
            subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                           cwd=work, check=True, capture_output=True)
            for name, path, spec in zip(kernel.writes, outputs, first, strict=True):
                tile = np.load(path)
                assert tile.shape == spec.shape and tile.dtype == spec.dtype
                host = getattr(data, name)
                chunks[name].append(tile.reshape(128, *host.shape[1:]).astype(host.dtype))
        return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})

    return execute


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.actuation.pd.implicit_pd_sample_hold import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    kernel = device.build(nv=2, nu=2, nt=NT, nh=NH)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if request.param == 'trn2':
        execute = _compiled(kernel, tmp_path_factory.mktemp('sample_hold'))
    else:
        def execute(data):
            with _testing.simulator_only():
                return kernel.simulate(data)

    def advance(inputs, previous=None):
        actual, expected = dict(inputs), dict(inputs)
        if previous is not None:
            for frame, prior in zip((actual, expected), previous, strict=True):
                frame.update(state=prior.state, qvel=prior.qvel)
        reference = numpy_ref.step(**expected)
        observed = device.result(execute(device.bind(**actual, nt=NT, nh=NH)))
        _check(observed, reference, inputs)
        return observed, reference

    return advance


def _exact(actual, expected, rows=slice(None)):
    if isinstance(expected, tuple):
        for value, want in zip(actual, expected, strict=True):
            _exact(value, want, rows)
    else:
        np.testing.assert_array_equal(actual[rows], expected[rows], strict=True)


def _check(actual, expected, inputs):
    _exact(actual.state, expected.state)
    _exact(actual.sample_count, expected.sample_count)
    ratios, errors = [], []
    for value, want in zip(actual[2:], expected[2:], strict=True):
        assert value.dtype == want.dtype == np.float32 and value.shape == want.shape
        bound = 16 * np.finfo(np.float32).eps * (np.abs(want.astype(np.float64)) + 1)
        error = np.abs(value.astype(np.float64) - want)
        errors.append(float(error.max()))
        ratio = np.max(error / bound)
        assert ratio <= 1, (ratio, value, want)
        ratios.append(float(ratio))
    fixed = ((expected.actuator_force == inputs['force_min']) | (expected.actuator_force == inputs['force_max'])
             | (expected.actuator_force == 0))
    _exact(actual.actuator_force.view(np.uint32), expected.actuator_force.view(np.uint32), fixed)
    _exact(actual.unlimited_force, expected.unlimited_force, expected.unlimited_force == 0)


@pytest.mark.parametrize('nenv', [1, 7])
def test_multiple_events(run, nenv):
    inputs = _case(np.float32, nenv)
    inputs['substep_ticks'][:] = 11
    previous = None
    for _ in range(4):
        previous = run(inputs, previous)
    actual, _ = previous
    np.testing.assert_array_equal(actual.sample_count[-1], [4, 2])
    np.testing.assert_array_equal(actual.state.feedback.time[-1], [32, 28])


def test_future_feedback(run):
    inputs = _case(np.float32)
    inputs.update(delay=[1, 2], substep_ticks=7)
    prior = run(inputs)
    baseline, _ = run(inputs, prior)
    np.testing.assert_array_equal(baseline.state.feedback.time, [[5, 4]])
    for drive, start in enumerate((6, 5)):
        inputs['history'].length[:, start:, drive] = 100
        inputs['history'].velocity[:, start:, drive] = -100
    changed, _ = run(inputs, prior)
    _exact(changed, baseline)
    inputs['history'].length[:, 5, 0] += 1
    eligible, _ = run(inputs, prior)
    assert np.all(eligible.unlimited_force != baseline.unlimited_force)


def test_reset_and_rebind(run):
    inputs = _case(np.float32, 129)
    rows = np.arange(129)
    inputs['substep_ticks'][:] = 1 + rows % 6
    inputs['period'][:, 0] = 1 + rows % 7
    inputs['phase'][:, 1] = rows % 5
    inputs['delay'][:, 1] = rows % 4
    inputs['enabled'][::4, 0] = False
    inputs['force_min'][:] = [-0.25, -0.75]
    inputs['force_max'][:] = [0.5, 0.25]
    prior = None
    for _ in range(5):
        prior = run(inputs, prior)
    baseline, _ = run(inputs, prior)
    ids = [0, 17, 128]
    inputs.update(reset_ids=ids)
    inputs['phase'][ids, 1] = [1, 0, 4]
    inputs['delay'][ids] = [[0, 1], [2, 0], [0, 0]]
    current = run(inputs, prior)
    _exact(current[0], baseline, ~np.isin(rows, ids))
    np.testing.assert_array_equal(current[0].state.time[ids], inputs['substep_ticks'][ids])
    inputs.update(reset_ids=())
    for _ in range(4):
        current = run(inputs, current)


def test_empty_windows_and_disabled(run):
    inputs = _case(np.float32, 7)
    inputs.update(delay=0, phase=0, period=5)
    inputs['enabled'][::2] = False
    inputs['force_min'][:] = 0.5
    inputs['qfrc_applied'][::2] = 0
    initial = run(inputs)
    for key in ('history', 'targets'):
        inputs[key] = numpy_ref.Samples(*(field[:, :0] for field in inputs[key]))
    previous = initial
    for _ in range(4):
        previous = run(inputs, previous)
        _exact(previous[0].state.target, initial[0].state.target)
        _exact(previous[0].state.feedback, initial[0].state.feedback)
        _exact(previous[0].qvel, inputs['qvel'], slice(None, None, 2))
    inputs.update(reset_ids=[1])
    cleared, _ = run(inputs, previous)
    np.testing.assert_array_equal(cleared.state.feedback.time[1], -1)
    np.testing.assert_array_equal(cleared.actuator_force[1], 0)


def test_joint_limits(run):
    inputs = _case(np.float32)
    inputs.update(delay=0, phase=0, tick_seconds=np.float32(0.0625))
    inputs['actuator_moment'][:] = [[1, 0.5], [-1, -0.5]]
    inputs['targets'].length[:] = [2, -1]
    inputs['force_max'][:, 0] = 0.25
    inputs['force_min'][:, 1] = -0.5
    limited, _ = run(inputs)
    np.testing.assert_array_equal(limited.actuator_force, [[0.25, -0.5]])
    inputs.update(force_min=-np.inf, force_max=np.inf)
    free, _ = run(inputs)
    _exact(free.unlimited_force, limited.unlimited_force)
    assert np.all(free.qvel != limited.qvel)


def test_stale_records(run):
    inputs = _case(np.float32, 7)
    inputs.update(period=1, phase=0, delay=0, substep_ticks=11)
    for key in ('targets', 'history'):
        inputs[key].time[:] += np.arange(7)[:, None]
    prior = run(inputs, run(inputs))
    for key in ('targets', 'history'):
        records = inputs[key]
        inputs[key] = numpy_ref.Samples(records.time[:, :2], records.length[:, :2] + 10, records.velocity[:, :2] - 20)
    actual, _ = run(inputs, prior)
    _exact(actual.state.target, prior[0].state.target)
    _exact(actual.state.feedback, prior[0].state.feedback)
    np.testing.assert_array_equal(actual.sample_count, 11)


def test_high_clock(run):
    inputs = _case(np.float32, 7)
    base = 2**28
    now = base + np.arange(7)
    empty = numpy_ref.Samples(np.full((7, 2), -1), np.zeros((7, 2), np.float32), np.zeros((7, 2), np.float32))
    inputs.update(state=numpy_ref.State(now, inputs['phase'].copy(), empty, empty))
    for key in ('targets', 'history'):
        inputs[key].time[:] += base - 5
    previous = run(inputs)
    assert previous[0].sample_count.min() > 2**24
    run(inputs, previous)
