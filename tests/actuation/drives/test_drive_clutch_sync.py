"""Both execution levels consume the same dynamic clutch inputs as the reference.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_clutch_sync import reference as numpy_ref
from neuron_sim.actuation.drives.drive_clutch_sync import reference as drive_clutch_sync
from tests.support.chip_probe import resources

BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_clutch_sync import kernel
    from tests.support import compiled

    folder = tmp_path_factory.mktemp('clutch')
    ones = np.ones((1, 3), np.float32)
    model, data = kernel.bind(ones * 5, ones, ones, ones, 1, 2, 6, [4, 6, 8], 1, 1)
    program = kernel.build(model)
    initial = next(program.batches(data))
    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    files = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in files:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in files)

    for got, ref in zip(replay(initial), first, strict=True):
        assert_array_equal(got, ref, strict=True)
    return replay


def _compiled(program, data, replay):
    from neuron_sim.actuation.drives.drive_clutch_sync import kernel

    batches = [replay(batch) for batch in program.batches(data)]
    result = []
    for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        raw = np.concatenate(parts).reshape(-1, host.shape[1])[:data.nenv]
        if host.dtype == bool:
            assert raw.dtype == np.int32 and np.isin(raw, (0, 1)).all()
            raw = raw.astype(bool)
        result.append(raw)
    return kernel.ClutchSyncResult(*result)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_clutch_sync import kernel

    replay = request.getfixturevalue('compiled') if request.param == 'trn2' else None

    def execute(args):
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')):
            model, data = kernel.bind(*args)
            program = kernel.build(model)
            assert program.writes == numpy_ref.ClutchSyncResult._fields
            if replay is not None:
                return _compiled(program, data, replay)
            result, info = _conv.run_segment(model, data, program.segment)
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('drive_clutch_sync', 'kernel')
            return kernel.ClutchSyncResult(*(getattr(result, name) for name in program.writes))

    return execute


def _check(actual, expected, args):
    budget = np.float32(args[4]) * np.asarray(args[7], np.float32) * expected.pressure
    near = (budget > 0) & (abs(abs(expected.sync_impulse) - budget) < BOUND * (budget + 1))
    assert 100 * near.sum() <= near.size
    peak = 0.
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype
        if ref.dtype == bool:
            assert_array_equal(got, ref, err_msg=name)
        else:
            assert np.isfinite(got).all()
            reference = ref.astype(float)
            ratio = abs(got.astype(float) - reference) / (BOUND * (abs(reference) + 1))
            assert ratio.max() <= 1, (name, ratio.max())
            peak = max(peak, ratio.max())
    assert not np.shares_memory(actual.pressure, actual.history)
    assert_array_equal(actual.history, actual.pressure)
    assert_array_equal(actual.rotor_velocity[actual.locked], actual.qvel[actual.locked])
    for got, start in zip(actual[:2], args[:2], strict=True):
        assert_array_equal(got[actual.released].view('u4'), start[actual.released].view('u4'))


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', [('forward', 1), ('reverse', 7), ('fixed', 7), ('holding', 1),
                                      ('boundary', 129), ('mixed', 129)])
def test_transfer(launch, case, nenv):
    ones = np.ones((nenv, 3), np.float32)
    rotor, load = 5 * ones, ones.copy()
    old, ctrl = .25 * ones, 2 * ones
    params = (1., 2., 6., [4., 8., 0.], .75, .5)
    if case == 'reverse':
        rotor, load = -rotor, -load
    elif case == 'fixed':
        params = (1., [2.**40, 1., 1.], [1., 2.**40, 2.**40], [8., 2., 8.], 1., 1.)
    elif case == 'holding':
        rotor, old, ctrl = load.copy(), np.array([[1, 0, 1]], np.float32), -ones
        params = (.25, 1., 2., [8., 8., 0.], 1., 2.)
    elif case == 'boundary':
        limits = ones * 8
        limits[::2] = 4
        limits[-1, 0] = 6
        params = (1., 2., 6., limits, 1., 1.)
    elif case == 'mixed':
        rng = np.random.default_rng(172)
        rotor, load, ctrl = (rng.uniform(-3, 3, ones.shape).astype('f') for _ in range(3))
        old = rng.random(ones.shape, dtype='f')
        params = (.13, *(rng.uniform(.3, 5, ones.shape).astype('f') for _ in range(5)))
    args = rotor, load, old, ctrl, *params
    expected = numpy_ref.run(*args)
    actual = launch(args)
    _check(actual, expected, args)
    if case == 'fixed':
        assert_array_equal(actual.rotor_velocity[:, 0].view('u4'), rotor[:, 0].view('u4'))
        assert_array_equal(actual.qvel[:, 1:].view('u4'), load[:, 1:].view('u4'))
    if case == 'boundary':
        assert actual.locked[-1, 0] and actual.sliding[-1, 1]
    if case in ('forward', 'reverse'):
        assert_array_equal(actual.impulse, np.broadcast_to([4, 6, 0], ones.shape) * (1 if case == 'forward' else -1))


@pytest.mark.simulator
def test_engage_reverse_release(launch):
    ones = np.ones((7, 3), np.float32)
    state = reference = (3 * ones, -ones, 0 * ones)
    params = (.25, [1., 2., 3.], [2., 3., 1.], [5., 13., 4.], [1., 2., .5], [2., 1., 2.])
    modes = set()
    for step, target in enumerate((2, 1, 1, 1, .5, -1, -1, -1)):
        if step == 4:
            state = (state[0] - 4, *state[1:])
            reference = (reference[0] - 4, *reference[1:])
        args = (*state, target * ones, *params)
        expected = numpy_ref.run(*reference, target * ones, *params)
        actual = launch(args)
        _check(actual, numpy_ref.run(*args), args)
        _check(actual, expected, args)
        modes.update(name for name in ('released', 'sliding', 'locked') if getattr(actual, name).any())
        state = actual.rotor_velocity, actual.qvel, actual.history
        reference = expected.rotor_velocity, expected.qvel, expected.history
    assert modes == {'released', 'sliding', 'locked'} and actual.released.all()


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('limit, transfer, rotor_end, load_end, heat, mode', [
    (0, 0, 3, -1, 0, 'released'),
    (6, 3, 1.5, -0.5, 9, 'sliding'),
    (24, 6, 0, 0, 12, 'locked'),
])
def test_two_inertias(dtype, sign, limit, transfer, rotor_end, load_end, heat, mode):
    rotor = np.array([[3 * sign]], dtype)
    load = np.array([[-sign]], dtype)
    pressure = np.ones_like(load)
    result = drive_clutch_sync.run(rotor, load, pressure, pressure, 0.5, 2, 6, limit, 1, 1)
    for name in ('released', 'sliding', 'locked'):
        np.testing.assert_array_equal(getattr(result, name), name == mode)
    for actual, expected in ((result.rotor_velocity, sign * rotor_end), (result.qvel, sign * load_end),
                             (result.sync_impulse, sign * 6), (result.impulse, sign * transfer),
                             (result.actuator_force, sign * 2 * transfer), (result.dissipated_work, heat)):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(2 * (rotor - result.rotor_velocity), result.impulse)
    np.testing.assert_array_equal(6 * (result.qvel - load), result.impulse)


def test_lock_boundary(dtype):
    load = np.ones((129, 1), dtype)
    rotor = load * 5
    limit = np.full_like(load, 8)
    limit[::2] = 4
    limit[-1] = 6
    result = drive_clutch_sync.run(rotor, load, load, load, 1, 2, 6, limit, 1, 1)
    np.testing.assert_array_equal(result.locked, limit >= 6)
    np.testing.assert_array_equal(result.sliding, limit < 6)
    np.testing.assert_array_equal(result.qvel[result.locked], 2)
    np.testing.assert_array_equal(result.rotor_velocity[result.locked], 2)


def test_holding_and_release(dtype):
    rotor = np.full((1, 3), 2, dtype)
    load = rotor.copy()
    previous = np.array([[1, 0, 1]], dtype)
    ctrl = np.full_like(load, -1)
    result = drive_clutch_sync.run(rotor, load, previous, ctrl, 0.25, 1, 2, [8, 8, 0], 1, 2)
    np.testing.assert_array_equal(result.pressure, [[0.5, 0, 0.5]])
    np.testing.assert_array_equal(result.locked, [[True, False, False]])
    np.testing.assert_array_equal(result.released, [[False, True, True]])
    np.testing.assert_array_equal(result.impulse, 0)
    np.testing.assert_array_equal(result.dissipated_work, 0)
    np.testing.assert_array_equal(result.rotor_velocity, rotor)
    np.testing.assert_array_equal(result.qvel, load)


def _reference(rotor, load, pressure, target, inertia, mass, limit, rise, fall, dt):
    goal = min(1, max(0, target))
    if goal > pressure:
        pressure = min(goal, pressure + rise * dt)
    else:
        pressure = max(goal, pressure - fall * dt)
    total = inertia + mass
    momentum = inertia * rotor + mass * load
    reduced = inertia * mass / total
    gap = rotor - load
    reach = dt * limit * pressure / reduced
    remaining = np.copysign(max(0, abs(gap) - reach), gap)
    end_rotor = (momentum + mass * remaining) / total
    end_load = (momentum - inertia * remaining) / total
    transferred = reduced * (gap - remaining)
    loss = reduced * (gap**2 - remaining**2) / 2
    return (end_rotor, end_load, pressure, reduced * gap, transferred, transferred / dt, loss,
            reach == 0, reach > 0 and remaining != 0, reach > 0 and remaining == 0, pressure)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_history_and_reversal(dtype, nenv):
    rng = np.random.default_rng(72)
    shape = (nenv, 3)
    rotor = rng.uniform(1, 3, shape).astype(dtype)
    load = rng.uniform(-2, 0, shape).astype(dtype)
    previous = np.zeros_like(load)
    params = np.array([[1, 2, 3], [2, 3, 1], [6, 12, 4], [1, 2, 0.5], [2, 1, 2]], dtype)
    inertia, mass = params[:2].astype(float)
    ref_rotor, ref_load, ref_pressure = (value.astype(float) for value in (rotor, load, previous))
    dt = 0.25
    peak = 0.0
    thresholds = 0

    def check(actual, reference, scale=None):
        nonlocal peak
        assert actual.shape == shape
        bound = 16 * np.finfo(dtype).eps * (1 + (abs(reference) if scale is None else scale))
        ratio = abs(actual.astype(float) - reference) / bound
        assert np.all(ratio <= 1), ratio.max()
        peak = max(peak, ratio.max())

    for step, target in enumerate([2, 1, 1, 1, 1, 0.5, 0, 0, 0, 1], 1):
        if step in (5, 9):
            rotor = rotor - 4
            ref_rotor -= 4
        ctrl = np.full_like(load, target)
        inputs = (rotor, load, previous, ctrl, *params)
        copies = [value.copy() for value in inputs]
        result = drive_clutch_sync.run(rotor, load, previous, ctrl, dt, *params)
        for value, saved in zip(inputs, copies, strict=True):
            np.testing.assert_array_equal(value, saved)
        assert not np.shares_memory(result.pressure, result.history)
        rows = [_reference(ref_rotor[row, col], ref_load[row, col], ref_pressure[row, col], target,
                           *params[:, col].astype(float), dt) for row, col in np.ndindex(shape)]
        expected = np.array(rows).T.reshape(len(result), *shape)
        budget = expected[2] * dt * params[2]
        near = abs(abs(expected[3]) - budget) < 16 * np.finfo(dtype).eps * (budget + 1)
        thresholds += np.count_nonzero(near & (budget > 0))
        for name, actual, reference in zip(result._fields, result, expected, strict=True):
            if name in ('released', 'sliding', 'locked'):
                assert actual.dtype == np.bool_
                np.testing.assert_array_equal(actual, reference)
            else:
                assert actual.dtype == dtype
                check(actual, reference)
        before = inertia * ref_rotor + mass * ref_load
        after = inertia * result.rotor_velocity + mass * result.qvel
        scale = abs(inertia * ref_rotor) + abs(mass * ref_load)
        check(after, before, scale)
        kinetic = (inertia * ref_rotor**2 + mass * ref_load**2) / 2
        final = (inertia * result.rotor_velocity.astype(float)**2 + mass * result.qvel.astype(float)**2) / 2
        energy_scale = kinetic + (inertia * expected[0]**2 + mass * expected[1]**2) / 2
        check(final + result.dissipated_work, kinetic, energy_scale)
        assert np.all(result.dissipated_work >= 0)
        assert np.all(result.impulse * (rotor - load) >= 0)
        np.testing.assert_array_equal(result.qvel[result.locked], result.rotor_velocity[result.locked])
        np.testing.assert_array_equal(result.qvel[result.released], load[result.released])
        np.testing.assert_array_equal(result.rotor_velocity[result.released], rotor[result.released])
        ref_rotor, ref_load, ref_pressure = expected[:3]
        rotor, load, previous = result.rotor_velocity, result.qvel, result.history
    assert thresholds <= 0.01 * load.size * step


@pytest.mark.parametrize('field, value', [('timestep', 0), ('rotor_inertia', -1), ('load_inertia', 0),
                                         ('torque_limit', -1), ('rise', np.inf), ('fall', -1)])
def test_invalid_parameter(dtype, field, value):
    state = np.ones((1, 1), dtype)
    params = dict(timestep=1, rotor_inertia=1, load_inertia=2, torque_limit=3, rise=1, fall=1)
    params[field] = value
    with pytest.raises(ValueError):
        drive_clutch_sync.run(state, state, state, state, **params)
