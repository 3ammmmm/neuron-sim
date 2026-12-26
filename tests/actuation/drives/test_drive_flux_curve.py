"""Physical NKI and trn2 executions against the float32 winding reference, and closed-form checks for saturated
motor windings."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.actuation.drives.drive_flux_curve import reference as numpy_ref
from neuron_sim.actuation.drives.drive_flux_curve import reference as drive
from tests.support import compiled
from tests.support.chip_probe import resources


def _case(case, count):
    rng = np.random.default_rng(142 + count)
    shape = count, 2

    def samples(size):
        return rng.uniform(-1, 1, size).astype(np.float32)

    amps = np.broadcast_to(np.array([-3, -1, 0, 1, 3], 'f'), (*shape, 5)).copy()
    links = np.broadcast_to(np.array([-3, -2, 0, 2, 4], 'f'), amps.shape).copy()
    lengths = np.full(shape, 5, np.int32)
    args = dict(actuator_moment=samples((*shape, 3)), qvel=samples((count, 3)), flux=samples(shape) * 5,
                voltage=samples(shape) * 4, resistance=[.25, .4], timestep=.125, emf_constant=[.3, .2],
                torque_constant=[1.5, .75], current_table=amps, flux_table=links, valid_length=lengths)
    if case == 'linear':
        args.update(current_table=[-1, 1], flux_table=[[-2, 2], [-.5, .5]], valid_length=None)
    elif case == 'crossing':
        args.update(flux=np.zeros(shape, 'f'), resistance=.5, timestep=1., emf_constant=0.)
    elif case == 'knots':
        args.update(timestep=0.)
        for row, knot in enumerate((-2, 2)):
            directions = np.array([-np.inf, knot, np.inf], 'f')
            args['flux'][3 * row:3 * row + 3] = np.nextafter(np.float32(knot), directions)[:, None]
    elif case == 'extrapolate':
        args['flux'][:] = [-10, 12]
    elif case == 'offset':
        amps += np.array([4., -5.], 'f')[:, None]
        links += .375
    elif case in ('lengths', 'tail', 'dynamic'):
        lengths[:] = rng.integers(2, 6, shape)
        links *= 1 + .25 * samples((*shape, 1))
        amps *= 1 + .2 * samples((*shape, 1))
        padding = np.arange(5) >= lengths[..., None]
        amps[padding], links[padding] = np.nan, -np.inf
        if case == 'tail':
            lengths[0, 0] = 0
            lengths[127, 1] = 6
    elif case == 'bad_length':
        lengths[:4, 1] = [-1, 0, 1, 6]
    elif case == 'bad_values':
        amps[0, 1, 0], links[1, 0, -1], links[2, 1, 1] = -np.inf, np.inf, np.nan
        amps[3, 0, 2], links[4, 1, 3], amps[5, 1, -1] = -1, -1, 1
    elif case == 'bad_slopes':
        amps[0, 0, 3], links[0, 0, 3:] = 1.e-25, [1.e20, 2.e20]
        links[1, 1, 3], amps[1, 1, 3:] = 1.e-25, [1.e25, 2.e25]
    else:
        assert case == 'saturated'
    return args


def _reference(data):
    """Run the unpadded NumPy reference grouped by actual table size, then combine winding contributions."""
    from neuron_sim.actuation.drives.drive_flux_curve import kernel as device

    drives = data.flux.shape[1]
    capacity = data.current_table.shape[-1]
    expected = {name: np.zeros_like(getattr(data, name)) for name in device.BINDING.writes}
    bad = expected['bad_env']
    bad[:] = ((data.valid_length < 2) | (data.valid_length > capacity)).any(axis=1)
    for column in range(drives):
        for length in range(2, capacity + 1):
            rows = np.flatnonzero(data.valid_length[:, column] == length)
            if not rows.size:
                continue
            index = rows, slice(column, column + 1)
            table = data.flux_table[index][..., :length]
            result = numpy_ref.run(data.actuator_moment[index], data.qvel[rows], data.flux[index], data.voltage[index],
                                   data.resistance[index], data.current_table[index][..., :length], table,
                                   data.timestep[0, 0], data.emf_constant[index], data.torque_constant[index])
            for name in result._fields[:5]:
                expected[name][index] = getattr(result, name)
            expected['qfrc_actuator'][rows] += result.qfrc_actuator
            bad[rows] |= result.bad_env
            for name, value in [('old_segment', data.flux[index]), ('segment', result.flux)]:
                expected[name][index] = (value[..., None] >= table[..., 1:-1]).sum(axis=-1)
    for name, value in expected.items():
        if name != 'bad_env':
            value[bad] = 0
    return expected


def _execute(kernel, data, level, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    if level == 'nki':
        actual = kernel.simulate(data)
        return {name: getattr(actual, name) for name in kernel.writes}
    compiler = compiled.namespace()['compile_trn2']
    batches = []
    for index, batch in enumerate(kernel.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler(kernel.function, *batch, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size and '--target trn2' in (path / 'log-neuron-cc.txt').read_text()
        report = resources(path)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return {name: np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
            for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)}


def _check(actual, expected, moment):
    for name, target in expected.items():
        value = actual[name]
        assert value.shape == target.shape
        if name == 'bad_env':
            assert value.dtype in (np.bool_, np.int32)
            np.testing.assert_array_equal(value, target)
        elif name in ('old_segment', 'segment'):
            np.testing.assert_array_equal(value, target, strict=True)
        else:
            assert value.dtype == target.dtype == np.float32
            np.testing.assert_array_equal(value[expected['bad_env']], 0.)
            error = np.abs(value.astype(float) - target)
            scale = np.abs(target.astype(float))
            if name == 'qfrc_actuator':
                scale = np.abs(moment.astype(float) * expected['actuator_force'][..., None]).sum(axis=1)
            bound = 16 * np.finfo(np.float32).eps * (1 + scale)
            ratio = error / bound
            worst = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio.max() <= 1., (name, worst, value[worst], target[worst])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [
    ('linear', 7), ('saturated', 1), ('crossing', 1), ('knots', 6), ('extrapolate', 3), ('offset', 7),
    ('lengths', 9), ('bad_length', 7), ('bad_values', 7), ('bad_slopes', 5), ('tail', 129), ('dynamic', 7),
])
def test_windings(level, case, count, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_flux_curve import kernel as device

    args = _case(case, count)
    kernel = device.build(2, 3, np.shape(args['current_table'])[-1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    steps = {'crossing': 4, 'dynamic': 2}.get(case, 1)
    for step in range(steps):
        if case == 'crossing':
            voltage = (3., -6., 2.5, 4.25)[step]
            args['voltage'] = [voltage, -voltage]
        if case == 'dynamic' and step:
            args.update(current_table=[-4, -1, 0, 1, 2], flux_table=[-5, -3, 0, 3, 5], valid_length=[3, 4])
        data = device.bind(**args)
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            expected = _reference(data)
            actual = _execute(kernel, data, level, tmp_path / str(step))
        _check(actual, expected, data.actuator_moment)
        args['flux'] = actual['flux']


def _reference_check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1


def _reference_case(dtype):
    return dict(actuator_moment=np.array([[[-2]]], dtype), qvel=np.zeros((1, 1), dtype),
                flux=np.zeros((1, 1), dtype), voltage=0, resistance=0, timestep=1,
                current_table=[-3, -1, 0, 1, 3], flux_table=[-3, -2, 0, 2, 4],
                emf_constant=1, torque_constant=3)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('voltage,amps,inductance,energy', [
    (-5, -7, 0.5, 13), (-3, -3, 0.5, 3), (-2.5, -2, 0.5, 1.75), (-2, -1, 2, 1),
    (0, 0, 2, 0), (1, 0.5, 2, 0.25), (2, 1, 1, 1), (3, 2, 1, 2.5), (4, 3, 1, 5), (5, 4, 1, 8.5),
])
def test_piecewise(dtype, voltage, amps, inductance, energy):
    args = _reference_case(dtype)
    args['voltage'] = voltage
    result = drive.run(**args)
    assert not result.bad_env.any()
    for value, expected in zip(result[:-1], [voltage, amps, inductance, energy, 3 * amps, -6 * amps], strict=True):
        assert value.dtype == dtype
        np.testing.assert_array_equal(value, [[expected]])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('knot,left,right', [(-2, 0.5, 2), (2, 2, 1)])
def test_neighbors(dtype, knot, left, right):
    args = _reference_case(dtype)
    args.update(timestep=0, voltage=20, resistance=2)
    for direction, slope in [(-np.inf, left), (knot, right), (np.inf, right)]:
        flux = np.nextafter(dtype(knot), dtype(direction))
        args['flux'].fill(flux)
        result = drive.run(**args)
        np.testing.assert_array_equal(result.flux, [[flux]])
        np.testing.assert_array_equal(result.incremental_inductance, [[slope]])
        _reference_check(result.current, [[knot / 2 + (float(flux) - knot) / slope]], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_crossing_history(dtype):
    args = _reference_case(dtype)
    args['resistance'] = 0.5
    for voltage, flux, amps, slope, energy in [
        (3, 3, 2, 1, 2.5), (-6, -4, -5, 0.5, 7), (2.5, 1, 0.5, 2, 0.25), (4.25, 5, 4, 1, 8.5),
    ]:
        previous = args['flux'].copy()
        args['voltage'] = voltage
        result = drive.run(**args)
        np.testing.assert_array_equal(args['flux'], previous)
        assert not np.shares_memory(result.flux, args['flux'])
        np.testing.assert_array_equal(result.incremental_inductance, [[slope]])
        np.testing.assert_array_equal(result.flux, [[flux]])
        np.testing.assert_array_equal(result.current, [[amps]])
        np.testing.assert_array_equal(result.magnetic_energy, [[energy]])
        np.testing.assert_array_equal(result.actuator_force, [[3 * amps]])
        args['flux'] = result.flux


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_linear(dtype):
    moment = np.array([[[1, -2], [-1, 0.5]]], dtype)
    speed = np.array([[0.6, -0.4]], dtype)
    initial = np.array([[-0.7, 1.3]], dtype)
    voltage = np.array([[2.2, -3.1]], dtype)
    result = drive.run(moment, speed, initial, voltage, [1, 2], [-1, 1], [[-2, 2], [-0.5, 0.5]],
                       0.25, [2, 3], [3, 4])
    omega = np.array([[float(speed[0, 0]) - 2 * float(speed[0, 1]), -float(speed[0, 0]) + 0.5 * float(speed[0, 1])]])
    inductance = np.array([[2, 0.5]])
    old = initial.astype(float) / inductance
    amps = old + 0.25 * (voltage.astype(float) - omega * [2, 3] - old * [1, 2]) / inductance
    force = amps * [3, 4]
    _reference_check(result.flux, amps * inductance, dtype)
    _reference_check(result.current, amps, dtype)
    _reference_check(result.magnetic_energy, 0.5 * inductance * amps**2, dtype)
    _reference_check(result.actuator_force, force, dtype)
    _reference_check(result.qfrc_actuator, [[force[0, 0] - force[0, 1], -2 * force[0, 0] + 0.5 * force[0, 1]]],
                     dtype)
    np.testing.assert_array_equal(result.incremental_inductance, inductance)


def _closed(flux):
    excess = np.maximum(np.abs(flux) - 2, 0)
    slope = np.where(flux < -2, 0.5, np.where(flux >= 2, 1, 2))
    amps = np.sign(flux) * (np.minimum(np.abs(flux), 2) / 2 + excess / slope)
    energy = np.minimum(flux**2 / 4, 1) + excess + excess**2 / (2 * slope)
    return amps, slope, energy


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed(dtype, nenv):
    rng = np.random.default_rng(42)
    shape = (nenv, 2)
    scale = rng.uniform(0.75, 1.5, shape).astype(dtype)
    currents = np.broadcast_to(np.array([-3, -1, 1, 3], dtype), shape + (4,)).copy()
    fluxes = scale[..., None] * np.array([-3, -2, 2, 4], dtype)
    bad = np.zeros(nenv, bool)
    if nenv == 129:
        for row, table, value in [(0, currents, -3), (8, currents, -4), (17, fluxes, np.nan),
                                  (63, currents, np.inf), (127, fluxes, -10), (128, fluxes, fluxes[128, 0, 0])]:
            table[row, row % 2, 1] = value
            bad[row] = True
    moment = np.broadcast_to(np.array([[[2], [-1]]], dtype), shape + (1,))
    speed = np.zeros((nenv, 1), dtype)
    state = rng.uniform(-4, 4, shape).astype(dtype)
    factor = scale.astype(float)
    for _ in range(4):
        voltage = rng.uniform(-8, 8, shape).astype(dtype)
        old = _closed(state.astype(float) / factor)[0]
        updated = state.astype(float) + 0.5 * (voltage.astype(float) - 0.5 * old)
        amps, slope, energy = _closed(updated / factor)
        force = amps * [2, 3]
        terms = force * [2, -1]
        with np.errstate(all='raise'):
            result = drive.run(moment, speed, state, voltage, 0.5, currents, fluxes, 0.5, 1, [2, 3])
        assert result.bad_env.dtype == bool
        np.testing.assert_array_equal(result.bad_env, bad)
        for value in result[:-1]:
            np.testing.assert_array_equal(value[bad], 0)
        for value, ref in zip(result[:5], [updated, amps, slope * factor, energy * factor, force], strict=True):
            _reference_check(value[~bad], ref[~bad], dtype)
        _reference_check(result.qfrc_actuator[~bad], terms[~bad].sum(axis=1, keepdims=True), dtype,
                         np.abs(terms[~bad]).sum(axis=1, keepdims=True))
        state = result.flux


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [dict(current_table=[0], flux_table=[0]), dict(flux_table=[1, 2]),
                                     dict(timestep=-1), dict(resistance=-1)])
def test_invalid_input(dtype, invalid):
    with pytest.raises(ValueError):
        drive.run(**(_reference_case(dtype) | invalid))
