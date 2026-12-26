"""Double-acting drives: changing frames replayed on NKI and on allocated trn2 instructions, and scalar
pressure balances and transmission checks of the reference.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.dual_chamber_drive import reference as numpy_ref
from neuron_sim.actuation.drives.dual_chamber_drive import reference as dual_chamber_drive
from tests.support import compiled
from tests.support.chip_probe import resources

LIMIT = 16 * np.finfo(np.float32).eps


def _frame(nenv):
    rng = np.random.default_rng(170 + nenv)
    shape = (nenv, 3)
    return dict(pressure=rng.uniform(2, 7, (*shape, 2)).astype('f'), ctrl=rng.uniform(-1, 1, shape).astype('f'),
                supply_pressure=rng.uniform(9, 12, shape).astype('f'),
                return_pressure=rng.uniform(0, 1, shape).astype('f'),
                actuator_length=rng.uniform(-.3, .3, shape).astype('f'),
                actuator_velocity=rng.uniform(-.5, .5, shape).astype('f'),
                actuator_moment=rng.uniform(-2, 2, (*shape, 2)).astype('f'),
                area=np.array([[2, 1], [1, 1.5], [.75, 1.25]], 'f'),
                volume0=np.array([[4, 2], [3, 4], [2, 3]], 'f'), bulk_modulus=np.array([8, 6, 5], 'f'),
                valve_coef=np.array([1, .7, .4], 'f'), leak_coef=np.array([.05, .02, .03], 'f'),
                forcerange=np.array([[-20, 20], [-15, 10], [-12, 14]], 'f'),
                timestep=.125, substeps=3, enabled=np.ones(shape, bool))


def _unpack(batches, data):
    from neuron_sim.actuation.drives.dual_chamber_drive import kernel as drive

    fields = []
    for name, tiles in zip(drive.BINDING.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        tail = (1, 2) if name == 'qfrc_actuator' else (3, host.shape[2] if host.ndim == 3 else 1)
        for tile in tiles:
            assert tile.shape == (128, 1, *tail)
            assert tile.dtype == (np.int32 if name == 'valid_volume' else np.float32)
            if name == 'valid_volume':
                assert np.isin(tile, [0, 1]).all()
        fields.append(np.concatenate(tiles)[:data.nenv].reshape(host.shape).astype(host.dtype, copy=False))
    return drive.DualChamberResult(*fields)


def _check(actual, expected, inputs):
    from neuron_sim.actuation.drives.dual_chamber_drive import kernel as drive

    np.testing.assert_array_equal(actual.valid_volume, expected.valid_volume, strict=True)
    swept = np.asarray(inputs['actuator_velocity'], 'f')[..., None] * inputs['area'] * np.array([1, -1], 'f')
    end = expected.volume + inputs['timestep'] * swept
    minimum_volume = np.minimum(expected.volume, end).min(axis=-1)
    near = np.count_nonzero(np.abs(minimum_volume) < LIMIT)
    assert near <= .01 * expected.valid_volume.size
    active = inputs['enabled'] & expected.valid_volume
    np.testing.assert_array_equal(actual.pressure[~active].view('I'), inputs['pressure'][~active].view('I'))
    if inputs['timestep'] == 0:
        np.testing.assert_array_equal(actual.pressure.view('I'), inputs['pressure'].view('I'))
    for bound in inputs['forcerange'].T:
        clipped = expected.actuator_force == bound
        np.testing.assert_array_equal(actual.actuator_force[clipped], expected.actuator_force[clipped])
    for field in (actual.supply_flow, actual.return_flow, actual.leakage, actual.actuator_force):
        assert not field[~active].view('I').any()
    arms = np.where(active[..., None], inputs['actuator_moment'], 0).astype(float)
    terms = np.abs(arms * expected.actuator_force[..., None]).sum(axis=1)
    thrust = np.abs(expected.pressure.astype(float) * inputs['area']).sum(axis=2)
    scales = {'actuator_force': np.where(active, thrust, 0), 'qfrc_actuator': terms}
    ratios = {}
    for name in drive.BINDING.writes[:-1]:
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        error = np.abs(got[finite].astype(float) - ref[finite])
        scale = scales.get(name, np.abs(ref.astype(float)))[finite]
        ratios[name] = float(np.max(error / (LIMIT * (1 + scale)), initial=0))
        assert ratios[name] <= 1, (name, ratios[name])
        if name in ('supply_flow', 'return_flow'):
            assert not got[ref == 0].view('I').any()


def _compile(kernel, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.dual_chamber_drive import kernel as drive

    compiler = compiled.namespace()
    initial = _frame(7)
    data = drive.prepare(**initial)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    stats = resources(folder)
    assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA']
    _check(_unpack([first], data), numpy_ref.run(**initial), initial)
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    command = [root / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
               '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json']
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*args):
        for name, value in zip(kernel.reads, args, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        process = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=60)
        assert 'bir_sim_0 finished' in process.stdout + process.stderr
        return tuple(np.load(output) for output in outputs)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('compiler', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.dual_chamber_drive import kernel as drive

    with patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')):
        kernel = drive.build(3, 2, 3)
    assert kernel.writes == numpy_ref.DualChamberResult._fields
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if request.param == 'compiler':
        report = kernel.compile()
        assert Path(report['neff']).stat().st_size > 0
        launch = _compile(kernel, tmp_path_factory.mktemp('chamber'))
    else:
        launch = kernel.simulate_batch

    def run(inputs):
        with (patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')),
              patch.object(nki, 'simulate', wraps=nki.simulate) as simulated):
            data = drive.prepare(**inputs)
            batches = [launch(*args) for args in kernel.batches(data)]
            assert len(batches) == (data.nenv + 127) // 128
            assert simulated.call_count == (len(batches) if request.param == 'nki' else 0)
            return _unpack(batches, data)

    return run


@pytest.mark.parametrize(('case', 'nenv'), [
    ('forward', 1), ('reverse', 7), ('closed', 7), ('leak', 1), ('motion', 7), ('blocked', 7),
    ('limited', 7), ('disabled', 7), ('invalid_start', 7), ('invalid_end', 7), ('nonfinite', 7),
    ('zero_dt', 1), ('transmission', 7), ('tail', 129), ('reversal', 129), ('restart', 7)])
def test_drive(execute, case, nenv):
    inputs = _frame(nenv)
    if case == 'forward':
        inputs['ctrl'] = [2, .5, 1]
    elif case == 'reverse':
        inputs['ctrl'] = [-.5, -2, -1]
    elif case in ('closed', 'leak', 'motion'):
        inputs['ctrl'] = 0
        if case != 'motion':
            inputs['actuator_velocity'] = 0
        if case != 'leak':
            inputs['leak_coef'].fill(0)
    elif case == 'blocked':
        inputs.update(supply_pressure=-1, return_pressure=20)
    elif case == 'limited':
        inputs['forcerange'][:] = [[-2, -1], [2, 3], [-.1, .1]]
    elif case == 'disabled':
        inputs['enabled'][::2] = False
        for name in ('ctrl', 'actuator_moment', 'supply_pressure', 'return_pressure', 'pressure'):
            inputs[name][::2] = np.nan
    elif case == 'invalid_start':
        inputs['actuator_length'][:3] = [-3, 4, -5]
        inputs['actuator_velocity'][:3] = [40, -40, 40]
    elif case == 'invalid_end':
        inputs['actuator_velocity'][::2] = [-40, 40, -40]
    elif case == 'nonfinite':
        inputs['actuator_length'][0] = [np.nan, -np.inf, np.inf]
        inputs['actuator_velocity'][1] = [np.inf, np.nan, -np.inf]
    elif case == 'zero_dt':
        inputs['timestep'] = 0
    elif case == 'transmission':
        inputs['actuator_moment'][:] = [[-3, 1], [2, -4], [-1, -2]]
    elif case == 'tail':
        inputs['enabled'][::3, 1] = False
        inputs['actuator_moment'][-1] *= -3
        inputs['actuator_length'][-1, 0] = -2
        inputs['actuator_length'][-2, 0] = 0
        inputs['actuator_velocity'][-2, 0] = 16
    history = inputs['pressure'].copy()
    for frame in range(4 if case in ('reversal', 'restart') else 1):
        if case in ('reversal', 'restart'):
            inputs['ctrl'] *= -1
            inputs['supply_pressure'] += .25
            inputs['actuator_length'] += inputs['timestep'] * inputs['actuator_velocity']
            if case == 'restart':
                inputs['enabled'][:, :2] = frame not in (1, 2)
        expected = numpy_ref.run(**(inputs | {'pressure': history}))
        actual = execute(inputs)
        _check(actual, expected, inputs)
        history = expected.pressure
        inputs['pressure'] = actual.pressure


def _case(dtype, nenv=1, nu=1):
    def batch(values):
        return np.broadcast_to(np.array(values, dtype), (nenv, nu, *np.shape(values))).copy()

    return dict(pressure=batch([5, 3]), ctrl=batch(0), supply_pressure=batch(9), return_pressure=batch(1),
                actuator_length=batch(0), actuator_velocity=batch(0), actuator_moment=batch([2, -1]),
                area=batch([2, 1])[0], volume0=batch([4, 2])[0], bulk_modulus=batch(8)[0],
                valve_coef=batch(1)[0], leak_coef=batch(0)[0], forcerange=batch([-20, 20])[0],
                timestep=0.125, substeps=1, enabled=np.ones((nenv, nu), bool))


def _replay(data, old):
    nenv, nu = old.shape[:2]
    moment = data['actuator_moment'].astype(float)
    pressure = old.copy()
    volume, inlet, outlet = (np.zeros_like(old) for _ in range(3))
    leak, force, thrust = (np.zeros((nenv, nu)) for _ in range(3))
    valid = np.ones((nenv, nu), bool)
    count = data['substeps']
    dt = data['timestep'] / count
    for env, drive in np.ndindex(nenv, nu):
        slot = env, drive
        left, right = old[slot].tolist()
        cap, rod = data['area'][drive].tolist()
        base_a, base_b = data['volume0'][drive].tolist()
        position = float(data['actuator_length'][slot])
        speed = float(data['actuator_velocity'][slot])
        finish = position + speed * data['timestep']
        volume[slot] = base_a + cap * position, base_b - rod * position
        valid[slot] = base_a + cap * min(position, finish) > 0 and base_b > rod * max(position, finish)
        if not data['enabled'][slot] or not valid[slot]:
            continue
        command = float(data['ctrl'][slot])
        source = float(data['supply_pressure'][slot])
        tank = float(data['return_pressure'][slot])
        gain = min(1, abs(command)) * float(data['valve_coef'][drive])
        modulus = float(data['bulk_modulus'][drive])
        for tick in range(count):
            offset = position + speed * (tick * dt)
            if command > 0:
                inlet[slot][0] = gain * math.sqrt(max(0, source - left))
                outlet[slot][1] = gain * math.sqrt(max(0, right - tank))
            elif command < 0:
                inlet[slot][1] = gain * math.sqrt(max(0, source - right))
                outlet[slot][0] = gain * math.sqrt(max(0, left - tank))
            leak[slot] = float(data['leak_coef'][drive]) * (left - right)
            flow_a, flow_b = inlet[slot] - outlet[slot]
            left += modulus / (base_a + cap * offset) * (flow_a - leak[slot] - cap * speed) * dt
            right += modulus / (base_b - rod * offset) * (flow_b + leak[slot] + rod * speed) * dt
        pressure[slot] = left, right
        lower, upper = data['forcerange'][drive].tolist()
        force[slot] = min(upper, max(lower, cap * left - rod * right))
        thrust[slot] = abs(cap * left) + abs(rod * right)
    terms = moment * force[..., None]
    expected = dict(pressure=pressure, volume=volume, supply_flow=inlet, return_flow=outlet,
                    leakage=leak, actuator_force=force, qfrc_actuator=terms.sum(axis=1))
    scales = dict(actuator_force=thrust, qfrc_actuator=np.abs(terms).sum(axis=1))
    return expected, scales, valid


def _reference_check(data, old):
    expected, scales, valid = _replay(data, old)
    before = data['pressure'].copy()
    actual = dual_chamber_drive.run(**data)
    dtype = before.dtype
    np.testing.assert_array_equal(data['pressure'], before)
    assert not np.shares_memory(actual.pressure, data['pressure'])
    np.testing.assert_array_equal(actual.valid_volume, valid, strict=True)
    held = ~valid | ~data['enabled']
    np.testing.assert_array_equal(actual.pressure[held], before[held])
    for field in (actual.supply_flow, actual.return_flow, actual.leakage, actual.actuator_force):
        assert not field[held].any()
    lower, upper = data['forcerange'].T
    limited = ~held & ((expected['actuator_force'] == lower) | (expected['actuator_force'] == upper))
    np.testing.assert_array_equal(actual.actuator_force[limited], expected['actuator_force'][limited])
    start = expected['volume']
    travel = data['actuator_velocity'].astype(float) * data['timestep']
    end = start + travel[..., None] * data['area'] * [1, -1]
    threshold = np.minimum(start, end).min(axis=-1)
    near = np.count_nonzero(np.abs(threshold) < 16 * np.finfo(dtype).eps)
    assert near <= 0.01 * valid.size
    peak = 0.0
    for name, reference in expected.items():
        value = getattr(actual, name)
        assert value.dtype == dtype and value.shape == reference.shape
        bound = 16 * float(np.finfo(dtype).eps) * (scales.get(name, np.abs(reference)) + 1)
        ratio = np.max(np.abs(value.astype(float) - reference) / bound)
        assert ratio <= 1, (name, ratio)
        peak = max(peak, ratio)
    return actual, expected['pressure']


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('pressures', 'coef'), [([2, 4], 0), ([5, 3], 0), ([4, 4], 0.75)])
def test_static_closed_and_equal_pressure(dtype, pressures, coef):
    data = _case(dtype)
    data['pressure'][:] = pressures
    data['leak_coef'][:] = coef
    data['substeps'] = 5
    result, _ = _reference_check(data, data['pressure'].astype(float))
    np.testing.assert_array_equal(result.pressure, data['pressure'])
    assert result.leakage.item() == 0
    assert result.actuator_force.item() == 2 * pressures[0] - pressures[1]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('speed', [-0.5, 0.5])
def test_moving_piston(dtype, speed):
    data = _case(dtype)
    data['actuator_velocity'][:] = speed
    result, _ = _reference_check(data, data['pressure'].astype(float))
    np.testing.assert_array_equal(result.pressure[0, 0], [5 - speed / 2, 3 + speed / 2])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('difference', [-2, 2])
def test_internal_leakage(dtype, difference):
    data = _case(dtype)
    data['pressure'][0, 0] = [4 + difference, 4]
    data['leak_coef'][:] = 0.5
    data['substeps'] = 4
    result, _ = _reference_check(data, data['pressure'].astype(float))
    left, right = result.pressure[0, 0].tolist()
    assert 2 * left + right == 12 + 2 * difference
    assert left - right == difference * (1 - 3 / 32) ** 4


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_valve_reversal(dtype):
    data = _case(dtype)
    old = data['pressure'].astype(float)
    for command in (2, -0.5, 0, -3, 0.25):
        data['ctrl'][:] = command
        result, old = _reference_check(data, old)
        data['pressure'] = result.pressure


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_blocked_ports(dtype):
    data = _case(dtype)
    data['ctrl'][:] = 1
    data['pressure'][:] = [10, 0.5]
    result, _ = _reference_check(data, data['pressure'].astype(float))
    np.testing.assert_array_equal(result.pressure, data['pressure'])
    assert not result.supply_flow.any() and not result.return_flow.any()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_limits_before_shared_transmission(dtype):
    data = _case(dtype, nu=3)
    data['pressure'][0, 1] = [1, 8]
    data['forcerange'][:2] = [-2, 3]
    data['actuator_moment'][0] = [[1, -2], [-3, 1], [0, 1]]
    data['timestep'] = 0
    data['ctrl'][:] = 1
    result, _ = _reference_check(data, data['pressure'].astype(float))
    np.testing.assert_array_equal(result.actuator_force, [[3, -2, 7]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[9, -1]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_invalid_and_disabled(dtype):
    data = _case(dtype, 129)
    data['actuator_length'][:3, 0] = [-2, -3, 3]
    data['actuator_velocity'][3:5, 0] = [17, -17]
    data['enabled'][5] = False
    data['substeps'] = 4
    data['forcerange'][:] = [1, 10]
    data['ctrl'][:] = 1
    with np.errstate(all='raise'):
        result, _ = _reference_check(data, data['pressure'].astype(float))
        data['actuator_moment'][:6] = np.nan
        data['ctrl'][:6] = np.nan
        masked = dual_chamber_drive.run(**data)
    for field, clean in zip(masked, result, strict=True):
        np.testing.assert_array_equal(field, clean)
    assert not result.qfrc_actuator[:6].any()


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize(('field', 'value'), [('substeps', 0), ('substeps', 1.5), ('timestep', -1),
                                            ('leak_coef', [-1]), ('forcerange', [[3, -1]])])
def test_invalid_configuration(dtype, field, value):
    data = _case(dtype)
    data[field] = np.array(value, dtype) if isinstance(value, list) else value
    with pytest.raises(ValueError):
        dual_chamber_drive.run(**data)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_continuous_shared_drives(dtype, nenv):
    data = _case(dtype, nenv, 3)
    rng = np.random.default_rng(70)
    data['pressure'][:] = rng.uniform(2.5, 6, (nenv, 3, 2))
    data['actuator_moment'][:] = rng.uniform(-2, 2, (nenv, 3, 2))
    data['actuator_length'][:] = rng.uniform(-0.5, 0.5, (nenv, 3))
    data['actuator_velocity'][:] = rng.uniform(-0.4, 0.4, (nenv, 3))
    data['supply_pressure'][:] = rng.uniform(9, 11, (nenv, 3))
    data['return_pressure'][:] = rng.uniform(0, 1, (nenv, 3))
    data['area'][:] = [[1, 1], [2, 1], [1, 1.5]]
    data['bulk_modulus'][:] = [3, 5, 7]
    data['valve_coef'][:] = [0.2, 0.4, 0.3]
    data['leak_coef'][:] = [0.1, 0, 0.05]
    data['forcerange'][:] = [[-3, 3], [-1, 4], [-2, 5]]
    data['substeps'] = 3
    data['timestep'] = 0.03125
    old = data['pressure'].astype(float)
    for command in (1, -1, 0, 0.5):
        data['enabled'][:] = rng.random((nenv, 3)) > 0.2
        data['ctrl'][:] = command * rng.uniform(-1.5, 1.5, (nenv, 3))
        result, old = _reference_check(data, old)
        data['pressure'] = result.pressure
        data['actuator_length'] += data['timestep'] * data['actuator_velocity']
