"""Cross-check both device paths, including runtime regrouping and feedback.

Independent per-bus work and thermal checks for regenerative braking.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.actuation.drives.regen_diversion import reference as regen_diversion
from neuron_sim.actuation.drives.regen_diversion.reference import DiversionResult, run
from tests.support import compiled
from tests.support.chip_probe import resources

LIMIT = 16 * float(np.finfo(np.float32).eps)
ROUTES = np.array([[[0, 1, 2], [3, -1, 4], [-1, -1, -1]],
                   [[3, 1, 5], [0, 2, -1], [-1, -1, 4]]], np.int32)


def scene(case, nenv):
    rng = np.random.default_rng(182 + nenv)
    moment = np.tile(np.array([[2, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1],
                               [0, 0, 0], [1, 1, -1]], np.float32), (nenv, 1, 1))
    velocity = np.tile(np.array([1, 1, -2], np.float32), (nenv, 1))
    request = np.tile(np.array([-7, 6, 3, -4, -9, 5], np.float32), (nenv, 1))
    energy = np.zeros((nenv, 3), np.float32)
    temp = np.full_like(energy, 25)
    slots = ROUTES[np.arange(nenv) % 2]
    if case == 'mixed':
        moment[:] = rng.integers(-5, 6, moment.shape) / 2
        velocity[:] = rng.integers(-8, 9, velocity.shape) / 4
        request[:] = rng.integers(-32, 33, request.shape) / 4
        temp[:] = rng.integers(18, 46, temp.shape)
        energy[:] = rng.integers(0, 41, energy.shape) / 4
    elif case == 'fill':
        energy[:] = [9.75, 10, 9]
        temp[:] = [35, 40, 42]
    elif case == 'empty':
        slots.fill(-1)
        temp[:] = [40, 35, 55]
    elif case == 'feedback':
        temp[:] = [29, 36, 32]
        energy[:] = [9, 6, 10]
    args = dict(actuator_moment=moment, qvel=velocity, requested_force=request, group_slots=slots,
                energy=energy, capacity=10, charge_limit=[6, 5, 0], dump_limit=[8, 3, 4], temperature=temp,
                dt=0.25, ambient=20, heat_capacity=[1, 2, 3], conductance=[0, 0.75, 9], onset=30, cutoff=40)
    if case == 'limits':
        args.update(dt=0.3, capacity=[0, 0.7, 0], charge_limit=30, dump_limit=0, conductance=[2, 0, 0.0001])
    return args


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.drives.regen_diversion import kernel as regen_diversion

    spec, initial = regen_diversion.bind(**scene('mixed', 7))
    kernel = regen_diversion.build(spec)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    if request.param == 'nki':
        def simulate(data):
            with _testing.simulator_only():
                output, info = _conv.run_segment(spec, data, 'regen_diversion')
            assert info['executed'] == 'simulator'
            return output

        yield simulate
        return

    folder = tmp_path_factory.mktemp('regen')
    compiler = compiled.namespace()
    inputs, = kernel.batches(initial)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] == kernel.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*ports):
        for name, value in zip(kernel.reads, ports, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(*inputs), first, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    with patch.object(kernel, 'simulate_batch', new=replay):
        yield kernel.simulate


def reference(args):
    rows = []
    for env, table in enumerate(args['group_slots']):
        row = {name: value[env:env + 1] if isinstance(value, np.ndarray) else value for name, value in args.items()}
        row['group_slots'] = table
        rows.append(run(**row))
    return DiversionResult(*(np.concatenate(parts) for parts in zip(*rows, strict=True)))


def check(data, result, expected):
    peak = (0., '', 0)
    absolute = 0.

    def compare(name, actual, target, magnitude=None):
        nonlocal peak, absolute
        target = target.astype(float)
        error = abs(actual.astype(float) - target)
        ratio = error / (LIMIT * (1 + (abs(target) if magnitude is None else magnitude)))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, actual[index], target[index], ratio[index])
        peak = max(peak, (float(ratio[index]), name, int(index[0])))
        absolute = max(absolute, float(error.max()))

    moment = data.actuator_moment.astype(float)
    request = data.requested_force.astype(float)
    force = expected.actuator_force.astype(float)
    scales = dict(actuator_velocity=abs(moment * data.qvel[:, None, :]).sum(axis=2),
                  qfrc_actuator=abs(moment * force[..., None]).sum(axis=1), unmet_force=abs(request) + abs(force))
    for name, target in expected._asdict().items():
        actual = getattr(result, name)
        assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
        compare(name, actual, target, scales.get(name))
    fixed = (force == request) | (force == 0)
    assert result.actuator_force[fixed].tobytes() == expected.actuator_force[fixed].tobytes()
    endpoint = (expected.energy == data.energy) | (expected.energy == data.capacity)
    assert result.energy[endpoint].tobytes() == expected.energy[endpoint].tobytes()
    step = float(data.dt[0, 0])
    compare('axis work', result.shaft_power.astype(float) * step, expected.actuator_velocity * force * step)
    members = data.group_slots[..., None] == np.arange(force.shape[1])
    routes = members.any(axis=2).astype(float)
    axis_work = routes * result.shaft_power[:, None, :] * step
    work = axis_work.sum(axis=2)
    shared = result.shared_power.astype(float) * step
    compare('load work', np.maximum(axis_work, 0).sum(axis=2), shared + step * result.supply_power)
    compare('braking work', np.maximum(-axis_work, 0).sum(axis=2),
            shared + step * result.charge_power + step * result.dump_power)
    stored = result.energy.astype(float) - data.energy
    balance = work + stored + step * (result.dump_power.astype(float) - result.supply_power)
    magnitude = (routes * abs(expected.shaft_power[:, None, :])).sum(axis=2) * step
    magnitude += expected.energy.astype(float) + data.energy + step * (expected.dump_power + expected.supply_power)
    compare('group balance', balance, np.zeros_like(work), magnitude)
    compare('storage', stored, expected.charge_power.astype(float) * step, expected.energy.astype(float) + data.energy)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['mixed', 'fill', 'empty', 'swap', 'feedback', 'limits'])
def test_settlement(launch, case, nenv):
    from neuron_sim.actuation.drives.regen_diversion import kernel as regen_diversion

    args = scene(case, nenv)
    history = {}
    for frame in range({'swap': 2, 'feedback': 6}.get(case, 1)):
        if case == 'swap':
            args['group_slots'] = ROUTES[(np.arange(nenv) + frame) % 2]
        if case == 'feedback' and frame == 3:
            args['requested_force'] = -args['requested_force']
        _, data = regen_diversion.bind(**args)
        expected = reference(args | history)
        result = launch(data)
        check(data, result, expected)
        if case == 'feedback':
            args.update(energy=result.energy, temperature=result.temperature)
            history.update(energy=expected.energy, temperature=expected.temperature)


@pytest.fixture(scope='module')
def peaks():
    ratios = {np.float32: 0, np.float64: 0}
    yield ratios


def _check(peaks, moment, qvel, request, slots, energy=0, capacity=10, charge_limit=6, dump_limit=8,
           temperature=20, dt=0.5, ambient=20, heat_capacity=2, conductance=0, onset=30, cutoff=40):
    dtype = request.dtype.type
    shape = (len(request), len(slots))
    params = [np.broadcast_to(np.asarray(value, dtype=dtype), shape).astype(float)
              for value in (energy, capacity, charge_limit, dump_limit, temperature, ambient,
                            heat_capacity, conductance, onset, cutoff)]
    dt = float(dtype(dt))
    terms = moment.astype(float) * qvel[:, None, :]
    speed = terms.sum(axis=2)
    work = speed * request * dt
    force = np.zeros_like(speed)
    expected = {name: np.zeros(shape) for name in ('shared_power', 'supply_power', 'charge_power',
                                                  'dump_power', 'energy', 'temperature')}
    for env, group in np.ndindex(shape):
        index = env, group
        start, cap, rate, watts, temp, air, mass, cooling, warm, hot = (float(arr[index]) for arr in params)
        axes = [axis for axis in slots[group] if axis >= 0]
        load = sum(max(0, work[env, axis]) for axis in axes)
        braking = sum(max(0, -work[env, axis]) for axis in axes)
        headroom = min(cap - start, rate * dt)
        if temp >= hot:
            watts = 0
        elif temp > warm:
            watts *= 1 - (temp - warm) / (hot - warm)
        used = min(braking, load + headroom + watts * dt)
        for axis in axes:
            fraction = used / braking if work[env, axis] < 0 else 1
            force[env, axis] = float(request[env, axis]) * fraction
        stored = min(headroom, max(0, used - load))
        heat = max(0, used - load - stored)
        if cooling:
            equilibrium = air + heat / (dt * cooling)
            end = equilibrium + (temp - equilibrium) * math.exp(-dt * cooling / mass)
        else:
            end = temp + heat / mass
        expected['temperature'][index] = end
        expected['energy'][index] = start + stored
        expected['shared_power'][index] = min(load, used) / dt
        expected['supply_power'][index] = max(0, load - used) / dt
        expected['charge_power'][index] = stored / dt
        expected['dump_power'][index] = heat / dt

    result = regen_diversion.run(moment, qvel, request, slots, energy, capacity, charge_limit, dump_limit,
                                 temperature, dt, ambient, heat_capacity, conductance, onset, cutoff)

    def compare(actual, reference, magnitude=None):
        assert actual.shape == reference.shape and actual.dtype == dtype
        scale = np.abs(reference) if magnitude is None else magnitude
        ratio = np.abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (scale + 1))
        assert np.all(ratio <= 1), (actual, reference, ratio.max())
        peaks[dtype] = max(peaks[dtype], ratio.max(initial=0))

    for name, reference in expected.items():
        compare(getattr(result, name), reference)
    compare(result.actuator_velocity, speed, np.abs(terms).sum(axis=2))
    compare(result.actuator_force, force)
    compare(result.unmet_force, request - force, np.abs(request.astype(float)) + np.abs(force))
    compare(result.shaft_power, speed * force)
    contributions = moment.astype(float) * force[..., None]
    compare(result.qfrc_actuator, contributions.sum(axis=1), np.abs(contributions).sum(axis=1))
    fixed = (force == request) | (force == 0)
    np.testing.assert_array_equal(result.actuator_force[fixed], force[fixed])
    endpoint = (expected['energy'] == params[0]) | (expected['energy'] == params[1])
    np.testing.assert_array_equal(result.energy[endpoint], expected['energy'][endpoint])
    for group, row in enumerate(slots):
        axes = [axis for axis in row if axis >= 0]
        mechanical = (speed[:, axes] * result.actuator_force[:, axes]).sum(axis=1) * dt
        balance = (mechanical + result.energy[:, group].astype(float) - params[0][:, group]
                   + dt * (result.dump_power[:, group].astype(float) - result.supply_power[:, group]))
        magnitude = (np.abs(speed[:, axes] * force[:, axes]).sum(axis=1) * dt
                     + expected['energy'][:, group] + params[0][:, group]
                     + dt * (expected['dump_power'][:, group] + expected['supply_power'][:, group]))
        compare(balance.astype(dtype), np.zeros_like(balance), magnitude)
    return result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('energy,charge,dump,temp,load', [
    (0, 30, 8, 20, 0), (10, 30, 8, 20, 0), (9, 6, 8, 20, 3), (0, 6, 8, 35, 2),
    (0, 0, 0, 20, 4), (10, 0, 0, 40, 20), (0, 6, 8, 40, 0), (10, 6, 8, 45, 0),
    (10, 6, 8, 30, 23), (0, 0, 20, 30, 0), (0, 0, 0, 20, 0),
])
def test_priority(dtype, peaks, energy, charge, dump, temp, load):
    moment = np.array([[[2], [-1], [1], [0]]], dtype)
    request = np.array([[-7, 6, load, -4]], dtype)
    _check(peaks, moment, np.ones((1, 1), dtype), request, [[2, 0, 3, 1]],
           energy=energy, charge_limit=charge, dump_limit=dump, temperature=temp)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_feedback(dtype, peaks):
    moment = np.ones((1, 1, 1), dtype)
    qvel = np.ones((1, 1), dtype)
    energy, temp = 9, 29
    for command, expected in [(-20, 8), (-20, 2.4), (-20, 0.48), (0, 0), (-20, 8)]:
        idle = command == 0
        result = _check(peaks, moment, qvel, np.array([[command]], dtype), [[0]], energy=energy,
                        temperature=temp, heat_capacity=1, conductance=4 if idle else 0, dt=1)
        energy, temp = result.energy, result.temperature
        assert energy.item() == 10
        ratio = abs(result.dump_power.item() - expected) / (16 * float(np.finfo(dtype).eps) * (expected + 1))
        assert ratio <= 1
        peaks[dtype] = max(peaks[dtype], ratio)
        assert (result.dump_power.item() == 0) == idle


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_capacity_and_fill(dtype, peaks):
    moment = np.ones((1, 4, 1), dtype)
    request = np.array([[3, -10, -7, 1]], dtype)
    result = _check(peaks, moment, np.ones((1, 1), dtype), request, [[0, 1], [2, 3]],
                    capacity=[0, 0.7], dump_limit=0, dt=0.3)
    np.testing.assert_array_equal(result.energy, np.array([[0, 0.7]], dtype))
    np.testing.assert_array_equal(result.actuator_force[0, :2], [3, -3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_groups(dtype, peaks, nenv):
    rng = np.random.default_rng(82)
    moment = rng.integers(-3, 4, (nenv, 8, 3)).astype(dtype) / 2
    qvel = rng.integers(-8, 9, (nenv, 3)).astype(dtype) / 4
    request = rng.integers(-32, 33, (nenv, 8)).astype(dtype) / 4
    slots = np.array([[5, 0, 3, 1], [2, -1, 6, 4], [-1, -1, -1, -1]])
    energy = rng.integers(0, 41, (nenv, 3)).astype(dtype) / 4
    temp = rng.integers(18, 44, (nenv, 3)).astype(dtype)
    for array in (moment, qvel, request, energy, temp):
        array.flags.writeable = False
    result = _check(peaks, moment, qvel, request, slots, energy=energy, temperature=temp,
                    charge_limit=[7, 3, 1], dump_limit=[6, 4, 5], conductance=[0, 0.75, 1], dt=0.25)
    np.testing.assert_array_equal(result.unmet_force[:, 7], request[:, 7])
    np.testing.assert_array_equal(result.energy[:, 2], energy[:, 2])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('invalid', [dict(group_slots=[[0], [0]]), dict(group_slots=[[-2]]), dict(dt=0),
                                     dict(energy=11), dict(charge_limit=-1), dict(dump_limit=-1),
                                     dict(heat_capacity=0), dict(conductance=-1), dict(cutoff=30)])
def test_invalid(dtype, invalid):
    args = dict(group_slots=[[0]], energy=0, capacity=10, charge_limit=1, dump_limit=1, temperature=20,
                dt=1, ambient=20, heat_capacity=1, conductance=0, onset=30, cutoff=40)
    with pytest.raises(ValueError):
        regen_diversion.run(np.ones((1, 1, 1), dtype), np.ones((1, 1), dtype), np.ones((1, 1), dtype),
                            **(args | invalid))
