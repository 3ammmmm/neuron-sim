"""Independent shaft dynamics, work partition and storage feedback, and one shared-shaft program rebound on
both simulation levels.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.actuation.drives.drive_brake_blend import reference as drive_brake_blend
from neuron_sim.actuation.drives.drive_brake_blend import reference as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources


def single(dtype, velocity=4, torque=6, **options):
    params = dict(shaft_velocity=np.array([[velocity]], dtype), inertia=2, shaft_id=[0],
                  brake_request=np.array([[torque]], dtype), speed=[[0, 4, 8]], brake=[[0, 8, 4]],
                  friction_limit=8, energy=0, capacity=100, charge_limit=100, dt=0.5)
    return drive_brake_blend.run(**(params | options))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('initial,power,friction,regen,drag,final,unmet', [
    (0, 100, 8, 6, 0, 2.5, 0),
    (100, 100, 8, 0, 6, 2.5, 0),
    (96.75, 100, 8, 2, 4, 2.5, 0),
    (0, 6.5, 8, 2, 4, 2.5, 0),
    (0, 7.25, 1, 2, 1, 3.25, 3),
    (0, 0, 0, 0, 0, 4, 6),
])
def test_blend(dtype, sign, initial, power, friction, regen, drag, final, unmet):
    result = single(dtype, sign * 4, energy=initial, charge_limit=power, friction_limit=friction)
    angle = (4 + final) / 4
    expected = ([-sign * (regen + drag)], [0], [-sign * regen], [-sign * drag], [sign * final],
                [regen * angle], [drag * angle], initial + regen * angle, [unmet])
    for actual, value in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, np.array([value], dtype), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('velocity', [-1, 0, 1])
def test_shared_stop_once(dtype, velocity):
    result = single(dtype, velocity, shaft_id=[0, 0, 0], brake_request=np.array([[0, 0, 12]], dtype),
                    speed=[[0, 1]] * 3, brake=[[0, 1], [0, 3], [0, 0]], friction_limit=[0, 1, 3],
                    efficiency=0.5, capacity=0.25, drive_force=5)
    np.testing.assert_array_equal(result.shaft_velocity, [[0]])
    np.testing.assert_array_equal(result.regen_force, -velocity * np.array([[0.5, 1.5, 0]]))
    np.testing.assert_array_equal(result.friction_force, -velocity * np.array([[0, 0.5, 1.5]]))
    np.testing.assert_array_equal(result.drive_force, [[0, 0, 0]])
    np.testing.assert_array_equal(result.unmet_force, [[12 - 4 * abs(velocity)]])
    assert result.energy.item() == result.recovered_energy.sum() == 0.25 * velocity**2
    assert result.heat.sum() == 0.5 * velocity**2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_switch_and_cutoff(dtype):
    velocity, energy = 0, 0
    for command, torque, final, stored, heat in [(-8, 0, -2, 0, 0), (-8, 4, -1, 3, 0),
                                                 (-8, 8, 0, 3, 1), (4, 0, 1, 3, 0)]:
        result = single(dtype, velocity, torque, energy=energy, drive_force=command, cutoff=1)
        velocity, energy = result.shaft_velocity.item(), result.energy.item()
        assert (velocity, energy, result.heat.item()) == (final, stored, heat)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_competition(dtype):
    result = single(dtype, shaft_velocity=np.array([[4, -2]], dtype), shaft_id=[1, 0],
                    brake_request=np.array([[4, 4]], dtype), speed=[[0, 4]] * 2, brake=[[4, 4]] * 2,
                    charge_limit=10, capacity=5)
    np.testing.assert_array_equal(result.regen_force, [[2, -2]])
    np.testing.assert_array_equal(result.friction_force, [[2, -2]])
    np.testing.assert_array_equal(result.recovered_energy, [[1.5, 3.5]])
    np.testing.assert_array_equal(result.heat, [[1.5, 3.5]])
    np.testing.assert_array_equal(result.shaft_velocity, [[3, -1]])
    assert result.energy.item() == 5


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_store_feedback_and_independent_drive(dtype):
    params = dict(shaft_id=[0, 1, 0], brake_request=np.array([[4, 0, np.nan]], dtype),
                  speed=[[0, 4]] * 3, brake=[[4, 4]] * 3, enabled=[[True, True, False]],
                  friction_limit=[4, 0, 10], drive_force=[8, -4, 10], capacity=1.75, efficiency=0.5)
    first = single(dtype, shaft_velocity=np.array([[4, -1]], dtype), **params)
    np.testing.assert_array_equal(first.energy, [1.75])
    np.testing.assert_array_equal(first.shaft_velocity, [[3, -2]])
    np.testing.assert_array_equal(first.regen_force, [[-2, 0, 0]])
    np.testing.assert_array_equal(first.friction_force, [[-2, 0, 0]])
    second = single(dtype, shaft_velocity=first.shaft_velocity, energy=first.energy, **params)
    np.testing.assert_array_equal(second.energy, first.energy)
    np.testing.assert_array_equal(second.recovered_energy, [[0, 0, 0]])
    np.testing.assert_array_equal(second.heat, [[5, 0, 0]])
    np.testing.assert_array_equal(second.shaft_velocity, [[2, -3]])


def reference(params):
    velocity = params['shaft_velocity'].astype(float)
    request = params['brake_request'].astype(float)
    dt = params['dt']
    end = params['energy'].astype(float)
    final = velocity.copy()
    unmet = np.zeros_like(final)
    regen, drag, recovered, heat = (np.zeros_like(request) for _ in range(4))
    for env, speeds in enumerate(velocity):
        axes = []
        eta = float(params['efficiency'][env])
        for axis, signed in enumerate(speeds):
            slots = np.flatnonzero((params['shaft_id'] == axis) & params['enabled'][env])
            initial = abs(signed)
            inertia = float(params['inertia'][axis])
            motor = np.array([np.interp(initial, params['speed'][slot], params['brake'][slot])
                              if initial > params['cutoff'] else 0.0 for slot in slots])
            pads = params['friction_limit'][slots].astype(float)
            demand = request[env, slots].sum()
            possible = min(demand, motor.sum() + pads.sum(), inertia * initial / dt)
            target = max(0, initial - possible * dt / inertia)
            loss = 0.5 * inertia * (initial**2 - target**2)
            joules = loss * min(1, motor.sum() / possible) if possible else 0
            axes.append((slots, motor, pads, demand, inertia, initial, target, joules))
        total = math.fsum(axis[-1] for axis in axes)
        available = min(params['capacity'] - end[env], params['charge_limit'] * dt) / eta
        for axis, (slots, motor, pads, demand, inertia, initial, target, joules) in enumerate(axes):
            if not demand or not initial:
                unmet[env, axis] = demand
                continue
            share = joules if total <= available else available * (joules / total)
            offset = pads.sum() * dt / (2 * inertia)
            speed = target
            if share + pads.sum() * dt * (initial + target) / 2 < inertia * (initial**2 - target**2) / 2:
                speed = math.sqrt(max(0, (initial - offset)**2 - 2 * share / inertia)) - offset
            final[env, axis] = math.copysign(speed, speeds[axis])
            loss = inertia * (initial**2 - speed**2) / 2
            unmet[env, axis] = demand - inertia * (initial - speed) / dt
            travel = dt * (speeds[axis] + final[env, axis]) / 2
            for index, slot in enumerate(slots):
                if motor.sum():
                    work = share * motor[index] / motor.sum()
                    recovered[env, slot] = work * eta
                    regen[env, slot] = -work / travel
                if pads.sum():
                    heat[env, slot] = (loss - share) * pads[index] / pads.sum()
                    drag[env, slot] = -heat[env, slot] / travel
        end[env] += recovered[env].sum()
    return regen + drag, np.zeros_like(regen), regen, drag, final, recovered, heat, end, unmet


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_independent_axes(dtype, nenv):
    rng = np.random.default_rng(2501 + nenv)
    params = dict(shaft_velocity=rng.uniform(-7, 7, (nenv, 4)).astype(dtype),
                  brake_request=rng.uniform(0, 6, (nenv, 7)).astype(dtype),
                  enabled=rng.random((nenv, 7)) > 0.15, shaft_id=np.array([2, 0, 1, 0, 2, 3, 0]),
                  inertia=np.array([2, 1, 1.25, 0.5], dtype), dt=0.5, cutoff=0.375,
                  speed=np.tile(np.array([0, 2, 5], dtype), (7, 1)),
                  brake=rng.uniform(0, 5, (7, 3)).astype(dtype),
                  friction_limit=np.array([1, 2, 0, 0.5, 0, 3, 1], dtype),
                  energy=rng.uniform(0, 20, nenv).astype(dtype), capacity=20, charge_limit=24,
                  efficiency=rng.uniform(0.5, 1, nenv).astype(dtype))
    original = {key: value.copy() for key, value in params.items() if isinstance(value, np.ndarray)}
    expected = reference(params)
    result = drive_brake_blend.run(**params)
    worst = 0

    def check(actual, wanted, scale=None):
        nonlocal worst
        assert actual.shape == wanted.shape
        if scale is None:
            scale = abs(wanted)
        ratio = np.max(abs(actual.astype(float) - wanted) / (16 * np.finfo(dtype).eps * (scale + 1)))
        assert ratio <= 1
        worst = max(worst, ratio)

    for actual, wanted in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        check(actual, wanted)
    for key, value in original.items():
        np.testing.assert_array_equal(params[key], value)
    for axis, inertia in enumerate(params['inertia']):
        slots = params['shaft_id'] == axis
        start = params['shaft_velocity'][:, axis].astype(float)
        end = result.shaft_velocity[:, axis].astype(float)
        assert np.all((start * end >= 0) & (abs(end) <= abs(start)))
        work = result.recovered_energy[:, slots].sum(axis=1, dtype=float) / params['efficiency']
        work += result.heat[:, slots].sum(axis=1, dtype=float)
        check(work, inertia * (start**2 - end**2) / 2, inertia * (start**2 + expected[4][:, axis]**2) / 2)
        impulse = result.actuator_force[:, slots].sum(axis=1, dtype=float) * params['dt']
        check(impulse, inertia * (end - start), inertia * (abs(start) + abs(expected[4][:, axis])))
    check(result.energy.astype(float) - params['energy'], result.recovered_energy.sum(axis=1, dtype=float),
          expected[7] + params['energy'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('options', [dict(inertia=0), dict(dt=0), dict(energy=101), dict(charge_limit=-1),
                                     dict(efficiency=0), dict(speed=[[0, 2, 2]]), dict(brake=[[0, -1, 0]]),
                                     dict(friction_limit=-1), dict(shaft_id=[1]), dict(torque=-1),
                                     dict(torque=0, drive_force=-2), dict(enabled=1)])
def test_invalid(dtype, options):
    with pytest.raises(ValueError):
        single(dtype, **options)


def frame(nenv=1):
    return dict(shaft_velocity=np.tile(np.array([4, -2, 0], np.float32), (nenv, 1)),
                inertia=2, shaft_id=[1, 0, 0, 1, 2],
                brake_request=np.tile(np.array([4, 4, 0, 0, 0], np.float32), (nenv, 1)),
                speed=[[0, 2, 4]] * 5, brake=[[4, 4, 4]] * 5, friction_limit=2,
                energy=0, capacity=5, charge_limit=100, dt=.5)


def check(actual, expected):
    worst = absolute = 0.
    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all(), name
        assert_array_equal(value[target == 0], 0, err_msg=name)
        error = abs(value.astype(float) - target)
        fraction = error / (16 * np.finfo(np.float32).eps * (1 + abs(target.astype(float))))
        assert fraction.max() <= 1, (name, fraction.max(), np.unravel_index(fraction.argmax(), target.shape))
        worst = max(worst, fraction.max())
        absolute = max(absolute, error.max())


def compile_once(program, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_brake_blend import kernel as blend

    compiler = compiled.namespace()
    data = blend.bind(**frame())
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *next(program.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    check(unpack(data, [first]), numpy_ref.run(**frame()))
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


def unpack(data, batches):
    from neuron_sim.actuation.drives.drive_brake_blend import kernel as blend

    return blend.BlendResult(*(np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
                               for name, parts in zip(blend.BINDING.writes, zip(*batches, strict=True), strict=True)))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_brake_blend import kernel as blend
    from tests.support import kernel_contract_checks as _testing

    program = blend.build(nshaft=3, nslot=5, nknots=3)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    if request.param == 'trn2':
        replay = compile_once(program, tmp_path_factory.mktemp('drive_brake'))

    def compare(params):
        expected = numpy_ref.run(**params)
        data = blend.bind(**params)
        if request.param == 'nki':
            with _testing.simulator_only():
                state = program.simulate(data)
            result = blend.BlendResult(*(getattr(state, name) for name in program.writes))
        else:
            result = unpack(data, [replay(batch) for batch in program.batches(data)])
        check(result, expected)
        full = expected.energy == params['capacity']
        assert_array_equal(result.energy[full], expected.energy[full])
        return result

    return compare


def test_competing_axes(execute):
    params = frame()
    result = execute(params)
    assert_array_equal(result.regen_force, [[1, -1, -1, 1, 0]])
    assert_array_equal(result.shaft_velocity, [[3, -1, 0]])
    assert result.heat.sum() == result.recovered_energy.sum() == result.energy.item() == 5
    params.update(capacity=20, charge_limit=4)
    assert execute(params).energy.item() == 2
    params.update(energy=20)
    assert_array_equal(execute(params).regen_force, 0)


def test_rebind(execute):
    params = frame(7)
    params.update(capacity=30, energy=np.arange(7, dtype=np.float32) * 5, efficiency=.75)
    first = execute(params)
    params.update(shaft_id=[0, 0, 1, 2, 0])
    second = execute(params)
    assert_array_equal(second.shaft_velocity[:, 1], -2)
    assert not np.array_equal(first.actuator_force, second.actuator_force)
    params['shaft_velocity'] *= -1
    reversed_axes = execute(params)
    assert_array_equal(reversed_axes.actuator_force, -second.actuator_force)
    assert_array_equal(reversed_axes.energy, second.energy)


def test_stop_cutoff(execute):
    params = frame()
    params['shaft_velocity'][:] = [.5, -.25, 0]
    params['brake_request'][:] = 8
    params.update(cutoff=.5, drive_force=10)
    result = execute(params)
    assert_array_equal(result.shaft_velocity, 0)
    assert_array_equal(result.regen_force, 0)
    assert_array_equal(result.drive_force, 0)
    assert_array_equal(result.unmet_force, [[14, 15, 8]])
    assert result.heat.sum() == .3125


def test_saturated_friction(execute):
    params = frame()
    params.update(friction_limit=[.25, .125, .25, 0, 0], capacity=.75, efficiency=.8)
    result = execute(params)
    assert_array_equal(result.friction_force, [[.25, -.125, -.25, 0, 0]])
    assert (result.unmet_force[0, :2] > 0).all()
    assert result.energy.item() == .75
    assert abs(result.recovered_energy.sum(dtype=float) - .75) <= 16 * np.finfo(np.float32).eps * 1.75


def test_feedback(execute):
    params = frame()
    params.update(enabled=[True, True, False, True, True], drive_force=[9, 9, 9, 9, -4],
                  friction_limit=5, capacity=1.5, cutoff=1)
    params['brake_request'][0, 2] = np.nan
    for step in range(4):
        result = execute(params)
        assert result.energy.item() == 1.5
        assert_array_equal(result.drive_force, [[0, 0, 0, 0, -4]])
        assert result.shaft_velocity[0, 2] == -step - 1
        if step:
            assert_array_equal(result.recovered_energy, 0)
        params.update(shaft_velocity=result.shaft_velocity, energy=result.energy)
    assert_array_equal(result.shaft_velocity, [[0, 0, -4]])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_curves_and_tail(execute, nenv):
    rng = np.random.default_rng(125 + nenv)
    params = frame(nenv)
    params.update(shaft_velocity=rng.uniform(-7, 7, (nenv, 3)).astype(np.float32),
                  brake_request=rng.uniform(0, 6, (nenv, 5)).astype(np.float32),
                  speed=[[0, 2, 5]] * 5, brake=rng.uniform(0, 5, (5, 3)).astype(np.float32),
                  inertia=[2, 1.25, .5], friction_limit=[1, 2, 0, .5, 1], cutoff=.375,
                  energy=rng.uniform(0, 20, nenv).astype(np.float32), capacity=20, charge_limit=24,
                  efficiency=rng.uniform(.5, 1, nenv).astype(np.float32), enabled=rng.random((nenv, 5)) > .15)
    result = execute(params)
    assert (result.shaft_velocity * params['shaft_velocity'] >= 0).all()
    assert (abs(result.shaft_velocity) <= abs(params['shaft_velocity'])).all()
    assert (result.energy <= params['capacity']).all()
