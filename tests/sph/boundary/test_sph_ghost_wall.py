"""Closed-form wall states and a sample-first scalar force reference.

Compare both execution levels against the current float32 SPH frame.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.sph.boundary.sph_ghost_wall.reference import sph_ghost_wall
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    return dict(
        pos=batch([[0, 0, .5], [0, 0, 1]]), vel=batch([[1, 2, 3], [-2, 1, 0]]),
        mass=batch([2, 3]), density=batch([4, 8]), pressure=batch([10, -2]), valid=batch([1, 1], bool),
        boundary_pos=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), boundary_mass=batch([2, 1, 3]),
        boundary_normal=batch([[0, 0, 2], [1, 1, 0], [0, -2, 0]]), boundary_valid=batch([1, 1, 1], bool),
        wall_id=batch([1, 0, 1], int), wall_center=batch([[0, 0, 0], [0, 0, 0]]),
        wall_vel=np.zeros((count, 2, 3), dtype), wall_omega=np.zeros((count, 2, 3), dtype),
        pair=batch([[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2]], np.int32),
        pair_valid=batch([1, 0, 0, 0, 0, 0], bool), smoothing_length=2., viscosity=.5,
        body_acceleration=batch([0, 0, -3]), slip='no_slip',
    )


def _check(actual, reference, magnitude=None):
    reference = np.asarray(reference, np.float64)
    assert actual.shape == reference.shape
    assert np.isfinite(actual).all()
    if actual.dtype == np.float64:
        np.testing.assert_array_equal(actual, reference)
    else:
        scale = abs(reference) if magnitude is None else magnitude
        bound = 16 * np.finfo(np.float32).eps * (scale + 1)
        ratio = np.max(abs(actual - reference) / bound, initial=0.)
        assert ratio <= 1


def _run(case):
    with np.errstate(all='raise'):
        result = sph_ghost_wall(**case)
    for value in result:
        assert value.dtype == case['pos'].dtype
        assert np.isfinite(value).all()
    return result


@pytest.mark.parametrize('height', [.5, 1.])
def test_hydrostatic(dtype, height):
    case = _case(dtype)
    case['pos'][0, 0, 2] = height
    case['pressure'][0, 0] = 20 - 12 * height
    case['vel'].fill(0)
    density, pressure, vel, push, drag, reaction, torque = _run(case)
    _check(density, [[4, 0, 0]])
    _check(pressure, [[20, 0, 0]])
    slope = 6 * (315 / (64 * math.pi)) / 32 * (1 - height**2 / 4)**2 * height
    force = (40 - 12 * height) / 4 * slope
    _check(push, [[[0, 0, force], [0, 0, 0]]])
    _check(reaction, [[[0, 0, 0], [0, 0, -force]]])
    for field in vel, drag, torque:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('slip', ['slip', 'no_slip'])
def test_comoving(dtype, slip):
    case = _case(dtype)
    case['slip'] = slip
    case['pair_valid'].fill(True)
    case['wall_vel'][:] = case['vel'][:] = [3, -2, 1]
    case['pressure'].fill(0)
    case['body_acceleration'] = [0, 0, 0]
    _, pressure, vel, *forces = _run(case)
    np.testing.assert_array_equal(vel, [[[3, -2, 1]] * 3])
    for field in pressure, *forces:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('slip, expected', [('slip', [1, 2, -1]), ('no_slip', [3, -4, -1])])
def test_rotating_wall(dtype, slip, expected):
    case = _case(dtype)
    case['slip'] = slip
    case['wall_center'][0, 1] = [-1, 0, 0]
    case['wall_vel'][0, 1] = [2, -3, 1]
    case['wall_omega'][0, 1] = [0, 0, 2]
    _, _, vel, push, drag, reaction, torque = _run(case)
    _check(vel[0, 0], expected)
    coefficient = .125 * (45 / math.pi / 64 * 1.5)
    _check(drag[0, 0], coefficient * (np.array(expected) - [1, 2, 3]))
    np.testing.assert_array_equal(push[0, 0] + drag[0, 0] + reaction[0, 1], 0)
    np.testing.assert_array_equal(reaction[0, 0], 0)
    np.testing.assert_array_equal(torque[0, 1], [0, -reaction[0, 1, 2], reaction[0, 1, 1]])


def test_symmetric_neighbors(dtype):
    case = _case(dtype)
    case['pair_valid'][0, :2] = True
    case['pos'][0, 1] = [0, 0, -.5]
    case['vel'][0, 1] = -case['vel'][0, 0]
    case['density'].fill(4)
    case['pressure'].fill(10)
    case['mass'].fill(2)
    density, pressure, vel, push, drag, reaction, torque = _run(case)
    _check(density, [[4, 0, 0]])
    _check(pressure, [[10, 0, 0]])
    for field in vel, reaction, torque:
        np.testing.assert_array_equal(field, 0)
    for field in push, drag:
        assert np.any(field)
        np.testing.assert_array_equal(field[0, 0], -field[0, 1])


def test_weighted_neighbors(dtype):
    case = _case(dtype)
    case['pair_valid'][0, :2] = True
    density, pressure, vel, *_ = _run(case)
    first, second = 125 / 189, 64 / 189
    _check(density, [[first * 4 + second * 8, 0, 0]])
    _check(pressure, [[first * 16 + second * 22, 0, 0]])
    _check(vel[0, 0], [-first + 2 * second, -2 * first - second, -3 * first])


@pytest.mark.parametrize('mode', ['empty', 'disabled', 'fluid', 'sample', 'rim', 'outside'])
def test_zero_weight(dtype, mode):
    case = _case(dtype)
    if mode == 'empty':
        case['pair'] = case['pair'][:, :0]
        case['pair_valid'] = case['pair_valid'][:, :0]
    elif mode == 'disabled':
        case['pair_valid'].fill(False)
        case['pair'].fill(-999)
    elif mode == 'fluid':
        case['valid'].fill(False)
        case['pos'].fill(np.nan)
    elif mode == 'sample':
        case['boundary_valid'].fill(False)
        case['boundary_pos'].fill(np.nan)
    else:
        case['pos'][0, 0, 2] = 2 if mode == 'rim' else 3
    case['slip'] = 'slip'
    case['boundary_normal'].fill(0)
    case['wall_id'].fill(-1)
    case['density'].fill(0)
    case['wall_vel'].fill(4)
    for field in _run(case):
        np.testing.assert_array_equal(field, 0)


def test_coincident(dtype):
    case = _case(dtype)
    case['pos'].fill(0)
    _, pressure, _, push, drag, reaction, _ = _run(case)
    _check(pressure, [[10, 0, 0]])
    np.testing.assert_array_equal(push, 0)
    _check(drag[0, 0], -(45 / math.pi / 128) * np.array([1, 2, 3]))
    np.testing.assert_array_equal(reaction[0, 1], -drag[0, 0])


def test_moving_out_of_support(dtype):
    case = _case(dtype, 7)
    case['wall_vel'][:, 1, 2] = -2
    before = _run(case)
    assert np.all(before[5][:, 1, 2] != 0)
    case['boundary_pos'][::2, 0] += case['wall_vel'][::2, 1]
    case['wall_center'][::2, 1] += case['wall_vel'][::2, 1]
    for original, current in zip(before, _run(case), strict=True):
        np.testing.assert_array_equal(current[::2], 0)
        np.testing.assert_array_equal(current[1::2], original[1::2])


def _reference(case):
    data = {key: value.astype(np.float64) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
            for key, value in case.items()}
    density = np.zeros_like(data['boundary_mass'])
    pressure = np.zeros_like(density)
    velocity = np.zeros_like(data['boundary_pos'])
    push = np.zeros_like(data['pos'])
    drag = np.zeros_like(push)
    reaction = np.zeros_like(data['wall_center'])
    torque = np.zeros_like(reaction)
    outputs = density, pressure, velocity, push, drag, reaction, torque
    magnitudes = [np.zeros_like(value) for value in outputs]
    radius = data['smoothing_length']
    for env, samples in enumerate(data['boundary_pos']):
        for sample, point in enumerate(samples):
            neighbors = []
            for particle, target in data['pair'][env, data['pair_valid'][env]]:
                if target != sample:
                    continue
                offset = data['pos'][env, particle] - point
                distance2 = sum(component**2 for component in offset)
                if distance2 < radius**2:
                    neighbors.append((particle, offset, distance2, (radius**2 - distance2)**3))
            if not neighbors:
                continue
            owner = data['wall_id'][env, sample]
            arm = point - data['wall_center'][env, owner]
            speed = data['wall_vel'][env, owner] + np.cross(data['wall_omega'][env, owner], arm)
            total = sum(item[3] for item in neighbors)
            mean = np.zeros(3)
            for particle, offset, _, weight in neighbors:
                share = weight / total
                rho = data['density'][env, particle]
                head = -np.dot(data['body_acceleration'][env], offset)
                density[env, sample] += share * rho
                pressure[env, sample] += share * (data['pressure'][env, particle] + rho * head)
                mean += share * (data['vel'][env, particle] - speed)
            if data['slip'] == 'slip':
                normal = data['boundary_normal'][env, sample]
                mean -= 2 * (mean @ normal / (normal @ normal)) * normal
            else:
                mean = -mean
            velocity[env, sample] = speed + mean
            load = np.zeros(3)
            for particle, offset, distance2, _ in neighbors:
                mass = data['mass'][env, particle]
                rho = data['density'][env, particle]
                wall_mass = data['boundary_mass'][env, sample]
                wall_rho = density[env, sample]
                slope = (6 * (315 / (64 * math.pi)) / radius**9) * (radius**2 - distance2)**2
                terms = data['pressure'][env, particle] / rho**2 + pressure[env, sample] / wall_rho**2
                normal_force = mass * wall_mass * terms * (slope * offset)
                laplace = (45 / math.pi) / radius**6 * (radius - math.sqrt(distance2))
                damping = data['viscosity'] * ((mass / rho) * (wall_mass / wall_rho)) * laplace
                viscous = damping * (velocity[env, sample] - data['vel'][env, particle])
                push[env, particle] += normal_force
                drag[env, particle] += viscous
                load -= normal_force + viscous
                magnitudes[3][env, particle] += abs(normal_force)
                magnitudes[4][env, particle] += abs(viscous)
                magnitudes[5][env, owner] += abs(normal_force) + abs(viscous)
            reaction[env, owner] += load
            moment = np.cross(arm, load)
            torque[env, owner] += moment
            magnitudes[6][env, owner] += abs(moment)
    return outputs, magnitudes


@pytest.mark.parametrize('slip', ['no_slip', 'slip'])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_walls(dtype, slip, count):
    case = _case(dtype, count)
    case['slip'] = slip
    case['pair_valid'].fill(True)
    index = np.arange(count)
    case['wall_id'][1::2] = [0, 1, 0]
    case['wall_vel'][:, 0] = [1, 2, -1]
    case['wall_vel'][:, 1, 1] = index / 64
    case['wall_omega'][:, 1] = [1, -2, 1]
    case['wall_center'][:, 1] = [.25, -.5, 0]
    case['body_acceleration'][:, 0] = index / 32
    case['pressure'][:, 0] += index / 8
    case['pair'][::3, 1] = [0, 0]
    case['pair_valid'][2::4, 3] = False
    case['pair'][2::4, 3] = [-99, 99]
    expected, scales = _reference(case)
    result = _run(case)
    for field, (actual, reference) in enumerate(zip(result, expected, strict=True)):
        _check(actual, reference, scales[field] if field >= 3 else None)
    residual = sum(value.sum(axis=1, dtype=np.float64) for value in result[3:6])
    if dtype == np.float64:
        np.testing.assert_array_equal(residual, sum(value.sum(axis=1) for value in expected[3:6]))
    else:
        magnitude = sum(value.sum(axis=1) for value in scales[3:6])
        ratio = np.max(abs(residual) / (16 * np.finfo(np.float32).eps * (magnitude + 1)))
        assert ratio <= 1


@pytest.mark.parametrize('field', ['density', 'boundary_normal', 'wall_id', 'pair', 'slip'])
def test_invalid_active_input(dtype, field):
    case = _case(dtype)
    case['slip'] = 'slip'
    if field == 'slip':
        case[field] = 'unknown'
    else:
        case[field].fill(-1 if field in ('pair', 'wall_id') else 0)
    with pytest.raises(ValueError):
        sph_ghost_wall(**case)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiler', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda leaf, args: leaf.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.fresh()

    def compiled(leaf, args):
        folder = tmp_path / f'batch-{len(list(tmp_path.iterdir()))}'
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        return outputs

    return compiled


def _frame(nenv, slip):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype=dtype), nenv, axis=0)

    frame = dict(pos=batch([[0, .25, .5], [.5, 0, .125], [-.25, .25, .25]]),
                 vel=batch([[1, 2, -1], [-1, 1, .5], [.25, 0, -2]]), mass=batch([1, .75, 2]),
                 density=batch([4, 5, 3]), pressure=batch([3, -2, 1]), valid=batch([1, 1, 1], bool),
                 boundary_pos=batch([[0, 0, 0], [.25, -.25, 0], [-.5, 0, 0]]),
                 boundary_normal=batch([[1, 0, 2], [0, -2, 1], [1, 3, 0]]), boundary_mass=batch([.5, 1, 1.5]),
                 boundary_valid=batch([1, 1, 1], bool), wall_id=batch([1, 0, 1], np.int32),
                 wall_center=batch([[-.25, 0, 0], [0, 0, -.5]]), wall_vel=batch([[1, .5, 0], [-.25, .5, 1]]),
                 wall_omega=batch([[0, 1, 2], [1, 0, -.5]]),
                 pair=batch([[0, 0], [1, 0], [0, 1], [2, 2], [0, 0]], np.int32),
                 pair_valid=batch([1, 1, 1, 1, 1], bool), smoothing_length=np.float32(1.25),
                 viscosity=np.float32(.375), body_acceleration=batch([.25, -.5, -2]), slip=slip)
    index = np.arange(nenv)
    frame['wall_id'][1::2] = [0, 1, 0]
    frame['wall_vel'][:, 0, 1] += index / 256
    frame['body_acceleration'][:, 1] += index / 512
    frame['pressure'][:, 1] += index / 128
    frame['pair'][1::3, 4] = [2, 1]
    frame['pair_valid'][2::4, 0] = False
    frame['pair'][2::4, 0] = [-99, 123]
    return frame


def _kernel_reference(frame):
    expected = sph_ghost_wall(**frame)
    rho, pressure, velocity, *forces = expected
    scales = [abs(value) for value in expected[:3]] + [np.zeros_like(value, np.float64) for value in forces]
    enabled = np.zeros_like(frame['pair_valid'])
    radius = frame['smoothing_length']
    threshold_points = 0
    for env, slot in zip(*np.nonzero(frame['pair_valid']), strict=True):
        particle, sample = frame['pair'][env, slot]
        fluid, boundary = (env, particle), (env, sample)
        if not frame['valid'][fluid] or not frame['boundary_valid'][boundary]:
            continue
        delta = frame['pos'][fluid] - frame['boundary_pos'][boundary]
        squared = np.sum(delta * delta)
        threshold_points += int(abs(squared - radius**2) < 16 * np.finfo(np.float32).eps * (radius**2 + 1))
        shape = 1 - squared / (radius * radius)
        if shape <= 0 or shape**3 == 0:
            continue
        enabled[env, slot] = True
        mass, density = frame['mass'][fluid], frame['density'][fluid]
        sample_mass = frame['boundary_mass'][boundary]
        terms = frame['pressure'][fluid] / density**2 + pressure[boundary] / rho[boundary]**2
        gradient = -6 * np.float32(315 / (64 * np.pi)) / radius**5 * shape**2 * delta
        push = -mass * sample_mass * terms * gradient
        laplacian = np.float32(45 / np.pi) / radius**6 * (radius - np.sqrt(squared))
        drag = frame['viscosity'] * ((mass / density) * (sample_mass / rho[boundary])) * laplacian
        viscous = drag * (velocity[boundary] - frame['vel'][fluid])
        owner = env, frame['wall_id'][boundary]
        arm = frame['boundary_pos'][boundary] - frame['wall_center'][owner]
        scales[3][fluid] += abs(push)
        scales[4][fluid] += abs(viscous)
        scales[5][owner] += abs(push) + abs(viscous)
        scales[6][owner] += abs(np.cross(arm, push + viscous))
    assert threshold_points <= .01 * enabled.size
    return (*expected, rho > 0, enabled), scales


def _kernel_check(actual, expected, scales):
    from neuron_sim.sph.boundary.sph_ghost_wall import kernel as wall

    for name, value, target, scale in zip(wall.BINDING.writes[:7], actual[:7], expected[:7], scales, strict=True):
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        assert np.isfinite(value).all()
        error = abs(value.astype(np.float64) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale.astype(np.float64) + 1))
        assert ratio.max() <= 1, name
        np.testing.assert_array_equal(value[scale == 0], target[scale == 0])
    for flag, target in zip(actual[7:], expected[7:], strict=True):
        np.testing.assert_array_equal(flag, target.astype(np.int32), strict=True)


def _leaf(frame):
    from neuron_sim.sph.boundary.sph_ghost_wall import kernel as wall

    return wall.build(count=frame['pos'].shape[1], samples=frame['boundary_pos'].shape[1],
                      walls=frame['wall_center'].shape[1], pairs=frame['pair'].shape[1], slip=frame['slip'])


def _execute(launch, leaf, frame):
    nenv = len(frame['pos'])
    data = SimpleNamespace(nenv=nenv, **frame)
    for name in ('viscosity', 'smoothing_length'):
        setattr(data, name, np.full(nenv, frame[name]))
    data.body_acceleration = np.broadcast_to(data.body_acceleration, (nenv, 3))
    batches = [launch(leaf, args) for args in leaf.batches(data)]
    results = []
    for parts in zip(*batches, strict=True):
        array = np.concatenate(parts)[:nenv, 0]
        results.append(array[..., 0] if array.shape[-1] == 1 else array)
    return results


@pytest.mark.parametrize('slip,nenv', [('slip', 1), ('no_slip', 7), ('slip', 129)])
def test_kernel_shared_walls(launch, slip, nenv):
    frame = _frame(nenv, slip)
    _kernel_check(_execute(launch, _leaf(frame), frame), *_kernel_reference(frame))


def test_single_moving_wall(launch):
    frame = _frame(1, 'no_slip')
    for name in ('pos', 'vel', 'mass', 'density', 'pressure', 'valid', 'boundary_pos', 'boundary_normal',
                 'boundary_mass', 'boundary_valid', 'wall_id', 'wall_center', 'wall_vel', 'wall_omega',
                 'pair', 'pair_valid'):
        frame[name] = frame[name][:, :1]
    frame['wall_id'].fill(0)
    frame['smoothing_length'] = np.float32(1.)
    actual = _execute(launch, _leaf(frame), frame)
    _kernel_check(actual, *_kernel_reference(frame))
    np.testing.assert_array_equal(actual[5], -(actual[3] + actual[4]))


def test_single_neighbor_tangent(launch):
    frame = _frame(32, 'slip')
    rng = np.random.default_rng(128)
    frame['pos'] += rng.uniform(-.05, .05, frame['pos'].shape)
    frame['pair_valid'][:, [0, 1, 2, 4]] = False
    frame['wall_vel'].fill(0)
    frame['wall_omega'].fill(0)
    actual = _execute(launch, _leaf(frame), frame)
    _kernel_check(actual, *_kernel_reference(frame))
    np.testing.assert_array_equal(actual[4][:, 2, 2], 0)


@pytest.mark.parametrize('mode', ['empty', 'outside', 'invalid', 'coincident', 'hydrostatic'])
def test_support(launch, mode):
    frame = _frame(7, 'slip')
    if mode == 'empty':
        frame['pair_valid'].fill(False)
        frame['pair'].fill(-100)
        frame['wall_id'].fill(-1)
    elif mode == 'outside':
        frame['pos'][:, :2, 2] += 2
    elif mode == 'invalid':
        frame['valid'][:, 0] = False
        frame['boundary_valid'][:, 2] = False
        for name in ('pos', 'density', 'vel', 'mass', 'pressure'):
            frame[name][:, 0] = np.nan
        for name in ('boundary_pos', 'boundary_normal', 'boundary_mass'):
            frame[name][:, 2] = np.nan
    elif mode == 'coincident':
        frame['pos'][:, 2] = frame['boundary_pos'][:, 2]
        frame['smoothing_length'] = np.float32(.875)
    else:
        frame['body_acceleration'] = np.array([0, 0, -3], np.float32)
        frame['pressure'][:] = 10 - 3 * frame['density'] * frame['pos'][..., 2]
        frame['viscosity'] = np.float32(0)
    actual = _execute(launch, _leaf(frame), frame)
    _kernel_check(actual, *_kernel_reference(frame))
    if mode == 'hydrostatic':
        np.testing.assert_allclose(actual[1], 10., atol=0, rtol=16 * np.finfo(np.float32).eps)


@pytest.mark.simulator
def test_frame_change(launch, monkeypatch):
    from neuron_sim.sph.boundary.sph_ghost_wall import kernel as wall

    frame = _frame(1, 'no_slip')
    leaf = _leaf(frame)
    previous = _execute(launch, leaf, frame)
    _kernel_check(previous, *_kernel_reference(frame))
    frame['wall_vel'] += [.75, -2, 1]
    frame['pair'][0, 1] = [2, 0]
    frame['pair_valid'][0, 3] = False
    current = _execute(launch, leaf, frame)
    expected, scales = _kernel_reference(frame)
    _kernel_check(current, expected, scales)
    assert previous[7][0, 2] and not current[7][0, 2]
    forces = wall._forces

    def stale(cx, fluids, samples, owners, ghost, *args):
        old = []
        for tile, value in zip(ghost, previous[:3], strict=True):
            saved = cx.temp(*tile.shape)
            for (row, col), component in np.ndenumerate(value.reshape(tile.shape)):
                cell = saved.rows(row, 1).cols(col)
                cx.issue('fill', cell, cell, float(component))
            old.append(saved)
        return forces(cx, fluids, samples, owners, old, *args)

    monkeypatch.setattr(wall, '_forces', stale)
    broken = _execute(launch, _leaf(frame), frame)
    for value, fresh in zip(broken[:3], current[:3], strict=True):
        np.testing.assert_array_equal(value, fresh)
    with pytest.raises(AssertionError, match='pressure_force'):
        _kernel_check(broken, expected, scales)


@pytest.mark.simulator
def test_nki_zero_slots():
    from neuron_sim.sph.boundary.sph_ghost_wall import kernel as wall

    frame = _frame(7, 'slip')
    for name in ('pair', 'pair_valid'):
        frame[name] = frame[name][:, :0]
    actual = wall.run(**frame)
    for value, target in zip(actual, _kernel_reference(frame)[0], strict=True):
        np.testing.assert_array_equal(value, target, strict=True)
