"""Analytic tetrahedra and a one-degree-of-freedom gas piston, then the kernel against the reference.

The kernel cases exercise the entire gas/particle commit in both NKI execution levels.
"""

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_gas_cavity.reference import pbd_gas_cavity
from neuron_sim.pbd.shape.pbd_gas_cavity.reference import pbd_gas_cavity as reference
from tests.support import compiled
from tests.support.chip_probe import resources

FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1, pair=False):
    points = [[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1]]
    faces = FACES.copy()
    if pair:
        points.append([0, 0, -2])
        faces = np.vstack((faces, np.array([0, 2, 1, 4])[FACES]))
    position = np.tile(np.array(points, dtype), (count, 1, 1))
    shape = (count, 2 if pair else 1)
    return dict(timestep=dtype(.25), position=position, velocity=np.zeros_like(position),
                acceleration=np.zeros_like(position), inv_mass=np.ones(position.shape[:2], dtype),
                valid=np.ones(position.shape[:2], bool), triangles=faces, face_cavity=np.repeat(np.arange(shape[1]), 4),
                internal_energy=np.full(shape, 6, dtype), gas_mass=np.full(shape, 2, dtype),
                specific_heat=np.full(shape, 3, dtype), gamma=np.full(shape, 1.5, dtype),
                external_pressure=np.ones(shape, dtype), cavity_valid=np.ones(shape, bool),
                endpoints=np.array([[0, 3]]), rest_length=np.ones((count, 1), dtype),
                compliance=np.full((count, 1), .125, dtype), constraint_valid=np.ones((count, 1), bool), iterations=0)


def _reference_check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.broadcast_to(np.asarray(expected, float), actual.shape)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.max(ratio) <= 1, np.max(ratio)


def _volume(points):
    return np.linalg.det(points[:, 1:].astype(float) - points[:, :1]) / 6


@pytest.mark.parametrize('ambient', [0, 3, 4])
def test_closed_load(dtype, ambient):
    data = _case(dtype)
    data['external_pressure'][:] = ambient
    data['position'] += [7, -3, 2]
    data['inv_mass'][:] = [0, .5, 1, 2]
    initial = data['position'].astype(float)
    result = pbd_gas_cavity(**data)
    gradient = np.array([[-1/3, -.5, -1], [1/3, 0, 0], [0, .5, 0], [0, 0, 1]])
    force = (3 - ambient) * gradient
    _reference_check(result.volume, _volume(initial)[:, None], dtype)
    _reference_check(result.pressure, 3, dtype)
    _reference_check(result.node_force, force, dtype)
    _reference_check(result.node_force.sum(axis=1), 0, dtype)
    speed = .25 * data['inv_mass'][..., None] * force
    final = initial + .25 * speed
    _reference_check(result.position, final, dtype)
    _reference_check(result.velocity, speed, dtype)
    volume = _volume(final)[:, None]
    _reference_check(result.next_volume, volume, dtype)
    _reference_check(result.boundary_work, 3 * (volume - 1), dtype)
    np.testing.assert_array_equal(result.position[:, 0], initial[:, 0])
    if ambient == 3:
        np.testing.assert_array_equal(result.position, initial)
        np.testing.assert_array_equal(result.velocity, 0)
        np.testing.assert_array_equal(result.boundary_work, 0)


@pytest.mark.parametrize('ambient', [1, 5])
@pytest.mark.parametrize('compliance', [0, .125])
def test_projected_work(dtype, ambient, compliance):
    data = _case(dtype)
    data['inv_mass'][:] = [0, 0, 0, 2]
    data['external_pressure'][:] = ambient
    data['compliance'][:] = compliance
    data['iterations'] = 4
    result = pbd_gas_cavity(**data)
    free = (3 - ambient) / 8
    multiplier = -free / (2 + 16 * compliance)
    change = free + 2 * multiplier
    _reference_check(result.predicted_position[:, 3, 2], 1 + free, dtype)
    _reference_check(result.multiplier, multiplier, dtype)
    _reference_check(result.position[:, 3, 2], 1 + change, dtype)
    _reference_check(result.velocity[:, 3, 2], change * 4, dtype)
    _reference_check(result.boundary_work, 3 * change, dtype)
    _reference_check(result.next_internal_energy, 6 - 3 * change, dtype)
    _reference_check(result.next_temperature, 1 - .5 * change, dtype)
    _reference_check(result.next_pressure, (3 - 1.5 * change) / (1 + change), dtype)
    np.testing.assert_array_equal(result.position[:, :3], data['position'][:, :3])
    np.testing.assert_array_equal(result.velocity[:, :3], 0)


def test_reference_shared_wall(dtype):
    data = _case(dtype, pair=True)
    data['inv_mass'][:] = [1, 0, 0, 0, 0]
    data['internal_energy'][:] = [6, 8]
    data['external_pressure'][:] = [1, 3]
    data['triangles'] = data['triangles'].reshape(2, 4, 3).transpose(1, 0, 2).reshape(-1, 3)
    data['face_cavity'] = np.tile([0, 1], 4)
    result = pbd_gas_cavity(**data)
    _reference_check(result.volume, [1, 2], dtype)
    _reference_check(result.pressure, [3, 2], dtype)
    _reference_check(result.node_force, [[0, 0, -3], [0, 0, 0], [0, 0, 0], [0, 0, 2], [0, 0, 1]], dtype)
    _reference_check(result.position[:, 0], [0, 0, -3/16], dtype)
    _reference_check(result.next_volume, [1 + 3/16, 2 - 3/16], dtype)
    _reference_check(result.boundary_work, [9/16, -6/16], dtype)
    _reference_check(result.next_internal_energy, [6 - 9/16, 8 + 6/16], dtype)


def test_reference_invalid_isolation(dtype):
    data = _case(dtype, 5, pair=True)
    data['position'][:2, 3, 2] = [0, -1]
    data['valid'][2, 3] = False
    data['position'][2, 3] = np.nan
    data['cavity_valid'][3, 0] = False
    data['external_pressure'][:4, 0] = np.nan
    data['inv_mass'][:] = [0, 0, 0, 1, 1]
    data['velocity'][4, 3, 2] = -6
    with np.errstate(all='raise'):
        result = pbd_gas_cavity(**data)
    np.testing.assert_array_equal(result.cavity_valid, np.tile([False, True], (5, 1)))
    np.testing.assert_array_equal(result.volume[:, 0], [0, -1, 0, 0, 1])
    np.testing.assert_array_equal(result.pressure[:, 0], [0, 0, 0, 0, 3])
    np.testing.assert_array_equal(result.next_volume[:, 0], [0, -1, 0, 0, -.375])
    np.testing.assert_array_equal(result.node_force[:4, 3], 0)
    np.testing.assert_array_equal(result.boundary_work[:, 0], 0)
    np.testing.assert_array_equal(result.next_internal_energy[:, 0], 6)
    np.testing.assert_array_equal(result.next_pressure[:, 0], 0)
    np.testing.assert_array_equal(result.position[2, 3], 0)
    _reference_check(result.node_force[:, 0, 2], [.5, .5, .5, .5, -1.5], dtype)
    _reference_check(result.next_volume[:, 1], 2 + 1/32, dtype)
    _reference_check(result.boundary_work[:, 1], 1.5/32, dtype)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_piston_feedback(dtype, count):
    data = _case(dtype, count)
    index = np.arange(count)
    data['inv_mass'][:] = [0, 0, 0, 1]
    data['internal_energy'][:, 0] = 4 + index / 64
    data['gamma'][:, 0] = 1.25 + (index % 5) / 16
    data['external_pressure'][:, 0] = 1.5 + (index % 7) / 16
    data['acceleration'][:, 3, 2] = (index % 3 - 1) / 8
    data['constraint_valid'][:, 0] = index % 4 != 1
    data['iterations'] = 3
    height = np.ones(count, dtype)
    speed = np.zeros(count, dtype)
    energy = data['internal_energy'][:, 0].copy()
    for _ in range(5):
        before = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
        result = pbd_gas_cavity(**data)
        for key, value in before.items():
            np.testing.assert_array_equal(data[key], value)
        volume = (6 * height) / 6
        pressure = (data['gamma'][:, 0] - 1) * energy / volume
        load = pressure - data['external_pressure'][:, 0]
        free = height + .25 * (speed + .25 * (load + data['acceleration'][:, 3, 2]))
        final = free.copy()
        multiplier = np.zeros(count, dtype)
        for _ in range(3):
            delta = np.where(index % 4 != 1, (1 - final - 2 * multiplier) / 3, 0)
            multiplier += delta
            final += delta
        speed = 4 * (final - height)
        height = final
        next_volume = 6 * height / 6
        work = pressure * (next_volume - volume)
        energy = energy - work
        _reference_check(result.volume[:, 0], volume, dtype)
        _reference_check(result.pressure[:, 0], pressure, dtype)
        _reference_check(result.predicted_position[:, 3, 2], free, dtype)
        _reference_check(result.multiplier[:, 0], multiplier, dtype)
        _reference_check(result.position[:, 3, 2], height, dtype)
        _reference_check(result.velocity[:, 3, 2], speed, dtype)
        _reference_check(result.next_volume[:, 0], next_volume, dtype)
        _reference_check(result.boundary_work[:, 0], work, dtype)
        _reference_check(result.next_internal_energy[:, 0], energy, dtype)
        _reference_check(result.next_temperature[:, 0], energy / 6, dtype)
        _reference_check(result.next_pressure[:, 0], (data['gamma'][:, 0] - 1) * energy / next_volume, dtype)
        np.testing.assert_array_equal(result.cavity_valid, True)
        data.update(position=result.position, velocity=result.velocity, internal_energy=result.next_internal_energy)


def test_fixed_pyramid(dtype):
    data = _case(dtype, pair=True)
    data['position'][:] = [[-1, -2, 0], [1, -2, 0], [1, 2, 0], [-1, 2, 0], [0, 0, 3]]
    data['inv_mass'][:] = 0
    data['velocity'][:] = 2
    data['iterations'] = 2
    data['triangles'] = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    data['face_cavity'] = np.zeros(6, int)
    data.update(internal_energy=np.array([[32]], dtype), gamma=np.array([[1.5]], dtype),
                external_pressure=np.array([[.5]], dtype), cavity_valid=np.ones((1, 1), bool),
                gas_mass=np.array([[4]], dtype), specific_heat=np.array([[2]], dtype))
    result = pbd_gas_cavity(**data)
    _reference_check(result.volume, 8, dtype)
    _reference_check(result.pressure, 2, dtype)
    _reference_check(result.node_force[:, 4], [0, 0, 4], dtype)
    _reference_check(result.node_force.sum(axis=1), 0, dtype)
    np.testing.assert_array_equal(result.position, data['position'])
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.multiplier, 0)
    np.testing.assert_array_equal(result.boundary_work, 0)
    np.testing.assert_array_equal(result.next_internal_energy, data['internal_energy'])
    np.testing.assert_array_equal(result.next_temperature, 4)


def test_excessive_expansion(dtype):
    data = _case(dtype)
    data['inv_mass'][:] = [0, 0, 0, 1]
    data['velocity'][:, 3, 2] = 10
    with pytest.raises(ValueError, match='reduce timestep'):
        pbd_gas_cavity(**data)


def test_open_shell(dtype):
    data = _case(dtype)
    data['triangles'] = FACES[:-1]
    data['face_cavity'] = data['face_cavity'][:-1]
    with pytest.raises(ValueError, match='open'):
        pbd_gas_cavity(**data)


def _kernel_check(data, actual, expected):
    assert actual._fields == expected._fields
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.dtype == bool:
            np.testing.assert_array_equal(result, target, strict=True)
            continue
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite], strict=True)
        ref = target[finite].astype(np.float64)
        ratio = abs(result[finite] - ref) / (16 * np.finfo(np.float32).eps * (1 + abs(ref)))
        worst = ratio.max(initial=0)
        assert worst <= 1, (name, worst)
    fixed = ~data['valid'] | (data['inv_mass'] == 0)
    for result, target in zip(actual[:3], expected[:3], strict=True):
        assert result[fixed].tobytes() == target[fixed].tobytes()
    inactive = ~expected.cavity_valid
    for result, target in zip(actual[8:12], expected[8:12], strict=True):
        assert result[inactive].tobytes() == target[inactive].tobytes()
    silent = expected.multiplier == 0
    assert actual.multiplier[silent].tobytes() == expected.multiplier[silent].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory, monkeypatch):
    from nki import _config
    from neuron_sim.pbd.shape.pbd_gas_cavity import kernel as gas
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compile_trn2 = compiled.namespace()['compile_trn2']

    def run(data, expected=None, kernel=None):
        model, packed = gas.prepare(**data)
        if kernel is None:
            kernel = gas.build(model)
        assert 0 < kernel.sbuf_peak <= CAPACITY
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'nki':
                with simulator_only():
                    tiles = kernel.simulate_batch(*args)
            else:
                folder = tmp_path_factory.mktemp('gas')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    _, tiles = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                stats = resources(folder)
                assert stats['neff_bytes'] > 0 and 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
                unused = 0 if model.iterations and len(model.endpoints) else 3
                assert stats['instructions']['DMA'] == len(args) + len(tiles) - unused
            assert len(tiles) == 13 and all(tile.shape[:2] == (128, 1) for tile in tiles)
            assert tiles[-1].dtype == np.int32 and np.isin(tiles[-1], [0, 1]).all()
            batches.append(tiles)
        assert len(batches) == (packed.nenv + 127) // 128
        result = gas.unpack(model, packed, batches)
        _kernel_check(data, result, reference(**data) if expected is None else expected)
        return result, kernel

    return run


def test_equilibrium(execute):
    data = _case(np.float32)
    data['position'] += [7, -3, 2]
    data['external_pressure'][:] = 3
    data['endpoints'] = np.empty((0, 2), int)
    for name in ('rest_length', 'compliance', 'constraint_valid'):
        data[name] = data[name][:, :0]
    result, _ = execute(data)
    np.testing.assert_array_equal(result.position, data['position'])
    for field in (result.node_force, result.velocity, result.boundary_work):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('ambient', [1, 5], ids=['expansion', 'compression'])
def test_projection(execute, ambient):
    data = _case(np.float32, 7)
    data['inv_mass'][:] = [0, 0, 0, 2]
    data['external_pressure'][:] = ambient
    data['iterations'] = 3
    data['compliance'][0] = 0
    data['constraint_valid'][1::3] = False
    data['rest_length'][1::3] = np.nan
    result, _ = execute(data)
    assert result.boundary_work[0, 0] == 0
    assert result.boundary_work[2, 0] * (3 - ambient) > 0
    assert result.node_force[2, 0, 2] != 0


def test_kernel_shared_wall(execute):
    data = _case(np.float32, 7, pair=True)
    data['triangles'] = data['triangles'].reshape(2, 4, 3).transpose(1, 0, 2).reshape(-1, 3)
    data['face_cavity'] = np.tile([0, 1], 4)
    data['internal_energy'][:] = [6, 8]
    data['external_pressure'][:] = [1, 3]
    data['inv_mass'][:] = [1, 0, 0, 0, 0]
    data['inv_mass'][1:, 3:] = [.5, 1]
    data['iterations'] = 2
    data['endpoints'] = np.array([[0, 3], [4, 0], [1, 2]])
    data['rest_length'] = np.tile(np.array([1, 2, 3], np.float32), (7, 1))
    data['compliance'] = np.full((7, 3), .125, np.float32)
    data['constraint_valid'] = np.ones((7, 3), bool)
    data['velocity'][:, 0, 0] = np.arange(7) / 16
    result, _ = execute(data)
    assert result.node_force[0, 0, 2] == -3
    assert (result.multiplier[:, :2] != 0).all()


def test_kernel_invalid_isolation(execute):
    data = _case(np.float32, 7, pair=True)
    data['position'][:2, 3, 2] = [0, -1]
    data['valid'][2, 3] = False
    data['position'][2, 3] = np.nan
    data['cavity_valid'][3, 0] = False
    data['external_pressure'][:4, 0] = np.nan
    data['inv_mass'][:] = [0, 0, 0, 1, 1]
    data['velocity'][4, 3, 2] = -6
    data['position'][5, 3, 2] = np.nan
    data['position'][6, 3, 2] = -2
    result, _ = execute(data)
    assert not result.cavity_valid[:, 0].any() and result.cavity_valid[:, 1].all()
    assert result.next_volume[4, 0] < 0 < result.volume[4, 0]
    np.testing.assert_array_equal(result.node_force[:4, 3], 0)


def test_tail_feedback(execute):
    data = _case(np.float32, 129)
    index = np.arange(129)
    data['inv_mass'][:] = [0, 0, 0, 1]
    data['internal_energy'][:, 0] = 4 + index / 64
    data['gamma'][:, 0] = 1.25 + (index % 5) / 16
    data['external_pressure'][:, 0] = 1.5 + (index % 7) / 16
    data['acceleration'][:, 3, 2] = (index % 3 - 1) / 8
    data['constraint_valid'][:, 0] = index % 4 != 1
    data['iterations'] = 3
    expected = reference(**data)
    first, kernel = execute(data, expected)
    updated = dict(data, position=expected.position, velocity=expected.velocity)
    stale = reference(**updated)
    second = reference(**dict(updated, internal_energy=expected.next_internal_energy))
    assert abs(stale.pressure - second.pressure).max() > .01
    data.update(position=first.position, velocity=first.velocity, internal_energy=first.next_internal_energy)
    actual, _ = execute(data, second, kernel)
    assert actual.pressure[-1] != actual.pressure[0]


def test_all_fixed(execute):
    data = _case(np.float32, 7)
    data['inv_mass'][:] = 0
    data['position'][:, 1, 1] = -0.
    data['velocity'][:] = 2
    data['iterations'] = 1
    data['position'][:, 3, 2] += np.arange(7) / 4
    result, _ = execute(data)
    np.testing.assert_array_equal(result.boundary_work, 0)
    np.testing.assert_array_equal(result.next_internal_energy, data['internal_energy'])


def test_pyramid(execute):
    data = _case(np.float32, 7)
    points = np.array([[-1, -2, 0], [1, -2, 0], [1, 2, 0], [-1, 2, 0], [0, 0, 3]], np.float32)
    data['position'] = np.tile(points, (7, 1, 1))
    data['position'][:, 4, 0] += np.arange(7) / 8
    data['velocity'] = np.zeros_like(data['position'])
    data['acceleration'] = np.zeros_like(data['position'])
    data['inv_mass'] = np.tile(np.array([0, .5, 1, 0, 1], np.float32), (7, 1))
    data['valid'] = np.ones((7, 5), bool)
    data['triangles'] = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    data['face_cavity'] = np.zeros(6, int)
    data['internal_energy'][:] = 32
    result, _ = execute(data)
    np.testing.assert_array_equal(result.volume, 8)
    assert (result.next_volume > result.volume).all()


def test_excess_work(execute):
    data = _case(np.float32)
    data['inv_mass'][:] = [0, 0, 0, 1]
    data['velocity'][:, 3, 2] = 10
    with pytest.raises(ValueError, match='reduce timestep'):
        reference(**data)
    with pytest.raises(ValueError, match='reduce timestep'):
        execute(data, expected=False)
