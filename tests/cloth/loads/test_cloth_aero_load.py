"""Analytic loads and an independent local-frame reference for cloth, then the float32 kernel against the reference.

The kernel cases cover float32 cloth loads, including inactive poison and ordered vertex reductions.
The compiled cases run the lowered trn2 program, not the NKI source simulator.
"""

import subprocess
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.loads.cloth_aero_load.reference import ClothAeroLoad, cloth_aero_load
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected, dtype):
    tolerance = 32 * np.finfo(dtype).eps
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize('wind, motion, expected', [
    ([0, 0, 0], [0, 0, 0], [0, 0, 0]),
    ([0, 0, 0], [0, 0, 2], [0, 0, -24]),
    ([1, -3, 5], [1, -3, 5], [0, 0, 0]),
    ([0, 0, 2], [0, 0, 0], [0, 0, 24]),
    ([0, 0, -2], [0, 0, 0], [0, 0, -24]),
    ([3, 4, 0], [0, 0, 0], [22.5, 30, 0]),
    ([4, 2, 1], [1, -2, 3], [22.5, 30, -24]),
], ids=['still', 'still_air', 'comoving', 'front', 'back', 'tangent', 'mixed'])
@pytest.mark.parametrize('reverse', [False, True])
def test_planar_load(dtype, wind, motion, expected, reverse):
    position = np.array([[[1, 1, 2], [4, 1, 2], [1, 3, 2]]], dtype=dtype)
    faces = np.array([[0, 2, 1] if reverse else [0, 1, 2]])
    velocity = np.full_like(position, motion)
    result = cloth_aero_load(position, velocity, faces, wind, 2, 2, 0.5)
    assert result.valid.item() and result.area.item() == 3
    np.testing.assert_array_equal(result.normal[0, 0], [0, 0, -1 if reverse else 1])
    np.testing.assert_array_equal(result.relative_wind[0, 0], np.subtract(wind, motion))
    np.testing.assert_array_equal(result.face_force[0, 0], expected)
    np.testing.assert_array_equal(result.node_force, np.full_like(position, np.divide(expected, 3)))


def _reference(points, velocities, wind, density, pressure, friction):
    first, second, third = points
    base = third - second
    length = np.linalg.norm(base)
    axis = base / length
    side = first - second
    altitude = side - (side @ axis) * axis
    height = np.linalg.norm(altitude)
    transverse = altitude / height
    normal = np.cross(axis, transverse)
    area = length * height / 2
    air = wind - sum(velocities) / 3
    along, across = air @ axis, air @ transverse
    shear = friction * np.hypot(along, across) * (along * axis + across * transverse)
    incidence = air @ normal
    thrust = pressure * np.copysign(incidence**2, incidence) * normal
    return area, normal, air, (thrust + shear) * area * density / 2


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reference_moving_mesh(dtype, nenv):
    rng = np.random.default_rng(604)
    faces = np.array([[2, 0, 1], [3, 2, 1], [4, 0, 2], [1, 4, 3]])
    rest = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1], [-1, 0, 1], [3, 4, 5]]
    position = (rest + rng.uniform(-0.25, 0.25, (nenv, 6, 3))).astype(dtype)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    wind = rng.uniform(-1, 1, (nenv, 3)).astype(dtype)
    density = rng.uniform(0.5, 1.5, (nenv, 1)).astype(dtype)
    pressure = np.array([1.2, 0, 0.7, 1], dtype=dtype)
    friction = np.array([0.1, 0.4, 0, 0.3], dtype=dtype)
    active = np.arange(nenv)[:, None] % 5 != np.arange(4) + 1
    result = cloth_aero_load(position, velocity, faces, wind, density, pressure, friction, active)
    assert result.valid.dtype == np.bool_
    np.testing.assert_array_equal(result.valid, active)
    assert result.area.shape == active.shape
    assert result.normal.shape == result.relative_wind.shape == result.face_force.shape == (*active.shape, 3)
    assert result.node_force.shape == position.shape
    assert all(field.dtype == dtype for field in result[:-1])
    origin = np.array([0.5, -0.25, 1.25])
    for env in range(nenv):
        points = position[env].astype(float)
        nodes = np.zeros_like(points)
        total = np.zeros(3)
        moment = np.zeros(3)
        for index, corners in enumerate(faces):
            if not active[env, index]:
                for field in result[:-2]:
                    np.testing.assert_array_equal(field[env, index], 0)
                continue
            expected = _reference(points[corners], velocity[env, corners].astype(float),
                                  wind[env].astype(float), float(density[env, 0]),
                                  float(pressure[index]), float(friction[index]))
            for field, value in zip(result[:-2], expected, strict=True):
                _close(field[env, index], value, dtype)
            force = expected[-1]
            nodes[corners] += force / 3
            total += force
            moment += np.cross(points[corners].mean(axis=0) - origin, force)
        actual = result.node_force[env].astype(float)
        _close(actual, nodes, dtype)
        _close(actual.sum(axis=0), total, dtype)
        _close(np.cross(points - origin, actual).sum(axis=0), moment, dtype)


def test_current_geometry(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0]]], dtype=dtype)
    for corner, normal, force in [([0, 1, 0], [0, 0, 1], [0, 0, 4]),
                                  ([0, 0, 3], [0, -1, 0], [0, -27, 0]),
                                  ([0, 0, -2], [0, 1, 0], [0, -18, 0])]:
        position[0, 2] = corner
        result = cloth_aero_load(position, np.zeros_like(position), np.array([[0, 1, 2]]),
                                 [1, -3, 2], 2, 1, 0)
        np.testing.assert_array_equal(result.normal[0, 0], normal)
        np.testing.assert_array_equal(result.face_force[0, 0], force)


def test_collapsed_and_inactive(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0], [3, 0, 0], [np.nan]*3]], dtype=dtype)
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 4, 2], [2, 2, 2], [2, 1, 0]])
    wind = np.array([[[0, 0, 3], [0, 1, 2], [np.nan]*3, [1, 2, 3], [0, 0, -1]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = cloth_aero_load(position, np.zeros_like(position), faces, wind, 2,
                                 [1, 1, np.nan, 1, 3], 1, [True, True, False, True, True])
    np.testing.assert_array_equal(result.valid, [[True, False, False, False, True]])
    for field in result[:-2]:
        np.testing.assert_array_equal(field[0, 1:4], 0)
    np.testing.assert_array_equal(result.face_force[0, [0, 4]], [[0, 0, 9], [0, 0, -3]])
    np.testing.assert_array_equal(result.node_force[0], [[0, 0, 2]] * 3 + [[0, 0, 0]] * 2)


FACES = np.array([[0, 1, 2], [0, 2, 1], [2, 1, 3], [4, 0, 2], [1, 1, 2], [0, 5, 3]])
INPUTS = ('position', 'velocity', 'wind', 'density', 'normal_coeff', 'tangent_coeff', 'active')
PLANAR = [([0, 0, 0], [0, 0, 0]), ([0, 0, 2], [0, 0, 24]), ([0, 0, -2], [0, 0, -24]),
          ([3, 4, 0], [22.5, 30, 0]), ([3, 4, -2], [22.5, 30, -24])]


def mesh(nenv):
    rng = np.random.default_rng(104)
    rest = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1], [-1, 0, 1], [0, 0, 0], [1, 2, 3]]
    position = (rest + rng.uniform(-0.25, 0.25, (nenv, len(rest), 3))).astype(np.float32)
    position[:, 5] = np.nan
    velocity = rng.uniform(-1, 1, position.shape).astype(np.float32)
    velocity[:, 5] = np.inf
    shape = (nenv, len(FACES))
    wind = rng.uniform(-1, 1, (*shape, 3)).astype(np.float32)
    active = rng.random(shape) > 0.2
    active[:, [0, 1, 4]] = True
    active[:, 5] = False
    wind[:, 4:] = np.nan
    density, normal_coeff, tangent_coeff = rng.uniform(0.1, 1.5, (3, *shape)).astype(np.float32)
    for field in (wind, density, normal_coeff, tangent_coeff):
        field[:, 1] = field[:, 0]
        field[:, 4:] = np.nan
    normal_coeff[:, 2] = 0
    tangent_coeff[:, 3] = 0
    return SimpleNamespace(nenv=nenv, position=position, velocity=velocity, wind=wind, density=density,
                           normal_coeff=normal_coeff, tangent_coeff=tangent_coeff, active=active)


def planar():
    data = mesh(len(PLANAR))
    data.position[:, :3] = [[1, 1, 2], [4, 1, 2], [1, 3, 2]]
    data.velocity[:, :3] = [1, -2, 3]
    data.active[:, 2:] = False
    for index, (relative, _) in enumerate(PLANAR):
        data.wind[index, :2] = np.add(relative, [1, -2, 3])
    data.density[:, :2] = data.normal_coeff[:, :2] = 2
    data.tangent_coeff[:, :2] = 0.5
    return data


def _compare(actual, target, name):
    assert actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    np.testing.assert_array_equal(actual[target == 0], target[target == 0], strict=True)
    ratio = np.zeros_like(target, dtype=np.float64)
    reference = target[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - reference) / (1 + np.abs(reference))
    location = np.unravel_index(ratio.argmax(), ratio.shape)
    report = f'nenv={len(target)} {name} ratio={ratio.max():.12g} env={location[0]} row={location[1]}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, report


def check_planar(result, index):
    relative, force = PLANAR[index]
    np.testing.assert_array_equal(result.valid[index], [1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.relative_wind[index, :2], [relative, relative])
    faces = np.tile(np.asarray(force, np.float32), (1, 2, 1))
    nodes = np.tile(np.asarray(force, np.float32) * 2 / 3, (1, 3, 1))
    _compare(result.face_force[index:index + 1, :2], faces, f'planar[{index}] face_force')
    _compare(result.node_force[index:index + 1, :3], nodes, f'planar[{index}] node_force')


def check(program, data, batches, faces=FACES):
    from neuron_sim.runtime.conv import CAPACITY

    assert len(batches) == (data.nenv + 128 * program.G - 1) // (128 * program.G)
    assert 0 < program.sbuf_peak <= CAPACITY
    assert program.reads == INPUTS and program.writes == ClothAeroLoad._fields
    with np.errstate(invalid='ignore'):
        expected = cloth_aero_load(data.position, data.velocity, faces, data.wind, data.density,
                                   data.normal_coeff, data.tangent_coeff, data.active)
    values = []
    for name, target, tiles in zip(program.writes, expected, zip(*batches, strict=True), strict=True):
        width = 1 if target.ndim == 2 else 3
        for tile in tiles:
            assert tile.shape == (128, program.G, target.shape[1], width)
            assert tile.dtype == (np.int32 if name == 'valid' else np.float32)
        actual = np.concatenate(tiles).reshape(-1, *target.shape[1:])[:data.nenv]
        values.append(actual)
        if name == 'valid':
            np.testing.assert_array_equal(actual, target.astype(np.int32), strict=True)
            continue
        _compare(actual, target, name)
    return ClothAeroLoad(*values)


def simulate(program, data, faces=FACES):
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        batches = [program.simulate_batch(*args) for args in program.batches(data)]
    return check(program, data, batches, faces)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129, 257])
def test_kernel_moving_mesh(nenv):
    from neuron_sim.cloth.loads.cloth_aero_load.kernel import build

    data = mesh(nenv)
    result = simulate(build(FACES, 7, G=2 if nenv == 257 else 1), data)
    np.testing.assert_array_equal(result.normal[:, 0], -result.normal[:, 1])
    np.testing.assert_array_equal(result.valid[:, 4:], 0)
    np.testing.assert_array_equal(result.node_force[:, 5:], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('index', range(len(PLANAR)))
def test_kernel_planar(index):
    from neuron_sim.cloth.loads.cloth_aero_load.kernel import build

    check_planar(simulate(build(FACES, 7), planar()), index)


def change(data, field, env=-1):
    if field == 'position':
        data.position[env, 2] = data.position[env, 0]
    elif field == 'velocity':
        data.velocity[env, 1] += [1, -1, 2]
    elif field == 'wind':
        data.wind[env, 0] += [1, -1, 2]
    elif field == 'active':
        data.active[env, 0] = False
    else:
        getattr(data, field)[env, 0] = 0


@pytest.mark.simulator
@pytest.mark.parametrize('field', INPUTS)
def test_kernel_runtime_change(field):
    from neuron_sim.cloth.loads.cloth_aero_load.kernel import build

    data = mesh(129)
    program = build(FACES, 7)
    before = simulate(program, data)
    change(data, field)
    after = simulate(program, data)
    for original, updated in zip(before, after, strict=True):
        np.testing.assert_array_equal(original[:-1], updated[:-1])
    assert np.any(before.face_force[-1, 0] != after.face_force[-1, 0])
    assert np.any(before.node_force[-1] != after.node_force[-1])


def nonfinite():
    data = mesh(7)
    data.wind[2, 0, 1] = np.nan
    data.density[4, 1] = np.inf
    data.position[5, :3] = [[0, 0, 0], [1, 2, 3], [2, 4, 6]]
    data.active[6] = False
    return data


@pytest.mark.simulator
def test_kernel_nonfinite_isolation():
    from neuron_sim.cloth.loads.cloth_aero_load.kernel import build

    result = simulate(build(FACES, 7), nonfinite())
    np.testing.assert_array_equal(np.isfinite(result.node_force).all(axis=(1, 2)), [1, 1, 0, 1, 0, 1, 1])


@pytest.mark.simulator
def test_other_connectivity():
    from neuron_sim.cloth.loads.cloth_aero_load.kernel import build

    faces = np.array([[3, 4, 2], [2, 0, 4], [2, 3, 0], [0, 4, 1], [4, 4, 4], [5, 3, 2]])
    simulate(build(faces, 7), mesh(7), faces)


@pytest.mark.simulator
@pytest.mark.parametrize('vertex', [-1, 7])
def test_invalid_index(vertex):
    from neuron_sim.cloth.loads.cloth_aero_load.kernel import build

    with pytest.raises(IndexError):
        build([[0, 1, vertex]], 7)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.cloth.loads.cloth_aero_load.kernel import build

    tools = compiled_support.namespace()
    compile_trn2 = tools['compile_trn2']
    program = build(FACES, 7)
    folder = tmp_path_factory.mktemp('cloth')
    initial = mesh(128)
    args = next(program.batches(initial))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= program.sbuf_peak
    check(program, initial, [outputs])
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = distribution('neuronx-cc').locate_file('neuronxcc')
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    command = [root / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true',
               '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
               f'--act-root-json={tables}']
    results = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def run(data):
        batches = []
        for ports in program.batches(data):
            for name, port in zip(program.reads, ports, strict=True):
                np.save(work / f'{name}.npy', port)
            for path in results:
                path.unlink()
            launch = subprocess.run(command, cwd=work, check=True, capture_output=True, text=True, timeout=30)
            assert 'bir_sim_0 finished' in launch.stdout + launch.stderr
            batches.append(tuple(np.load(path) for path in results))
        return check(program, data, batches)

    return run


@pytest.fixture(scope='module')
def plane(compiled):
    return compiled(planar())


@pytest.mark.compiled
@pytest.mark.parametrize('index', range(len(PLANAR)))
def test_compiled_planar(plane, index):
    check_planar(plane, index)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_moving_mesh(compiled, nenv):
    result = compiled(mesh(nenv))
    np.testing.assert_array_equal(result.normal[:, 0], -result.normal[:, 1])
    np.testing.assert_array_equal(result.valid[:, 4:], 0)
    np.testing.assert_array_equal(result.node_force[:, 5:], 0)


@pytest.mark.compiled
def test_compiled_nonfinite_isolation(compiled):
    result = compiled(nonfinite())
    np.testing.assert_array_equal(np.isfinite(result.node_force).all(axis=(1, 2)), [1, 1, 0, 1, 0, 1, 1])


@pytest.fixture(scope='module')
def frames(compiled):
    data = mesh(129)
    before = compiled(data)
    for index, field in enumerate(INPUTS):
        change(data, field, 128 - index)
    after = compiled(data)
    for original, updated in zip(before, after, strict=True):
        np.testing.assert_array_equal(original[:-7], updated[:-7])
    return before, after


@pytest.mark.compiled
@pytest.mark.parametrize('index', range(len(INPUTS)), ids=INPUTS)
def test_compiled_runtime_change(frames, index):
    before, after = frames
    env = 128 - index
    assert np.any(before.face_force[env, 0] != after.face_force[env, 0])
    assert np.any(before.node_force[env] != after.node_force[env])
