"""Independent triangle quadrature and nodal dynamics checks for surface loads.

Exercise the same dynamic frames in NKI and scheduled trn2 BIR.
"""

import subprocess
from importlib.util import find_spec
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.fem.loads.fem_surface_load.reference import fem_surface_load
from neuron_sim.fem.loads.fem_surface_load.reference import fem_surface_load as numpy_ref
from tests.support import compiled
from tests.support.chip_probe import resources

_POINTS = [[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [4, 1, 0]]
_TETS = np.array([[3, 0, 2, 1], [1, 4, 2, 0]])
_BASE = np.array([[0, 1, 2]])
_FACES = np.array([[1, 3, 2], [0, 2, 1], [3, 1, 0], [4, 2, 1], [0, 4, 2], [2, 3, 0], [1, 4, 0]])
_AREAS = np.array([[1.5, 1, 3], [0, 0, 0], [0, -1, 0], [3, 2, -3], [-3, 0, 0], [-1.5, 0, 0], [0, -2, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _integral(position, maps, pressure, traction):
    points = position.astype(np.float64)
    areas = np.zeros((*pressure.shape, 3))
    nodal = np.zeros_like(points)
    total = np.zeros((len(points), 3))
    moment = np.zeros_like(total)
    for env, matrix in enumerate(maps.astype(np.float64)):
        areas[env] = abs(np.linalg.det(matrix)) * np.linalg.solve(matrix.T, _AREAS.T).T
        for slot, nodes in enumerate(_FACES):
            vector = areas[env, slot]
            load = np.linalg.norm(vector) * traction[env, slot].astype(float) - float(pressure[env, slot]) * vector
            for start, end in zip(nodes, np.roll(nodes, 1), strict=True):
                midpoint = (points[env, start] + points[env, end]) / 2
                nodal[env, start] += load / 6
                nodal[env, end] += load / 6
                total[env] += load / 3
                moment[env] += np.cross(midpoint, load / 3)
    return areas, nodal, total, moment


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_surface_quadrature(dtype, nenv):
    rng = np.random.default_rng(9009)
    maps = np.eye(3, dtype=dtype) + rng.integers(-3, 4, (nenv, 3, 3)).astype(dtype) / 16
    maps[::2, 0] *= -1
    position = np.array(_POINTS, dtype=dtype) @ maps.swapaxes(1, 2)
    position += rng.integers(-4, 5, (nenv, 1, 3)).astype(dtype) / 4
    pressure = rng.uniform(-1, 1, (nenv, len(_FACES))).astype(dtype)
    traction = rng.uniform(-1, 1, (*pressure.shape, 3)).astype(dtype)
    expected = _integral(position, maps, pressure, traction)
    result = fem_surface_load(_TETS, _FACES, position, pressure, traction)
    tol = 32 * np.finfo(dtype).eps
    for actual, reference in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, reference, atol=tol, rtol=tol)
    np.testing.assert_array_equal(result.external_force[:, 5], 0)
    pressure[-1] = 0
    traction[-1] = 0
    updated = fem_surface_load(_TETS, _FACES, position, pressure, traction)
    for before, after in zip(result[1:], updated[1:], strict=True):
        np.testing.assert_array_equal(after[:-1], before[:-1])
        np.testing.assert_array_equal(after[-1], 0)


@pytest.mark.parametrize('order', list(permutations(range(3))))
def test_winding(dtype, order):
    position = np.array([_POINTS], dtype=dtype)
    for tet in permutations(range(4)):
        result = fem_surface_load(np.array([tet]), np.array([order]), position, 2, 0)
        np.testing.assert_array_equal(result.area_vector, [[[0, 0, -3]]])
        np.testing.assert_array_equal(result.total_force, [[0, 0, 6]])
        np.testing.assert_array_equal(result.total_moment, [[6, -4, 0]])
        np.testing.assert_array_equal(result.external_force[0, :3], [[0, 0, 2]] * 3)
        np.testing.assert_array_equal(result.external_force[0, 3:], 0)


@pytest.mark.parametrize('pressure', [-2, 0, 2])
def test_follower_and_world_traction(dtype, pressure):
    original = np.array(_POINTS, dtype=dtype)
    rotated = original[:, [2, 1, 0]] * np.array([1, 2, -1], dtype=dtype)
    position = np.stack([original, rotated + 1])
    result = fem_surface_load(_TETS[:1], _BASE, position, pressure, [1, -2, 0])
    np.testing.assert_array_equal(result.total_force, [[3, -6, 3 * pressure], [6 + 6 * pressure, -12, 0]])
    np.testing.assert_array_equal(result.area_vector, [[[0, 0, -3]], [[-6, 0, 0]]])


def test_shared_face_both_orders(dtype):
    position = np.array([_POINTS], dtype=dtype)
    faces = np.array([[0, 1, 2], [2, 1, 0]])
    result = fem_surface_load(_TETS, faces, position, [2, -1], [3, 0, 0])
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_coincident_nodes_have_distinct_loads(dtype):
    position = np.array([_POINTS], dtype=dtype)
    position[0, 5] = position[0, 0]
    tets = np.array([[0, 1, 2, 3], [5, 1, 2, 4]])
    faces = np.array([[0, 1, 2], [2, 5, 1]])
    result = fem_surface_load(tets, faces, position, [2, 3], 0)
    np.testing.assert_array_equal(result.external_force[0, :, 2], [2, -1, -1, 0, 0, -3])


def test_coplanar_opposite_retains_world_traction(dtype):
    position = np.array([_POINTS], dtype=dtype)
    position[0, 3] = [1, 1, 0]
    result = fem_surface_load(_TETS[:1], _BASE, position, 2, [1, 0, 0])
    np.testing.assert_array_equal(result.area_vector, 0)
    np.testing.assert_array_equal(result.total_force, [[3, 0, 0]])


@pytest.mark.parametrize('third', [[2, 0, 0], [5, 0, 0]])
def test_zero_area_is_local(dtype, third):
    position = np.array([_POINTS, _POINTS], dtype=dtype)
    position[0, 2] = third
    with np.errstate(all='raise'):
        result = fem_surface_load(_TETS[:1], _BASE, position, 1, [1, 0, 0])
    for field in result:
        np.testing.assert_array_equal(field[0], 0)
    np.testing.assert_array_equal(result.total_force[1], [3, 0, 3])


def test_closed_uniform_pressure(dtype):
    position = np.array([_POINTS], dtype=dtype)
    result = fem_surface_load(_TETS, _FACES, position, 6, 0)
    np.testing.assert_array_equal(result.area_vector[0], _AREAS)
    np.testing.assert_array_equal(result.total_force, 0)
    np.testing.assert_array_equal(result.total_moment, 0)
    np.testing.assert_array_equal(result.external_force[0, 3], [0, 0, -6])


def test_fixed_node_keeps_load(dtype):
    position = np.array([_POINTS], dtype=dtype)
    loads = fem_surface_load(_TETS[:1], _BASE, position, 2, [1, 0, 0])
    step = fem_nodal_step(
        _TETS[:1], np.zeros((1, 1, 4, 3), dtype=dtype), True, loads.external_force, 1,
        np.arange(len(_POINTS)) == 2, position, np.zeros_like(position), 0.5,
    )
    np.testing.assert_array_equal(step.total_force[0, 2], [1, 0, 2])
    np.testing.assert_array_equal(step.position[0, 2], position[0, 2])
    np.testing.assert_array_equal(step.velocity[0, 2], 0)
    np.testing.assert_array_equal(step.velocity[0, :2], [[0.5, 0, 1]] * 2)
    np.testing.assert_array_equal(loads.total_moment, [[6, -4, -3]])


def test_empty_declarations(dtype):
    result = fem_surface_load(_TETS, _BASE[:0], np.array([_POINTS], dtype=dtype), 1, 1)
    assert result.area_vector.shape == (1, 0, 3)
    np.testing.assert_array_equal(result.external_force, np.zeros((1, 6, 3)))
    np.testing.assert_array_equal(result.total_force, 0)
    np.testing.assert_array_equal(result.total_moment, 0)


@pytest.mark.parametrize('faces', [[[0, 1, 5]], [[3, 1, 0], [1, 0, 3]]])
def test_invalid_declaration(faces):
    with pytest.raises(ValueError):
        fem_surface_load(_TETS, np.array(faces), np.array([_POINTS], dtype=float), 1, 0)


POINTS = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [4, 1, 0]], np.float32)
TETS = np.array([[3, 0, 2, 1], [1, 4, 2, 0]], np.int32)
FACES = np.array([[1, 3, 2], [0, 2, 1], [3, 1, 0], [4, 2, 1], [0, 4, 2], [2, 3, 0], [1, 4, 0]], np.int32)
LIMIT = 16 * np.finfo(np.float32).eps


def _compiled(leaf, folder):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY

    compiler = compiled.namespace()
    work = folder / 'sg00'
    root = Path(find_spec('neuronxcc').origin).parent
    scheduled = None

    def launch(*ports):
        nonlocal scheduled
        if scheduled is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, results = compiler['compile_trn2'](leaf.function, *ports, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= CAPACITY
            return results
        for name, port in zip(leaf.reads, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        files = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.writes))]
        for path in files:
            path.unlink()
        result = subprocess.run(
            [root / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true',
             '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
             f'--act-root-json={root}/pwp/pwp_bin_trainium/act_info.json'],
            cwd=work, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert result.stdout.count('bir_sim_0 finished') == 1, result.stdout
        return tuple(np.load(path) for path in files)

    return launch


def _compare(actual, expected):
    assert actual._fields == expected._fields
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        if not ref.size:
            continue
        scaled = np.zeros(ref.shape, np.float64)
        values = ref[finite].astype(np.float64)
        scaled[finite] = abs(got[finite] - values) / (1 + abs(values))
        index = np.unravel_index(scaled.argmax(), ref.shape)
        assert scaled.max() <= LIMIT, (name, index, got[index], ref[index])


@pytest.fixture(scope='module', params=['level1', 'level2'])
def check(request, tmp_path_factory):
    from neuron_sim.fem.loads.fem_surface_load import kernel
    from tests.support.kernel_contract_checks import simulator_only

    programs = {}

    def evaluate(position, pressure, traction, tets=TETS, faces=FACES, group=1):
        key = (tets.tobytes(), faces.tobytes(), position.shape[1], group)
        if key not in programs:
            leaf = kernel.build(tets, faces, position.shape[1], G=group)
            assert leaf.reads == ('position', 'pressure', 'traction')
            runner = _compiled(leaf, tmp_path_factory.mktemp('surface')) if request.param == 'level2' else None
            programs[key] = leaf, runner
        leaf, runner = programs[key]
        with np.errstate(invalid='ignore'):
            expected = numpy_ref(tets, faces, position, pressure, traction)
            context = simulator_only() if runner is None else patch.object(leaf, 'simulate_batch', runner)
            with context:
                actual = leaf.run(position, pressure, traction)
        _compare(actual, expected)
        np.testing.assert_array_equal(actual.external_force[:, 5], 0)
        return actual

    return evaluate


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129, 257])
@pytest.mark.parametrize('mode', ['pressure', 'traction', 'combined'])
def test_shared_nodes(check, nenv, mode):
    rng = np.random.default_rng(109 + nenv)
    maps = np.eye(3, dtype=np.float32) + rng.integers(-4, 5, (nenv, 3, 3)).astype(np.float32) / 32
    maps[::2, 0] *= -1
    position = POINTS @ maps + rng.uniform(-.5, .5, (nenv, 1, 3)).astype(np.float32)
    pressure = rng.uniform(-1, 1, (nenv, len(FACES))).astype(np.float32)
    traction = rng.uniform(-1, 1, (*pressure.shape, 3)).astype(np.float32)
    result = check(position, 0 if mode == 'traction' else pressure, 0 if mode == 'pressure' else traction)
    np.testing.assert_array_equal(result.area_vector[:, 1], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('group', [1, 2])
def test_frames(check, group):
    position = np.broadcast_to(POINTS, (129, *POINTS.shape)).copy()
    pressure = np.arange(len(FACES), dtype=np.float32) / 8
    traction = np.array([.25, -.5, 1], np.float32)
    before = check(position, pressure, traction, group=group)
    position[-1, 3] = [.25, -.5, -1]
    after = check(position, pressure, traction, group=group)
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])
        assert not np.array_equal(old[-1], new[-1])
    removed = check(position, 0, 0, group=group)
    np.testing.assert_array_equal(removed.area_vector, after.area_vector)
    for field in removed[1:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('pressure', [-2, 0, 2])
@pytest.mark.parametrize('order', [[0, 1, 2], [2, 1, 0]])
def test_closed_form(check, pressure, order):
    positions = np.stack([POINTS, POINTS[:, [2, 1, 0]] * np.array([1, 2, -1], np.float32) + 1])
    result = check(positions, pressure, [1, -2, 0], TETS[:1], np.array([order]))
    np.testing.assert_array_equal(result.area_vector[:, 0], [[0, 0, -3], [-6, 0, 0]])
    np.testing.assert_allclose(result.total_force, [[3, -6, 3 * pressure], [6 + 6 * pressure, -12, 0]],
                               atol=LIMIT, rtol=LIMIT)
    np.testing.assert_array_equal(result.external_force[:, 3:], 0)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('faces', [FACES[:0], np.array([[0, 1, 2], [2, 0, 1]])], ids=['empty', 'internal'])
def test_no_boundary(check, faces):
    position = np.broadcast_to(POINTS, (129, *POINTS.shape))
    for field in check(position, np.nan, np.inf, faces=faces):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.simulator
@pytest.mark.compiled
def test_mixed_empty_and_coplanar(check):
    position = np.broadcast_to(POINTS, (7, *POINTS.shape)).copy()
    position[1, 2] = position[1, 0]
    position[2, 3] = [1, 1, 0]
    position[3] = 0
    position[4, 3, 2] *= -1
    pressure = np.full((7, 1), 2, np.float32)
    traction = np.zeros((7, 1, 3), np.float32)
    traction[:, :, 0] = 1
    pressure[5] = traction[5] = 0
    result = check(position, pressure, traction, TETS[:1], np.array([[0, 1, 2]]))
    np.testing.assert_array_equal(result.area_vector[[1, 2, 3]], 0)
    for field in result[1:]:
        np.testing.assert_array_equal(field[[1, 3, 5]], 0)
    np.testing.assert_allclose(result.total_force[2], [3, 0, 0], atol=LIMIT, rtol=LIMIT)


@pytest.mark.simulator
@pytest.mark.compiled
def test_nonfinite_isolation(check):
    position = np.broadcast_to(POINTS, (129, *POINTS.shape)).copy()
    position[3, 3, 0] = np.nan
    pressure = np.ones((129, len(FACES)), np.float32)
    traction = np.ones((*pressure.shape, 3), np.float32)
    pressure[:, 1] = np.inf
    traction[7, 3, 2] = -np.inf
    pressure[128, 2] = np.nan
    result = check(position, pressure, traction)
    bad = ~np.isfinite(result.external_force).all(axis=(1, 2))
    np.testing.assert_array_equal(np.flatnonzero(bad), [3, 7, 128])
