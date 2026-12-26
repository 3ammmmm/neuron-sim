"""Fixed-width analytic ray probes."""

import json
from collections import Counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_render import RAY_MISS_T
from neuron_sim.primitives.ray_prim import reference as numpy_ref
from tests.support.chip_probe import Probe
from tests.primitives import (
    test_ray_box_replay as ray_box_replay_test,
    test_ray_capsule_replay as ray_capsule_replay_test,
    test_ray_ellipsoid_replay as ray_ellipsoid_replay_test,
    test_ray_sphere_roots_replay as ray_sphere_roots_replay_test,
)

pytestmark = pytest.mark.chip

FREEZE = {'sphere': ray_sphere_roots_replay_test.freeze, 'capsule': ray_capsule_replay_test.freeze,
          'ellipsoid': ray_ellipsoid_replay_test.freeze, 'box': ray_box_replay_test.freeze}
SEED = 1257
CASES = [('replay', 1), ('replay', 128), ('replay', 129), ('rotate', 128), ('rotate', 129)]
RULE = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']['ray']['ray']['ray_dist']


def load_scene(kind, path):
    if kind == 'ellipsoid':
        FREEZE[kind](path)
    else:
        FREEZE[kind](path, 129)
    with np.load(path, allow_pickle=False) as packet:
        size = np.array([packet['radius'].item(), 0., 0.]) if kind == 'sphere' else packet['size'].reshape(3)
        point, vector = ('point', 'direction') if kind == 'capsule' else ('pnt', 'vec')
        fields = packet['pos'], packet.get('mat', np.eye(3)), packet[point], packet[vector]
        return size, tuple(field.astype(np.float64) for field in fields)


def scene(inputs, mode, count):
    pos, mat, point, vec = inputs
    rows = np.arange(count) % len(point)
    pos = np.broadcast_to(pos, (count, 3))
    mat = np.broadcast_to(mat, (len(point), 3, 3))[rows]
    point, vec = point[rows], vec[rows]
    if mode == 'rotate':
        quat = np.random.default_rng(SEED).normal(size=(count, 4))
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        rotation = np.empty_like(mat)
        for matrix, unit in zip(rotation, quat, strict=True):
            mujoco.mju_quat2Mat(matrix.ravel(), unit)
        pos, point, vec = (np.einsum('eij,ej->ei', rotation, field) for field in (pos, point, vec))
        mat = rotation @ mat
    return pos, mat, point, vec


def grazing(radius):
    offsets = np.arange(-16, 17) / 1024
    point = np.zeros((len(offsets) + 1, 3))
    point[:-1, 0] = -.5
    point[:-1, 1] = radius + offsets
    point[-1, 0] = radius
    vec = np.zeros_like(point)
    vec[:, 0] = 1.
    return np.zeros_like(point), np.broadcast_to(np.eye(3), (len(point), 3, 3)), point, vec


def reference(kind, size, inputs, dtype):
    size, pos, mat, point, vec = (field.astype(dtype) for field in (size, *inputs))
    geom = getattr(mujoco.mjtGeom, 'mjGEOM_' + kind.upper())
    extent, *world = (field.astype(np.float64) for field in (size, pos, mat, point, vec))
    expected = np.array([mujoco.mju_rayGeom(center, matrix.ravel(), extent, origin, direction, geom)
                         for center, matrix, origin, direction in zip(*world, strict=True)])
    local = point - pos, vec
    if kind != 'sphere':
        local = tuple(np.einsum('eji,ej->ei', mat, field) for field in local)
    result = getattr(numpy_ref, 'ray_' + kind)(size, *local)
    np.testing.assert_array_equal(result >= 0, expected >= 0)
    np.testing.assert_array_equal(result[expected < 0], -1.)
    testing.assert_fields({'ray_dist': result}, {'ray_dist': expected}, 'ray', 'ray', dtype)
    return local, expected, result


def build(kind, size):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim

    context = _conv.Context(1)
    point, vector = context.temp(3, 1), context.temp(3, 1)
    emit = getattr(_ray_prim, 'emit_ray_' + kind + '_hit')
    hit, value = emit(context, point, vector, size.astype(np.float32)[None])
    guarded = context.select(hit, value, float(RAY_MISS_T))
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    outputs = hit.slot, guarded.slot

    @nki.jit
    def kernel(origin, direction):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=origin)
        nisa.dma_copy(dst=slots[1], src=direction)
        _conv.execute_ops(slots, ops)
        fields = []
        for index in outputs:
            field = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[index])
            fields.append(field)
        return tuple(fields)

    context.instructions['DMA'] += 4
    assert context.peak <= _conv.CAPACITY
    return _conv.Kernel('analytic_' + kind, ('point', 'vec'), ('hit', 'dist'), 1, context.instructions,
                        context.peak, kernel, shapes[:2])


def branches(kind, mode, size, local, expected):
    point, vec = local
    valid = expected >= 0
    if mode == 'grazing':
        np.testing.assert_array_equal(valid[:-1], np.arange(33) <= 16)
        assert expected[-2] == -1 and expected[-1] == 0 and expected[16] == .5
        return {'near': 16, 'tangent': 1, 'miss': 16, 'surface_zero': 1}
    family = np.arange(len(point)) % 3
    np.testing.assert_array_equal(valid, family != (1 if kind == 'box' else 2))
    if kind == 'sphere':
        inside = np.sum(point**2, axis=1) < size[0]**2
        slope = np.sum((point + expected[:, None] * vec) * vec, axis=1)
        np.testing.assert_array_equal(inside, family == 1)
        assert np.all(slope[family == 0] < 0) and np.all(slope[inside] > 0)
        labels = ('near', 'inside_exit', 'behind')
    elif kind == 'capsule':
        height = point[:, 2] + expected * vec[:, 2]
        assert np.all(abs(height[family == 0]) < size[1]) and np.all(height[family == 1] > size[1])
        labels = ('side', 'cap', 'miss')
    elif kind == 'ellipsoid':
        assert len(set(size)) == 3
        labels = ('first_pose', 'second_pose', 'miss')
    else:
        labels = ('hit', 'miss', 'distant_hit')
    return dict(Counter(labels[index] for index in family))


def launch(probe, local):
    count = len(local[0])
    rows = np.arange((count + 127) // 128 * 128)
    rows[count:] = 0
    probe.bind(*(field[rows, None, :, None] for field in local))
    times = probe.launch()
    assert len(times) == len(rows) // 128 and min(times) > 0
    fields = probe.read()
    assert all(field.shape == (len(rows), 1, 1, 1) and field.dtype == np.float32 for field in fields)
    hit, distance = (field.ravel()[:count] for field in fields)
    return hit, distance, times


def check(hit, distance, expected, result):
    from tests.support import kernel_contract_checks as _testing

    valid = expected >= 0
    np.testing.assert_array_equal(hit, valid, err_msg='hit mismatch')
    np.testing.assert_array_equal(distance[~valid], RAY_MISS_T)
    assert np.all(distance[valid] >= 0)
    got = {'ray_dist': distance[valid]}
    testing.assert_fields(got, {'ray_dist': expected[valid]}, 'ray', 'ray', np.float32)
    kernel_ratio = 0.
    for target in (result, expected.astype(np.float32)):
        _testing.assert_kernel_fields('ray', 'ray', got, {'ray_dist': target[valid]})
        ref = target[valid].astype(np.float64)
        scaled = abs(distance[valid] - ref) / (abs(ref) + RULE['floor'])
        kernel_ratio = max(kernel_ratio, float(scaled.max() / RULE['kernel']))
    error = abs(distance[valid] - expected[valid])
    scaled = error / (abs(expected[valid]) + RULE['floor'])
    return dict(max_abs=float(error.max()), max_scaled=float(scaled.max()),
                float32_ratio=float(scaled.max() / RULE['float32']), kernel_ratio=kernel_ratio)


def run(probe, kind, size, inputs, mode):
    _, expected64, result64 = reference(kind, size, inputs, np.float64)
    local, expected, result = reference(kind, size, inputs, np.float32)
    counts = branches(kind, mode, size, local, expected)
    hit, distance, times = launch(probe, local)
    errors = check(hit, distance, expected, result)
    return dict(mode=mode, nenv=len(expected), branches=counts, hits=int(hit.sum()), chip_launch_us=times,
                reference64_max_abs=float(abs(result64 - expected64).max()), **errors)


@pytest.fixture(scope='module', params=FREEZE)
def primitive(request, tmp_path_factory):
    kind = request.param
    size, inputs = load_scene(kind, tmp_path_factory.mktemp(kind) / 'scene.npz')
    return Probe(build(kind, size)), kind, size, inputs


@pytest.mark.parametrize('mode,count', CASES)
def test_replay(primitive, mode, count):
    probe, kind, size, inputs = primitive
    run(probe, kind, size, scene(inputs, mode, count), mode)


def test_grazing(tmp_path):
    size, _ = load_scene('sphere', tmp_path / 'sphere.npz')
    run(Probe(build('sphere', size)), 'sphere', size, grazing(size[0]), 'grazing')


@pytest.mark.parametrize('fault', ['far_root', 'unmasked_miss'])
def test_fault_rejected(tmp_path, fault):
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim

    size, inputs = load_scene('sphere', tmp_path / 'sphere.npz')
    nearest = _ray_prim._Work.nearest

    def faulty(work, first, second):
        if fault == 'far_root':
            return second
        return nearest(work, first, (work.op('ge', second[1], 0.), second[1]))

    with patch.object(_ray_prim._Work, 'nearest', faulty):
        probe = Probe(build('sphere', size))
    data = scene(inputs, 'replay', 129) if fault == 'far_root' else grazing(size[0])
    local, expected, result = reference('sphere', size, data, np.float32)
    hit, distance, _ = launch(probe, local)
    with pytest.raises(AssertionError, match='ray_dist' if fault == 'far_root' else 'hit mismatch'):
        check(hit, distance, expected, result)


def report(folder):
    measurements = {}
    for kind in FREEZE:
        size, inputs = load_scene(kind, folder / f'{kind}.npz')
        probe = Probe(build(kind, size))
        runs = [run(probe, kind, size, scene(inputs, mode, count), mode) for mode, count in CASES]
        if kind == 'sphere':
            runs.append(run(probe, kind, size, grazing(size[0]), 'grazing'))
        measurements[kind] = dict(build=probe.stats, runs=runs)
    return dict(scope='analytic intersections only; not full ray', device='trn2', executed='chip',
                timing='blocking nrtpy execute per 128 rows, microseconds', seed=SEED, G=1, rays_per_env=1,
                grazing_offsets='[-16,16] / 1024 plus outward surface ray', ray_dist=RULE, measurements=measurements)
