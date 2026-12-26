from dataclasses import replace
from functools import lru_cache
from statistics import median

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.contact.convex_ccd.convex import reference as numpy_ref
from neuron_sim.contact.core.broadphase import reference as broadphase
from tests.support.chip_probe import SIZES, Probe
from tests.contact.convex_ccd import test_convex as cases
from tests.contact.convex_ccd import test_narrowphase_sphere_convex as spheres

pytestmark = pytest.mark.chip

MODELS = {'sphere': ('arm',), 'capsule': ('primitives', 'sensor'), 'plane': ('boxstack', 'constraints', 'convex')}
OPERATIONS = {
    'manifold_points': (None,),
    'clip_edge_to_planes': ('contact_pos', None),
    'clip': ('contact_pos', None),
    'create_contact_manifold': ('contact_dist', 'contact_pos', 'contact_frame'),
}


def repeat(probe, count, inputs, outputs):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    runtime, _ = _device._runtime()
    group = probe.kernel.G
    # Arrays are partition rows (count, G, ...). A packed kernel takes them as count * G environment rows
    # under envs_per_partition=G, partition p holding environments p * G .. p * G + G - 1.
    state = _device.DeviceData(count * group, np.float32, {}, {}, {}, envs_per_partition=group)
    names = probe.kernel.input_names or probe.kernel.reads
    for name, array in zip((*names, *probe.kernel.writes), (*inputs, *outputs), strict=True):
        if group > 1:
            assert array.shape[:2] == (count, group), (name, array.shape)
            array = array.reshape(count * group, *array.shape[2:])
        state.fields[name] = (array.shape[1:], array.dtype)
        dtype = np.float32 if array.dtype.kind == 'f' else np.int32
        state.tensors[name] = [runtime.NrtpyTensor.from_numpy(np.ascontiguousarray(chunk, dtype), name, core_id=0)
                               for chunk in np.split(array, count // 128)]
    probe.view = _testing.resident_view(probe, state)

    def read():
        values = probe.view.read(*probe.kernel.writes)
        if group == 1:
            return values
        # Give back the partition rows (count, G, ...) the caller packed.
        return {name: value.reshape(count, group, *value.shape[1:]) for name, value in values.items()}

    probe.launch()
    first = read()
    probe.launch()
    second = read()
    for name, array in first.items():
        assert np.isfinite(array).all(), name
        assert array.tobytes() == second[name].tobytes(), name
    return first


@lru_cache(maxsize=10)
def inline_probe(operation, width, group):
    from neuron_sim.contact.convex_ccd.convex import kernel as _convex

    return Probe(_convex.build(operation=operation, width=width, G=group))


def check_inline(operation, values, width, fields, group=1, poison=False):
    from tests.support import kernel_contract_checks as _testing

    probe = inline_probe(operation, width, group)
    kernel = probe.kernel
    expected = getattr(numpy_ref, operation)(*values)
    expected = expected if isinstance(expected, tuple) else (expected,)
    size = len(values[0])
    rows = np.pad(np.arange(size), (0, -size % (128 * group)))
    count = len(rows) // group
    inputs = [cases.pack(value[rows], (count, *shape[1:]), dtype)
              for value, shape, dtype in zip(values, kernel.shapes, kernel.dtypes, strict=True)]
    outputs = [np.zeros((count, *shape[1:]), np.int32 if field is None else np.float32)
               for shape, field in zip(probe.shapes, fields, strict=True)]

    actual = repeat(probe, count, inputs, outputs)
    if poison and size < len(rows):
        for array in inputs:
            array.reshape(len(rows), -1)[size:] = 0
        poisoned = repeat(probe, count, inputs, outputs)
        for name, value in actual.items():
            valid = value.reshape(len(rows), -1)[:size]
            assert valid.tobytes() == poisoned[name].reshape(len(rows), -1)[:size].tobytes()
    for name, want, field in zip(kernel.writes, expected, fields, strict=True):
        result = actual[name]
        if result.shape[2] == 3:
            result = result.swapaxes(-1, -2)
        result = result.reshape(len(rows), *want.shape[1:])[:size]
        if field is None:
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, want)
        else:
            _testing.assert_kernel_fields('narrowphase_box_box', '*', {field: result}, {field: want})
    return probe


@pytest.fixture
def chip_cases(monkeypatch):
    monkeypatch.setattr(cases, 'kernel_check', check_inline)
    return cases


@pytest.mark.parametrize('case', ['offset', 'inside', 'outside', 'pentagon', 'corner'])
def test_faces(chip_cases, case):
    chip_cases.test_faces(case)


@pytest.mark.parametrize('start,end', [((-3, 0), (3, 0)), ((2, 1), (3, 1)), ((0, 3), (3, 0))])
def test_edge(chip_cases, start, end):
    chip_cases.test_kernel_edge(start, end)


@pytest.mark.parametrize('size', [1, 7, 129])
def test_first_tie_and_padding(chip_cases, size):
    chip_cases.test_first_tie_and_padding(size)


@pytest.mark.parametrize('size', SIZES)
def test_tie_across_eight_columns(size):
    start = np.arange(size)[:, None] % 9
    offsets = np.arange(12) - start
    points = cases.square()[offsets % 4]
    normals = np.tile(np.array([0, 0, 1], 'f'), (size, 1))
    probe = check_inline('manifold_points', (points, offsets >= 0, normals), 12, (None,))
    indices = probe.view.read('indices')['indices'].reshape(size, 4)
    np.testing.assert_array_equal(indices, start + [0, 2, 1, 3])


@pytest.mark.parametrize('tilted', [False, True])
def test_independent_polygons(chip_cases, tilted):
    chip_cases.test_independent_polygons(tilted)


def test_grouped_tilt_and_empty_masks(chip_cases):
    chip_cases.test_grouped_tilt_and_empty_masks()


def test_capacity():
    from tests.support import kernel_contract_checks as _testing

    cases.test_capacity()
    for model in ('boxstack', 'convex'):
        for group in (1, 4):
            assert _testing.check_capacity('_convex', model, group, device='trn') > 0


def inline_inputs(operation, size):
    if operation == 'manifold_points':
        poly, _, normal, *_ = cases.faces('inside')
        values = cases.batch((np.tile(poly, (3, 1)), np.ones(12, bool), normal), size)
        values[1][1::2, :4] = False
        values[1][2::3] = False
        return values, 12
    if operation == 'clip_edge_to_planes':
        planes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], 'f')
        return cases.batch((np.array([-3, 0, 0], 'f'), np.array([3, 0, 0], 'f'), planes, planes), size), 4
    values = cases.tilted_faces(831)
    for index, case in enumerate(('inside', 'corner', 'offset', 'outside')):
        for array, tied in zip(values, cases.faces(case), strict=True):
            array[index] = tied
    if operation == 'clip':
        values = values[:4] + values[5:]
    return tuple(np.concatenate([value] * (size // 128)) for value in values), 4


def benchmark(name, model=None, baseline=None):
    from tests.support import kernel_contract_checks as _testing

    runs = {}
    for size in SIZES:
        if model is None:
            values, width = inline_inputs(name, size)
            probe = check_inline(name, values, width, OPERATIONS[name])
        else:
            if model == 'padded-hulls':
                centers = [[1.27, 0., 0.], [-4, -1, 6], [1.12, 1.1, -1.08], [.09, .07, .06]]
                converted, data = spheres.scene(centers * (size // len(centers)), spheres.MIXED)
            else:
                converted, data = _testing.fixture(name, model, size, 0)
            data = broadphase.run(converted, data)
            expected = launcher.run_segment(converted, data, name, device='reference')
            if not runs:
                kernel = _testing._module(name).build(converted)
                probe = Probe(replace(kernel, input_names=tuple('initial_' + key for key in kernel.input_names)))
            inputs = [getattr(data, key) for key in kernel.input_names]
            outputs = [np.zeros_like(getattr(data, key)) for key in kernel.writes]
            actual = repeat(probe, size, inputs, outputs)
            rule = '*' if model == 'padded-hulls' else model
            _testing.assert_kernel_fields(name, rule, actual, {key: getattr(expected, key) for key in actual})
        batches = size // 128
        run = runs[str(size)] = dict(launches_per_step=batches)
        if baseline is not None:
            steps = [probe.launch() for _ in range(1000 // batches)]
            times = [duration for step in steps for duration in step]
            launch = median(times)
            run.update(launches=len(times), median_launch_us=launch, fixed_us=baseline,
                       fixed_fraction=baseline / launch, us_per_env_step=median(map(sum, steps)) / size)
    return dict(probe.stats, runs=runs)


WORKLOADS = [(spheres.SEGMENT, 'padded-hulls')]
WORKLOADS.extend((f'narrowphase_{shape}_convex', model) for shape, models in MODELS.items() for model in models)
WORKLOADS.extend((operation, None) for operation in OPERATIONS)
