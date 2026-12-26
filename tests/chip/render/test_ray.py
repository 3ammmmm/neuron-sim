"""Reselect the nearest geom on one fixed frame of rays."""

from dataclasses import fields, replace
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.render.core.ray import reference as numpy_ref
from neuron_sim.render.core.ray.static import BINDING
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.types import GeomType
from tests.support import fixtures as testing
from tests.support import segment_chip_measure as chip_measure
from tests.support import chip_probe
from tests.support.chip_probe import Probe
from tests.render.core.test_ray_family_reduction import _check, _reference
from tests.render.core import test_ray_family_reduction as mixed
from tests.chip.api.test_sim import observe
from tests.chip.contact.test_narrowphase_sdf import resources
from tests.render.core import test_ray as winner
from tests.primitives import test_ray_extra as extra
from tests.primitives import test_ray_mesh as mesh
from tests.primitives import test_ray_prim as prim
from tests.render.core import test_ray_projection_order as projection
from tests.primitives import test_ray_extra_reference as extra_c
from tests.primitives import test_ray_prim as prim_c
from tests.render.core.test_ray import XML as RESIDENT_RAY_SHAPE_XML

pytestmark = pytest.mark.chip

XML = """<mujoco><worldbody>
  <geom name="background" group="0" type="box" pos="0 0 1" size="3 1 .25"/>
  <body name="front"><joint type="slide" axis="0 0 1"/>
    <geom name="inner" group="1" type="box" pos="0 0 4" size="1 .75 .25"/>
    <geom name="outer" group="2" type="box" pos="0 0 5" size=".5 .5 .25"/>
  </body>
  <body name="rear"><joint type="slide" axis="0 0 1"/>
    <geom name="middle" group="3" type="box" pos="0 0 2" size="1.5 1 .25"/>
    <geom name="side" group="4" type="box" pos="2 0 1" size=".25 .5 .25"/>
  </body>
</worldbody></mujoco>"""
WORLD, FRONT, REAR = range(3)
CASES = (-1, FRONT, REAR, WORLD, (FRONT, REAR), (WORLD, FRONT), (WORLD, REAR), (WORLD, FRONT, REAR))
WIDTH = 131


def _frame(mjm, dtype):
    source = mj.MjData(mjm)
    source.qpos[:] = (.123456789, 2**-28)
    mj.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    points = np.array([[0, 0, 7], [.75, 0, 7], [1.25, 0, 7], [2.75, 0, 7], [4, 0, 7],
                       [0, 0, 1.5], [.123456789, 0, 7.123456789], [0, 0, 7]], dtype)
    vectors = np.zeros_like(points)
    vectors[:, 2] = -1
    vectors[[5, 7], 2] = 1
    vectors[6] = (.0123456789, 0, -1.23456789)
    lanes = np.arange(WIDTH) % len(points)
    origins = points[lanes]
    origins[127] = (2, 0, 7)
    directions = vectors[lanes]
    directions[127, 2] = -1
    return model, data.replace(ray_pnt=origins[None], ray_vec=directions[None])


@pytest.fixture(scope='module')
def frames():
    mjm = mj.MjModel.from_xml_string(XML)
    np.testing.assert_array_equal(mjm.geom_group, np.arange(mjm.ngeom))
    np.testing.assert_array_equal(mjm.geom_bodyid, [WORLD, FRONT, FRONT, REAR, REAR])
    return mjm, {dtype: _frame(mjm, dtype) for dtype in (np.float64, np.float32)}


def _run(mjm, model, data, exclude):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    enabled = np.zeros(6, np.uint8)
    enabled[mjm.geom_group] = ~np.isin(mjm.geom_bodyid, exclude)
    reference = _reference(mjm, data, enabled)
    cpu = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, bodyexclude=exclude)
    assert cpu[0].dtype == data.dtype
    _check(cpu, reference, data.dtype)
    if data.dtype == np.float64:
        return cpu, reference
    kernel = ray.build(model, G=1, nenv=1, nray=WIDTH, bodyexclude=exclude)
    actual = _chip(replace(model), kernel, data)
    assert actual[0].dtype == np.float32
    _check(actual, reference, np.float32)
    _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu[0]})
    return actual, reference


@pytest.fixture(scope='module')
def results(frames):
    mjm, inputs = frames
    return {exclude: {dtype: _run(mjm, model, data, exclude) for dtype, (model, data) in inputs.items()}
            for exclude in CASES}


@pytest.mark.parametrize('exclude', CASES)
def test_exclusion(results, exclude):
    for dtype, (actual, reference) in results[exclude].items():
        distance, chosen = actual
        baseline = results[-1][dtype][1][2]
        valid = baseline.copy()
        valid[..., np.isin([WORLD, FRONT, FRONT, REAR, REAR], exclude)] = -1
        np.testing.assert_array_equal(reference[2], valid)
        np.testing.assert_array_equal(chosen[0, [0, 1, 2]], chosen[0, 128:])
        np.testing.assert_array_equal(distance[0, :3], distance[0, 128:])
        if exclude == (WORLD, FRONT, REAR):
            np.testing.assert_array_equal(distance, -1)
            np.testing.assert_array_equal(chosen, -1)


def test_reselection(results):
    for dtype in (np.float32, np.float64):
        base, front, rear, both = [results[key][dtype][0] for key in (-1, FRONT, REAR, (FRONT, REAR))]
        np.testing.assert_array_equal(base[1][0, :6], [2, 1, 3, 0, -1, 3])
        np.testing.assert_array_equal(front[1][0, :6], [3, 3, 3, 0, -1, 3])
        np.testing.assert_array_equal(rear[1][0, :6], [2, 1, 0, 0, -1, 1])
        assert both[1][0, 0] == 0
        assert base[0][0, 0] < front[0][0, 0] < both[0][0, 0]


def test_rounded_tie(results):
    actual, reference = results[FRONT][np.float32]
    assert reference[2][0, 127, 0] == reference[2][0, 127, 4] > 0
    assert results[FRONT][np.float64][0][1][0, 127] == 4
    for geom in (0, 4):
        alternate = actual[1].copy()
        alternate[0, 127] = geom
        _check((actual[0], alternate), reference, np.float32)
    assert results[REAR][np.float32][0][1][0, 127] == 0
    assert results[WORLD][np.float32][0][1][0, 127] == 4


@pytest.mark.parametrize('geom', [2, 1], ids=['old-nearest', 'same-body-sibling'])
def test_reject_excluded_identity(results, geom):
    (distance, chosen), reference = results[FRONT][np.float32]
    original = results[-1][np.float32][1][2][0, 0]
    assert 0 < original[2] < original[1] < original[3]
    wrong = chosen.copy()
    wrong[0, 0] = geom
    with pytest.raises(AssertionError, match='not nearest'):
        _check((distance, wrong), reference, np.float32)


NARROW, WIDE = 11, 137
WIDTHS = (WIDE, NARROW, WIDE)


def _environment(data, env):
    arrays = {field.name: getattr(data, field.name)[env:env + 1] for field in fields(data)
              if field.name not in ('nenv', 'dtype')}
    return data.replace(nenv=1, **arrays)


def _request(base, env, phase):
    width = WIDTHS[phase]
    lanes = np.arange(width)
    source = np.resize(np.arange(8), width)
    tail = lanes[NARROW:] + env
    terrain = tail % 2 == 0
    source[NARROW:] = np.where(terrain, 3, 0)
    if phase == 2:
        source[NARROW:] = np.where(tail % 3 == 0, 1, np.where(terrain, 0, 3))
    points = base.ray_pnt[:, source].copy()
    points[:, NARROW:, 2] += tail / 256
    canonical = base.replace(ray_pnt=points, ray_vec=base.ray_vec[:, source])
    order = lanes.copy()
    order[:NARROW] = np.roll(lanes[:NARROW], env + phase)
    order[NARROW:] = np.roll(lanes[NARROW:], 7 * env + 13 * phase)
    return canonical, order


def _restore(result, order):
    inverse = np.argsort(order)
    assert all(field.shape == (1, len(order)) for field in result)
    return tuple(field[:, inverse] for field in result)


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def sequence(request):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    dtype = request.param
    mjm, model, data = mixed._scene(2, dtype)
    bases = [_environment(data, env) for env in range(2)]
    results = [[], []]
    for phase, width in enumerate(WIDTHS):
        for env, base in enumerate(bases):
            canonical, order = _request(base, env, phase)
            reference = mixed._reference(mjm, canonical, None)
            inputs = canonical.replace(ray_pnt=canonical.ray_pnt[:, order], ray_vec=canonical.ray_vec[:, order])
            cpu = numpy_ref.run(model, inputs)
            actual = cpu_result = _restore((cpu.ray_dist, cpu.ray_geomid), order)
            mixed._check(cpu_result, reference, dtype)
            if dtype == np.float32:
                kernel = ray.build(model, G=1, nenv=1, nray=width)
                actual = _restore(_chip(model, kernel, inputs), order)
                mixed._check(actual, reference, dtype)
                _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu_result[0]})
            assert actual[0].dtype == dtype
            results[env].append((actual, reference))
    return results


@pytest.mark.parametrize('env', [0, 1])
def test_stable_prefix(sequence, env):
    first, narrow, restored = sequence[env]
    for original, short, final in zip(first[0], narrow[0], restored[0], strict=True):
        np.testing.assert_array_equal(original[:, :NARROW], short)
        np.testing.assert_array_equal(final[:, :NARROW], short)
    assert narrow[0][1][0, 0] == (mixed.BOX, mixed.MESH)[env]


@pytest.mark.parametrize('env', [0, 1])
def test_reactivated_tail(sequence, env):
    first, _, restored = sequence[env]
    old = first[0][1][0, NARROW:]
    distance, chosen = (field[0, NARROW:] for field in restored[0])
    assert np.all(old >= 0)
    assert np.all(chosen != old)
    for section in (slice(None, 128 - NARROW), slice(128 - NARROW, None)):
        assert set(chosen[section]) == {-1, mixed.TERRAIN, (mixed.BOX, mixed.MESH)[env]}
    np.testing.assert_array_equal(distance[chosen == -1], -1)


@pytest.mark.parametrize('env', [0, 1])
@pytest.mark.parametrize('fault', ['whole_tail', 'miss_id', 'miss_sentinel', 'hit_id', 'hit_distance'])
def test_reject_stale_tail(sequence, env, fault):
    (first, _), _, (final, reference) = sequence[env]
    distance, chosen = (field.copy() for field in final)
    lanes = np.arange(WIDE)
    misses = (lanes >= 128) & (reference[0][0] < 0)
    hits = (lanes >= 128) & (reference[0][0] >= 0)
    if fault == 'whole_tail':
        distance[:, NARROW:] = first[0][:, NARROW:]
        chosen[:, NARROW:] = first[1][:, NARROW:]
    elif fault == 'miss_id':
        chosen[:, misses] = first[1][:, misses]
    elif fault == 'miss_sentinel':
        distance[:, misses] = -2
    elif fault == 'hit_id':
        chosen[:, hits] = first[1][:, hits]
    else:
        distance[:, hits] = first[0][:, hits]
    with pytest.raises(AssertionError):
        mixed._check((distance, chosen), reference, distance.dtype)


RAY_GEOMGROUP_XML = """<mujoco><worldbody>
  <geom name="far" type="box" group="5" pos=".5 0 0" size="1 1 1"/>
  <geom name="near" type="box" group="2" pos="-.5 0 1.5" size="1 1 1"/>
</worldbody></mujoco>"""
FAR, NEAR = 0, 1
ALL = (1,) * 6
MASKS = {'all': ALL, 'near': (0, 0, 1, 0, 0, 0), 'far': (0, 0, 0, 0, 0, 1), 'empty': (0,) * 6, 'restore': ALL}
NRAY = 131


def _scene(dtype):
    mjm = mj.MjModel.from_xml_string(RAY_GEOMGROUP_XML)
    source = mj.MjData(mjm)
    mj.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    points = np.zeros((1, NRAY, 3), dtype)
    points[0, :, 0] = np.resize([0, -1, 1, 2], NRAY)
    points[0, :, 2] = 4 + np.arange(NRAY) / 113
    vectors = np.zeros_like(points)
    vectors[..., 2] = -1
    vectors[0, 4] = (.0123456789, -.0212345678, -1.23456789)
    points[0, 5] = (0, -3, .75)
    vectors[0, 5] = (0, 1, 0)
    return mjm, model, data.replace(ray_pnt=points, ray_vec=vectors)


def _resident(kernel, data):
    from neuron_sim.runtime import device as _device

    state = _device.DeviceData(NRAY, np.float32, {}, {}, {})
    batches = list(kernel.batches(data))
    for name, arrays in zip(kernel.reads, zip(*batches, strict=True), strict=True):
        state.fields[name] = (arrays[0].shape[1:], arrays[0].dtype)
        state.tensors[name] = [_device._upload_batch(array, name, None) for array in arrays]
    for name, dtype in zip(kernel.writes, (np.float32, np.int32), strict=True):
        state.fields[name] = ((1, 1, 1), np.dtype(dtype))
        state.tensors[name] = [None] * len(batches)
    return state


@pytest.fixture(scope='module')
def ray_geomgroup_sequence():
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.ray import kernel as ray

    mjm, model, data = _scene(np.float32)
    state = _resident(ray.build(model, geomgroup=ALL), data)
    launch_models = {}
    results = {}
    for phase, mask in MASKS.items():
        kernel = ray.build(model, nenv=1, nray=NRAY, geomgroup=mask)
        if mask not in launch_models:
            launch_models[mask] = replace(model)
        launches = []
        _device._launch(launch_models[mask], state, kernel, launches)
        assert [(item['executed'], item['nenv']) for item in launches] == [('chip', 128), ('chip', 3)]
        actual = tuple(_device.read_field(state, name).reshape(1, NRAY) for name in kernel.writes)
        results[phase] = actual, _reference(mjm, data, mask)
    return model, data, results


@pytest.mark.parametrize('phase', MASKS)
def test_chip_vs_c(ray_geomgroup_sequence, phase):
    from tests.support import kernel_contract_checks as _testing

    model, data, results = ray_geomgroup_sequence
    actual, reference = results[phase]
    assert actual[0].dtype == np.float32
    _check(actual, reference, np.float32)
    cpu = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, geomgroup=MASKS[phase])
    _check(cpu, reference, np.float32)
    _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu[0]})


def test_float64_vs_c():
    mjm, model, data = _scene(np.float64)
    for mask in MASKS.values():
        actual = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, geomgroup=mask)
        assert actual[0].dtype == np.float64
        _check(actual, _reference(mjm, data, mask), np.float64)


def test_switch_and_restore(ray_geomgroup_sequence):
    _, _, results = ray_geomgroup_sequence
    original, (_, _, candidates) = results['all']
    np.testing.assert_array_equal(candidates[0, 0], [3, 1.5])
    np.testing.assert_array_equal(candidates[0, 5], [2, 2])
    np.testing.assert_array_equal(candidates[0, :4] >= 0, [[1, 1], [0, 1], [1, 0], [0, 0]])
    for phase, expected in [('all', [NEAR, NEAR, FAR, -1]), ('near', [NEAR, NEAR, -1, -1]),
                            ('far', [FAR, -1, FAR, -1])]:
        np.testing.assert_array_equal(results[phase][0][1][0, :4], expected)
    for field in results['empty'][0]:
        np.testing.assert_array_equal(field, -1)
    for before, after in zip(original, results['restore'][0], strict=True):
        np.testing.assert_array_equal(before, after)


def test_reject_filter_after_min(ray_geomgroup_sequence):
    _, _, results = ray_geomgroup_sequence
    distance, ids = results['all'][0]
    wrong = tuple(np.where(ids == FAR, field, -1) for field in (distance, ids))
    with pytest.raises(AssertionError, match='hit mask'):
        _check(wrong, results['far'][1], np.float32)


def test_reject_stale_hit(ray_geomgroup_sequence):
    _, _, results = ray_geomgroup_sequence
    with pytest.raises(AssertionError, match='hit mask'):
        _check(results['far'][0], results['empty'][1], np.float32)


def test_reject_excluded_tie(ray_geomgroup_sequence):
    _, _, results = ray_geomgroup_sequence
    (distance, ids), reference = results['far']
    wrong = ids.copy()
    wrong[0, 5] = NEAR
    with pytest.raises(AssertionError, match='not nearest'):
        _check((distance, wrong), reference, np.float32)


RAY_ORIGIN_DIRECTION_XML = """<mujoco><worldbody>
  <geom group="0" type="box" pos="-3 1 2" size=".75 .625 .25"/>
  <geom group="1" type="box" pos="2 -2 1" size=".625 .75 .5"/>
  <geom group="2" type="box" pos="1 3 3" size=".5 .625 .375"/>
  <geom group="3" type="box" pos="5 2 1" size=".75 .5 .25"/>
  <geom group="4" type="box" pos="5 2 1.0000000037252903" size=".5 .5 .25"/>
</worldbody></mujoco>"""
LANES = np.arange(131)
PERM = np.random.default_rng(1530).permutation(LANES)
MODES = ('origin', 'direction', 'independent', 'mixed')
SCHEDULE = ('origin', 'direction', 'mixed', 'independent', 'direction', 'origin', 'independent', 'mixed', 'origin')


def _rays(mode):
    targets = np.array([[-3, 1, 2], [2, -2, 1], [1, 3, 3], [-4, -4, 1], [5, 2, 1.]])
    kind = LANES % 3 if mode == 'mixed' else np.full_like(LANES, MODES.index(mode))
    index = (LANES + kind) % 4
    index[129] = 4
    center = targets[index]
    points = center.copy()
    points[:, 2] = 7.123456789 + LANES / 128
    points[kind == 0] = (0, 0, 8.123456789)
    points[kind == 2, :2] += (.25, -.125)
    vectors = (center - points) / (1.23456789 + LANES[:, None] / 64)
    vectors[kind == 1] = (0, 0, -1.23456789)
    points[128], vectors[128] = points[0], vectors[0]
    return points, vectors


def _ray_origin_direction_frame(dtype):
    mjm = mj.MjModel.from_xml_string(RAY_ORIGIN_DIRECTION_XML)
    np.testing.assert_array_equal(mjm.geom_group, np.arange(mjm.ngeom))
    source = mj.MjData(mjm)
    mj.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    return mjm, model, loader.put_data(mjm, [source], model, dtype)


def _batch(frame, mode, order):
    points, vectors = _rays(mode)
    return frame.replace(ray_pnt=points[order][None].astype(frame.dtype),
                         ray_vec=vectors[order][None].astype(frame.dtype))


@pytest.fixture(scope='module')
def device():
    from neuron_sim.render.core.ray import kernel as ray

    mjm, model, frame = _ray_origin_direction_frame(np.float32)
    return mjm, model, frame, ray.build(model, nenv=1, nray=len(LANES))


def _sequence(mjm, model, frame, kernel=None):
    from tests.support import kernel_contract_checks as _testing

    results = []
    for step, mode in enumerate(SCHEDULE):
        order = PERM if 4 <= step < 8 else LANES
        data = _batch(frame, mode, order)
        reference = _reference(mjm, data, None)
        cpu = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec)
        assert cpu[0].dtype == frame.dtype
        _check(cpu, reference, frame.dtype)
        actual = cpu
        if kernel is not None:
            actual = _chip(model, kernel, data)
            assert actual[0].dtype == np.float32
            _check(actual, reference, np.float32)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu[0]})
        inverse = np.argsort(order)
        restored = tuple(field[:, inverse] for field in actual)
        canonical = tuple(field[:, inverse] for field in reference)
        results.append((restored, canonical))
    return results


@pytest.fixture(scope='module')
def runs(device):
    return {np.float32: _sequence(*device), np.float64: _sequence(*_ray_origin_direction_frame(np.float64))}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', MODES)
def test_restore_occurrences(runs, mode, dtype):
    points, vectors = (field.astype(dtype) for field in _rays(mode))
    counts = tuple(len(np.unique(field, axis=0)) for field in (points, vectors))
    assert counts == {'origin': (1, 130), 'direction': (130, 1),
                      'independent': (130, 130), 'mixed': (87, 87)}[mode]
    pairs = np.column_stack((points, vectors))
    assert len(np.unique(pairs, axis=0)) == 130
    np.testing.assert_array_equal(pairs[0], pairs[128])
    batches = [run for name, run in zip(SCHEDULE, runs[dtype], strict=True) if name == mode]
    baseline, reference = batches[0]
    depth, ids, candidates = reference
    non_tie = LANES != 129
    assert set(ids[0, non_tie]) == {-1, 0, 1, 2}
    np.testing.assert_array_equal((candidates[0, non_tie] >= 0).sum(axis=-1), depth[0, non_tie] >= 0)
    for actual, _ in batches:
        _check(actual, reference, dtype)
        for values, original in zip(actual, baseline, strict=True):
            np.testing.assert_array_equal(values[:, non_tie], original[:, non_tie])
            assert values[0, 0] == values[0, 128]


def test_rounded_tie_ray_origin_direction(runs):
    for (actual, reference), (double, _) in zip(runs[np.float32], runs[np.float64], strict=True):
        candidates = reference[2][0, 129]
        assert candidates[3] == candidates[4] > 0
        assert double[1][0, 129] == 4
        for legal in (3, 4):
            chosen = actual[1].copy()
            chosen[0, 129] = legal
            _check((actual[0], chosen), reference, np.float32)


@pytest.mark.parametrize('field', ['ray_pnt', 'ray_vec'])
@pytest.mark.parametrize('fault', ['broadcast', 'stale', 'shift'])
def test_reject_wrong_source(device, field, fault):
    mjm, model, frame, kernel = device
    data = _batch(frame, 'mixed', LANES)
    source = getattr(data, field)
    if fault == 'broadcast':
        wrong = np.repeat(source[:, :1], len(LANES), axis=1)
    elif fault == 'stale':
        wrong = getattr(_batch(frame, 'direction', LANES), field)
    else:
        wrong = np.roll(source, 1, axis=1)
    actual = _chip(model, kernel, data.replace(**{field: wrong}))
    reference = _reference(mjm, data, None)
    with pytest.raises(AssertionError, match='hit mask'):
        _check(actual, reference, np.float32)


def test_reject_swapped_ids(runs):
    (distance, chosen), reference = runs[np.float32][0]
    wrong = chosen.copy()
    wrong[0, [0, 1]] = chosen[0, [1, 0]]
    with pytest.raises(AssertionError, match='not nearest'):
        _check((distance, wrong), reference, np.float32)


def test_reject_previous_batch(runs):
    (previous, _), (_, reference) = runs[np.float32][:2]
    with pytest.raises(AssertionError, match='hit mask'):
        _check(previous, reference, np.float32)


RAY_STATIC_SELECTION_XML = """<mujoco><worldbody>
  <geom name="front" group="0" type="box" pos="0 0 5" size=".5 .5 .25"/>
  <body name="fixed" pos="0 0 2">
    <geom name="back" group="1" type="box" size="2 1 .25"/>
  </body>
  <body name="slider">
    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
    <geom name="moving" group="2" type="box" size="1 .5 .25"/>
  </body>
</worldbody></mujoco>"""
RAY_STATIC_SELECTION_FRONT, BACK, MOVING = range(3)
POSES = {'near': (0, 6.123456789), 'between': (0, 4), 'far': (0, 0),
         'away': (5, 4), 'tie': (0, 5 + 2**-28)}
POINTS = [[0, 0, 8], [.75, 0, 8], [1.5, 0, 8], [3, 0, 8], [0, 0, 3],
          [0, 0, -2], [0, 0, 8], [.123456789, 0, 8.123456789]]


def _ray_static_selection_frame(mjm, model, poses, dtype):
    sources = []
    for pose in poses:
        source = mj.MjData(mjm)
        source.qpos[:] = pose
        mj.mj_kinematics(mjm, source)
        sources.append(source)
    data = loader.put_data(mjm, sources, model, dtype)
    points = np.tile(np.array(POINTS, dtype), (len(poses), 1, 1))
    vectors = np.zeros_like(points)
    vectors[..., 2] = -1
    vectors[:, 5:7, 2] = 1
    vectors[:, 7] = (.0123456789, 0, -1.23456789)
    return data.replace(ray_pnt=points, ray_vec=vectors)


def _ray_static_selection_reference(mjm, data, static):
    source = mj.MjData(mjm)
    depth = np.empty(data.ray_pnt.shape[:2])
    ids = np.empty(depth.shape, np.int32)
    candidates = np.empty((*depth.shape, mjm.ngeom))
    masks = np.eye(6, dtype=np.uint8)
    selected = np.empty(1, np.int32)
    for env in range(data.nenv):
        source.geom_xpos[:] = data.geom_xpos[env]
        source.geom_xmat[:] = data.geom_xmat[env].reshape(-1, 9)
        for lane in range(depth.shape[1]):
            point = data.ray_pnt[env, lane].astype(np.float64)
            vector = data.ray_vec[env, lane].astype(np.float64)
            depth[env, lane] = mj.mj_ray(mjm, source, point, vector, None, static, -1, selected)
            ids[env, lane] = selected[0]
            for geom, group in enumerate(mjm.geom_group):
                candidates[env, lane, geom] = mj.mj_ray(
                    mjm, source, point, vector, masks[group], static, -1, selected)
    return depth, ids, candidates


def _ray_static_selection_chip(model, kernel, data):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    group = kernel.G
    inputs, = kernel.batches(data)
    # The kernel packs G environments per partition, so the batch holds 128 * G rows under
    # envs_per_partition=G. The inputs are passed to the launch as uploaded (the geometry tables are
    # broadcast from one row); the outputs are 128 * G rows read back as partition rows (128, G, 1, 1).
    state = _device.DeviceData(128 * group, np.float32, {}, {}, {}, envs_per_partition=group)
    for name, array in zip(kernel.reads, inputs, strict=True):
        state.fields[name] = (array.shape[1:], array.dtype)
        state.tensors[name] = [_device._upload_batch(array, name, None)]
    for name, dtype in zip(kernel.writes, (np.float32, np.int32), strict=True):
        state.fields[name] = ((1, 1), np.dtype(dtype))
        state.tensors[name] = [None]
    launches = []
    _device._launch(model, state, kernel, launches)
    assert len(launches) == 1 and launches[0]['executed'] == 'chip'
    fields = _testing.resident_view(model, state).read(*kernel.writes)
    return tuple(fields[name].reshape(128, group, 1, 1)[:len(POINTS), :data.nenv, 0, 0].T
                 for name in kernel.writes)


@pytest.fixture(scope='module')
def ray_static_selection_results():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    mjm = mj.MjModel.from_xml_string(RAY_STATIC_SELECTION_XML)
    np.testing.assert_array_equal(mjm.geom_group, [0, 1, 2])
    np.testing.assert_array_equal(mjm.body_weldid[mjm.geom_bodyid], [0, 0, 2])
    base = loader.put_model(mjm)
    devices = {static: replace(base.cast(np.float32)) for static in (True, False)}
    runs = {}
    for dtype in (np.float64, np.float32):
        model = base.cast(dtype)
        frames = {name: [(0, 7), pose, (0, -1)] for name, pose in POSES.items()}
        frames['single'] = [POSES['between']]
        for name, poses in frames.items():
            data = _ray_static_selection_frame(mjm, model, poses, dtype)
            for static in (True, False):
                reference = _ray_static_selection_reference(mjm, data, static)
                cpu = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, flg_static=static)
                assert cpu[0].dtype == dtype
                _check(cpu, reference, dtype)
                actual = cpu
                if dtype == np.float32:
                    kernel = ray.build(model, G=3, nenv=data.nenv, nray=len(POINTS), flg_static=static)
                    actual = _ray_static_selection_chip(devices[static], kernel, data)
                    assert actual[0].dtype == dtype
                    _check(actual, reference, dtype)
                    _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu[0]})
                runs[dtype, name, static] = actual, reference
    return runs


@pytest.mark.parametrize('name', POSES)
@pytest.mark.parametrize('static', [True, False])
def test_selection(ray_static_selection_results, name, static):
    for dtype in (np.float64, np.float32):
        (distance, ids), reference = ray_static_selection_results[dtype, name, static]
        baseline = ray_static_selection_results[dtype, 'between', static][0]
        for field, original in zip((distance, ids), baseline, strict=True):
            np.testing.assert_array_equal(field[[0, 2]], original[[0, 2]])
        enabled = ray_static_selection_results[dtype, name, True][1][2]
        np.testing.assert_array_equal(reference[2][..., MOVING], enabled[..., MOVING])
        if not static:
            np.testing.assert_array_equal(reference[2][..., :MOVING], -1)
            if name == 'away':
                np.testing.assert_array_equal(ids[1], -1)
                np.testing.assert_array_equal(distance[1], -1)
        if name != 'tie' or not static:
            winner = MOVING if name != 'away' else -1
            if static and name not in ('near', 'tie'):
                winner = RAY_STATIC_SELECTION_FRONT
            assert ids[1, 0] == winner
        assert ids[1, 2] == (BACK if static else -1)


@pytest.mark.parametrize('static', [True, False])
def test_isolated_environment(ray_static_selection_results, static):
    for dtype in (np.float64, np.float32):
        single = ray_static_selection_results[dtype, 'single', static][0]
        batch = ray_static_selection_results[dtype, 'between', static][0]
        for field, original in zip(single, batch, strict=True):
            np.testing.assert_array_equal(field[0], original[1])


def test_rounded_tie_ray_static_selection(ray_static_selection_results):
    (distance, ids), reference = ray_static_selection_results[np.float32, 'tie', True]
    assert reference[2][1, 0, RAY_STATIC_SELECTION_FRONT] == reference[2][1, 0, MOVING] > 0
    assert ray_static_selection_results[np.float64, 'tie', True][0][1][1, 0] == MOVING
    for geom in (RAY_STATIC_SELECTION_FRONT, MOVING):
        alternate = ids.copy()
        alternate[1, 0] = geom
        _check((distance, alternate), reference, np.float32)


@pytest.mark.parametrize('wrong', [RAY_STATIC_SELECTION_FRONT, BACK, -1], ids=['keep-world', 'keep-welded', 'drop-moving'])
def test_reject_wrong_selection(ray_static_selection_results, wrong):
    (distance, ids), reference = ray_static_selection_results[np.float32, 'far', False]
    corrupted = ids.copy()
    corrupted[1, 0] = wrong
    with pytest.raises(AssertionError):
        _check((distance, corrupted), reference, np.float32)


ENVS, PARTIAL_RAY_UPDATES_WIDTH, STRIDE = 4, 137, 256
PATCHES = (
    ('ray_pnt', {0: [136, 6, 125, 0, 130, 128], 3: [134, 4, 129, 10]}),
    ('ray_vec', {1: [135, 8, 127, 3, 128], 3: [131, 4, 127, 136]}),
)


def _frames(base):
    lanes = np.arange(PARTIAL_RAY_UPDATES_WIDTH)
    pattern = np.array([0, 3, 1, 6])[lanes % 4]
    points = base.ray_pnt[:, pattern].copy()
    points[..., 2] += (lanes + 17 * np.arange(ENVS)[:, None]) / 257
    data = base.replace(ray_pnt=points, ray_vec=base.ray_vec[:, pattern])
    yield data, None, np.zeros((ENVS, PARTIAL_RAY_UPDATES_WIDTH), bool)
    for name, changes in PATCHES:
        mask = np.zeros((ENVS, PARTIAL_RAY_UPDATES_WIDTH), bool)
        values = getattr(data, name).copy()
        for env, lanes in changes.items():
            mask[env, lanes] = True
            if name == 'ray_pnt':
                values[env, lanes, 0] = [1.5 if lane in (0, 128) else -.25 for lane in lanes]
                values[env, lanes, 2] += .75
            else:
                values[env, lanes, 2] *= -1
        data = data.replace(**{name: values})
        yield data, name, mask


def _stage(kernel, data):
    from neuron_sim.runtime import device as _device

    state = _device.DeviceData(ENVS * STRIDE, np.float32, {}, {}, {})
    for name, batches in zip(kernel.reads, zip(*kernel.batches(data), strict=True), strict=True):
        state.fields[name] = batches[0].shape[1:], batches[0].dtype
        state.tensors[name] = [_device._upload_batch(batch, name, None) for batch in batches]
    for name, dtype in zip(kernel.writes, (np.float32, np.int32), strict=True):
        state.fields[name] = (1, 1, 1), np.dtype(dtype)
        state.tensors[name] = [None] * (state.nenv // 128)
    return state


def _patch(state, data, name, changes):
    from neuron_sim.runtime import device as _device

    coords = [(env, lane) for env, lanes in changes.items() for lane in lanes]
    rows = np.array([env * STRIDE + lane for env, lane in coords])
    values = np.stack([getattr(data, name)[coord] for coord in coords])[:, None, None, :]
    events = []
    with pytest.MonkeyPatch.context() as patch:
        observe(patch, events)
        _device.write(state, name, rows, values, Recorder())
    assert events == [('in', id(state.tensors[name][row // 128].tensor_ref), 12, int(row % 128) * 12)
                      for row in rows]
    return [dict(env=env, ray=lane, batch=int(row // 128), offset=event[3], size=event[2], value=value.tolist())
            for (env, lane), row, event, value in zip(coords, rows, events, values[:, 0, 0], strict=True)]


def _launch(model, kernel, state):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    launches = []
    _device._launch(model, state, kernel, launches)
    assert len(launches) == state.nenv // 128
    assert all(item['executed'] == 'chip' and item['kernel'] == 'ray' for item in launches)
    fields = _testing.resident_view(model, state).read(*kernel.writes)
    return tuple(fields[name].reshape(ENVS, STRIDE)[:, :PARTIAL_RAY_UPDATES_WIDTH] for name in kernel.writes)


def _check_region(actual, reference, mask):
    assert mask.any()
    mixed._check(tuple(field[mask] for field in actual), tuple(field[mask] for field in reference), actual[0].dtype)


def _measure(dtype):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    mjm, model, base = mixed._scene(ENVS, dtype)
    results, report = [], []
    for phase, (data, name, mask) in enumerate(_frames(base)):
        reference = mixed._reference(mjm, data, None)
        cpu = numpy_ref.run(model, data)
        actual = cpu.ray_dist, cpu.ray_geomid
        mixed._check(actual, reference, dtype)
        if dtype == np.float32:
            writes = []
            if phase == 0:
                kernel = ray.build(model, G=1, nenv=ENVS, nray=PARTIAL_RAY_UPDATES_WIDTH)
                state = _stage(kernel, data)
            else:
                writes = _patch(state, data, name, PATCHES[phase - 1][1])
            actual = _launch(model, kernel, state)
            if phase == 0:
                refs = [[tensor.tensor_ref for tensor in group] for group in state.tensors.values()]
            for group, saved in zip(state.tensors.values(), refs, strict=True):
                assert all(tensor.tensor_ref is ref for tensor, ref in zip(group, saved, strict=True))
            for batch, args in enumerate(kernel.batches(data)):
                for field, expected in zip(kernel.reads, args, strict=True):
                    assert state.tensors[field][batch].numpy().tobytes() == expected.tobytes(), (field, batch)
            mixed._check(actual, reference, dtype)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu.ray_dist})
            if phase:
                fresh = _launch(model, kernel, _stage(kernel, data))
                mixed._check(fresh, reference, dtype)
                _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': fresh[0]})
            for row in writes:
                coord = row['env'], row['ray']
                row['result'] = [float(actual[0][coord]), int(actual[1][coord])]
            report.append(dict(field=name, writes=writes, resident_launches=len(refs[0]),
                               fresh_launches=len(refs[0]) if phase else 0,
                               hits=(actual[1] >= 0).sum(axis=1).tolist(),
                               max_abs_vs_c=float(abs(actual[0] - reference[0]).max()),
                               max_abs_vs_reference=float(abs(actual[0] - cpu.ray_dist).max()),
                               max_abs_vs_fresh=float(abs(actual[0] - fresh[0]).max()) if phase else None))
        results.append((actual, reference, mask))
    return results, report


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def partial_ray_updates_sequence(request):
    return _measure(request.param)[0]


@pytest.mark.parametrize('phase', [1, 2])
def test_updated(partial_ray_updates_sequence, phase):
    actual, reference, mask = partial_ray_updates_sequence[phase]
    _check_region(actual, reference, mask)
    old = partial_ray_updates_sequence[phase - 1][1][0]
    assert np.all(reference[0][mask] != old[mask])
    assert np.any((old < 0) & (reference[0] >= 0))


@pytest.mark.parametrize('phase', [1, 2])
def test_retained(partial_ray_updates_sequence, phase):
    actual, reference, mask = partial_ray_updates_sequence[phase]
    previous = partial_ray_updates_sequence[phase - 1][0]
    for keep in (~mask & mask.any(axis=1)[:, None], np.broadcast_to(~mask.any(axis=1)[:, None], mask.shape)):
        _check_region(actual, reference, keep)
        np.testing.assert_array_equal(actual[0][keep], previous[0][keep])
        unique = keep & (np.sum(reference[2] == reference[0][..., None], axis=-1) == 1)
        np.testing.assert_array_equal(actual[1][unique], previous[1][unique])


@pytest.mark.parametrize('phase', [1, 2])
def test_batch_boundary(partial_ray_updates_sequence, phase):
    actual, reference, mask = partial_ray_updates_sequence[phase]
    for selected in (mask, ~mask):
        _check_region(actual, reference, selected & (np.arange(PARTIAL_RAY_UPDATES_WIDTH) >= 128))
    _check_region(actual, reference, np.broadcast_to(np.isin(np.arange(PARTIAL_RAY_UPDATES_WIDTH), [127, 128, 136]), mask.shape))


def test_winners_and_tie(partial_ray_updates_sequence):
    (distance, chosen), reference, _ = partial_ray_updates_sequence[0]
    np.testing.assert_array_equal(chosen[:3, 0], [mixed.BOX, mixed.MESH, mixed.TERRAIN])
    assert np.all(reference[2][:3, 0] > 0)
    assert reference[2][3, 0, mixed.TERRAIN] == reference[2][3, 0, mixed.BOX] == reference[0][3, 0]
    alternate = chosen.copy()
    alternate[3, 0] = mixed.BOX
    if distance.dtype == np.float32:
        mixed._check((distance, alternate), reference, distance.dtype)
    else:
        with pytest.raises(AssertionError, match='C identity'):
            mixed._check((distance, alternate), reference, distance.dtype)


@pytest.mark.parametrize('fault', ['omitted', 'neighbor', 'stale_distance'])
def test_reject_corruption(partial_ray_updates_sequence, fault):
    old = partial_ray_updates_sequence[0][0]
    actual, reference, _ = partial_ray_updates_sequence[1]
    distance, chosen = (field.copy() for field in actual)
    if fault == 'omitted':
        distance[0, 130], chosen[0, 130] = old[0][0, 130], old[1][0, 130]
    elif fault == 'neighbor':
        distance[1, 6], chosen[1, 6] = distance[0, 6], chosen[0, 6]
    else:
        assert chosen[0, 136] == old[1][0, 136] >= 0
        distance[0, 136] = old[0][0, 136]
    with pytest.raises(AssertionError):
        mixed._check((distance, chosen), reference, distance.dtype)


RAY_EXCLUSION_ROUNDTRIP_XML = """<mujoco>
  <asset><mesh name="cap" vertex="-1.5 -1 0  1.5 -1 0  0 1 0  0 0 -1"/></asset>
  <worldbody>
    <body name="front"><joint type="slide" axis="0 0 1"/>
      <geom type="box" group="0" pos="-.5 0 4" size="1 1 .25"/>
    </body>
    <body name="middle"><joint type="slide" axis="0 0 1"/>
      <geom type="mesh" group="1" mesh="cap" pos=".5 0 2"/>
      <geom type="box" group="2" pos="-1 .75 4" size=".125 .125 .25"/>
    </body>
    <body name="rear"><joint type="slide" axis="0 0 1"/>
      <geom type="box" group="3" pos=".5 0 0" size=".75 1 .25"/>
    </body>
  </worldbody>
</mujoco>"""
RAY_EXCLUSION_ROUNDTRIP_FRONT, MIDDLE, RAY_EXCLUSION_ROUNDTRIP_REAR = 1, 2, 3
PHASES = {'initial': -1, 'exclude_front': RAY_EXCLUSION_ROUNDTRIP_FRONT, 'exclude_middle': MIDDLE, 'restore': -1}


def _ray_exclusion_roundtrip_scene(dtype):
    mjm = mj.MjModel.from_xml_string(RAY_EXCLUSION_ROUNDTRIP_XML)
    np.testing.assert_array_equal(mjm.geom_bodyid, [RAY_EXCLUSION_ROUNDTRIP_FRONT, MIDDLE, MIDDLE, RAY_EXCLUSION_ROUNDTRIP_REAR])
    np.testing.assert_array_equal(mjm.geom_group, np.arange(mjm.ngeom))
    source = mj.MjData(mjm)
    source.qpos[:] = (0, 2**-28, .123456789)
    mj.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    points = np.empty((1, NRAY, 3), dtype)
    points[0, :, 0] = np.resize([0, -1, 1.5, 3, 1, 0, -.125, .25], NRAY)
    points[0, :, 1] = -.5
    points[0, :, 2] = 7 + np.arange(NRAY) / 113
    points[0, 5] = (-1, .75, 7)
    vectors = np.zeros_like(points)
    vectors[..., 2] = -1
    vectors[0, 6] = (.0123456789, -.0212345678, -1.23456789)
    points[0, 128:] = points[0, :3]
    return mjm, model, data.replace(ray_pnt=points, ray_vec=vectors)


def _expected(mjm, data, exclude):
    enabled = np.zeros(6, np.uint8)
    enabled[mjm.geom_group] = mjm.geom_bodyid != exclude
    depth, ids, candidates = _reference(mjm, data, enabled)
    source = mj.MjData(mjm)
    source.geom_xpos[:] = data.geom_xpos[0]
    source.geom_xmat[:] = data.geom_xmat[0].reshape(-1, 9)
    selected = np.empty(1, np.int32)
    for lane, (point, vector) in enumerate(zip(data.ray_pnt[0], data.ray_vec[0], strict=True)):
        distance = mj.mj_ray(mjm, source, point.astype(float), vector.astype(float), None, True, exclude, selected)
        assert (distance, selected[0]) == (depth[0, lane], ids[0, lane])
    return depth, ids, candidates


@pytest.fixture(scope='module')
def ray_exclusion_roundtrip_sequence():
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.ray import kernel as ray

    mjm, model, data = _ray_exclusion_roundtrip_scene(np.float32)
    state = _resident(ray.build(model), data)
    launch_models = {exclude: replace(model) for exclude in set(PHASES.values())}
    results = {}
    for phase, exclude in PHASES.items():
        kernel = ray.build(model, nenv=1, nray=NRAY, bodyexclude=exclude)
        launches = []
        _device._launch(launch_models[exclude], state, kernel, launches)
        assert [(item['executed'], item['nenv']) for item in launches] == [('chip', 128), ('chip', 3)]
        actual = tuple(_device.read_field(state, name).reshape(1, NRAY) for name in kernel.writes)
        results[phase] = actual, _expected(mjm, data, exclude)
    return model, data, results


@pytest.mark.parametrize('phase', PHASES)
def test_chip_vs_c_ray_exclusion_roundtrip(ray_exclusion_roundtrip_sequence, phase):
    from tests.support import kernel_contract_checks as _testing

    model, data, results = ray_exclusion_roundtrip_sequence
    actual, reference = results[phase]
    assert actual[0].dtype == np.float32
    _check(actual, reference, np.float32)
    cpu = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, bodyexclude=PHASES[phase])
    _check(cpu, reference, np.float32)
    _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu[0]})
    for field in actual:
        np.testing.assert_array_equal(field[0, :3], field[0, 128:])


def test_float64_vs_c_ray_exclusion_roundtrip():
    mjm, model, data = _ray_exclusion_roundtrip_scene(np.float64)
    for exclude in PHASES.values():
        actual = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, bodyexclude=exclude)
        assert actual[0].dtype == np.float64
        _check(actual, _expected(mjm, data, exclude), np.float64)


def test_reselection_and_restore(ray_exclusion_roundtrip_sequence):
    _, _, results = ray_exclusion_roundtrip_sequence
    original, (_, _, candidates) = results['initial']
    front, middle = results['exclude_front'][0], results['exclude_middle'][0]
    assert 0 < candidates[0, 0, 0] < candidates[0, 0, 1] < candidates[0, 0, 3]
    np.testing.assert_array_equal(candidates[0, 1:4] >= 0, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(original[1][0, :5], [0, 0, 1, -1, 1])
    np.testing.assert_array_equal(front[1][0, :6], [1, -1, 1, -1, 1, 2])
    np.testing.assert_array_equal(middle[1][0, :6], [0, 0, -1, -1, 3, 0])
    restored = results['restore'][0]
    np.testing.assert_array_equal(original[0], restored[0])
    unique_or_miss = np.arange(NRAY) != 5
    np.testing.assert_array_equal(original[1][:, unique_or_miss], restored[1][:, unique_or_miss])


def test_rounded_tie_ray_exclusion_roundtrip(ray_exclusion_roundtrip_sequence):
    _, _, results = ray_exclusion_roundtrip_sequence
    (distance, ids), reference = results['initial']
    assert reference[2][0, 5, 0] == reference[2][0, 5, 2] > 0
    for geom in (0, 2):
        alternate = ids.copy()
        alternate[0, 5] = geom
        _check((distance, alternate), reference, np.float32)


def test_reject_excluded_tie_ray_exclusion_roundtrip(ray_exclusion_roundtrip_sequence):
    _, _, results = ray_exclusion_roundtrip_sequence
    (distance, ids), reference = results['exclude_middle']
    wrong = ids.copy()
    wrong[0, 5] = 2
    with pytest.raises(AssertionError, match='not nearest'):
        _check((distance, wrong), reference, np.float32)


def test_reject_previous_exclusion(ray_exclusion_roundtrip_sequence):
    _, _, results = ray_exclusion_roundtrip_sequence
    with pytest.raises(AssertionError, match='hit mask'):
        _check(results['exclude_front'][0], results['exclude_middle'][1], np.float32)


def test_reject_filter_after_min_ray_exclusion_roundtrip(ray_exclusion_roundtrip_sequence):
    _, _, results = ray_exclusion_roundtrip_sequence
    distance, ids = results['initial'][0]
    wrong = tuple(np.where(ids == 0, -1, field) for field in (distance, ids))
    with pytest.raises(AssertionError, match='hit mask'):
        _check(wrong, results['exclude_front'][1], np.float32)


def test_reject_stale_miss_id(ray_exclusion_roundtrip_sequence):
    _, _, results = ray_exclusion_roundtrip_sequence
    (distance, ids), reference = results['exclude_middle']
    wrong = ids.copy()
    wrong[0, -1] = results['exclude_front'][0][1][0, -1]
    with pytest.raises(AssertionError):
        _check((distance, wrong), reference, np.float32)


RAY_ZERO_HIT_XML = """<mujoco><worldbody>
  <geom type="plane" size="2 2 .1" group="0"/>
  <geom type="sphere" size="1" pos="0 0 -1" group="1"/>
</worldbody></mujoco>"""
DELTA = 2**-18
RAY_ZERO_HIT_WIDTHS = (128, 17, 128, 17, 128)
FAULTS = ('positive_only', 'ignore_valid', 'stale_pair', 'stale_id', 'stale_dist', 'wrong_geom', 'bad_sentinel')


class RayProbe(Probe):
    def __init__(self, kernel):
        from neuron_sim.runtime import device as _device

        super().__init__(kernel)
        key = (_device.__name__, kernel.segment, kernel.G, kernel.shapes, kernel.dtypes)
        self.executables = {key: self.executable}

    def cache(self, key, factory):
        from neuron_sim.runtime import device as _device

        kernel = self.kernel
        assert key == (_device.__name__, kernel.segment, kernel.G, kernel.shapes, kernel.dtypes)
        if key not in self.executables:
            self.executables[key] = factory()
        return self.executables[key]


def _plane(offset, sign):
    return (-1.5, 0, offset), (0, 0, sign)


def _sphere(offset, sign):
    return (1 + offset, 0, -1), (sign, 0, 0)


def _requests(base):
    plane = [_plane(DELTA, -1), _plane(0, 1), _plane(0, -1), _plane(-DELTA, -1), _plane(DELTA, -1)]
    sphere = [_sphere(-DELTA, 1), _sphere(DELTA, 1), _sphere(0, 1), _sphere(DELTA, 1), _sphere(DELTA, -1)]
    switched = [sphere[4], plane[1], plane[2], sphere[1], sphere[0]]
    controls = [surface(offset, sign) for surface in (_plane, _sphere)
                for offset in (0, DELTA, -DELTA) for sign in (-1, 1)]
    controls += [((0, 0, 0), (0, 0, -1)), ((3, 0, 1), (0, 0, -1)), _sphere(2**-28, 1)]
    for width, first, second, third in zip(RAY_ZERO_HIT_WIDTHS, plane, sphere, switched, strict=True):
        rays = [first, second, third] + controls * ((width + len(controls) - 1) // len(controls))
        points, vectors = np.asarray(rays[:width], dtype=base.dtype).transpose(1, 0, 2)
        yield base.replace(ray_pnt=points[None], ray_vec=vectors[None])


def _ray_zero_hit_chip(probe, state, inputs):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    kernel = probe.kernel
    ports, = kernel.batches(inputs)
    for name, array in zip(kernel.reads, ports, strict=True):
        state.fields[name] = (array.shape[1:], array.dtype)
        state.tensors[name] = [_device._upload_batch(array, name, None)]
    previous = [state.tensors[name][0] for name in kernel.writes]
    events = []
    _device._launch(probe, state, kernel, events)
    event, = events
    assert event['executed'] == 'chip'
    for name, old in zip(kernel.writes, previous, strict=True):
        assert old is None or state.tensors[name][0] is old
    fields = _testing.resident_view(probe, state).read(*kernel.writes)
    width = inputs.ray_pnt.shape[1]
    outputs = tuple(fields[name].reshape(1, 128) for name in kernel.writes)
    for field in outputs:
        np.testing.assert_array_equal(field[:, width:], -1)
    return tuple(field[:, :width].copy() for field in outputs), event['seconds'] * 1e6


def _verify(result, reference):
    distance, chosen = result
    depth, ids, _ = reference
    _check(result, reference, distance.dtype)
    np.testing.assert_array_equal(chosen >= 0, ids >= 0)
    np.testing.assert_array_equal(distance == 0, depth == 0)


def _ray_zero_hit_run(dtype):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    mjm = mj.MjModel.from_xml_string(RAY_ZERO_HIT_XML)
    model = loader.put_model(mjm).cast(dtype)
    source = mj.MjData(mjm)
    mj.mj_kinematics(mjm, source)
    base = loader.put_data(mjm, [source], model, dtype)
    records = []
    report = {'dtype': np.dtype(dtype).name, 'steps': []}
    if dtype == np.float32:
        kernel = ray.build(model, G=1)
        probe = RayProbe(kernel)
        state = _device.DeviceData(128, dtype, {}, {}, {})
        for name, kind in zip(kernel.writes, (np.float32, np.int32), strict=True):
            state.fields[name] = ((1, 1, 1), np.dtype(kind))
            state.tensors[name] = [None]
        report.update(target='trn2', core=0, backend='nrtpy', resources=probe.stats,
                      kernel='ray.build', G=kernel.G, shared_output_buffers=True)
    for inputs in _requests(base):
        reference = _reference(mjm, inputs, None)
        cpu = numpy_ref.run(model, inputs)
        result = cpu.ray_dist, cpu.ray_geomid
        _verify(result, reference)
        step = {'width': inputs.ray_pnt.shape[1]}
        if dtype == np.float32:
            result, elapsed = _ray_zero_hit_chip(probe, state, inputs)
            _verify(result, reference)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': result[0]}, {'ray_dist': cpu.ray_dist})
            step.update(chip_us=elapsed, padded_misses=128 - step['width'],
                        max_abs_vs_reference=float(abs(result[0] - cpu.ray_dist).max()))
        distance, chosen = result
        assert distance.dtype == dtype
        step.update(probe_dist=distance[0, :3].tolist(), probe_id=chosen[0, :3].tolist(),
                    misses=int((chosen == -1).sum()), zeros=int((distance == 0).sum()),
                    max_abs_vs_c=float(abs(distance - reference[0]).max()))
        report['steps'].append(step)
        records.append((result, reference))
    return records, report


def _same_slot(sequence, lane):
    distances = np.array([result[0][0, lane] for result, _ in sequence])
    assert np.all((distances[[0, 4]] > 0) & (distances[[0, 4]] < 2 * DELTA))
    np.testing.assert_array_equal(distances[1:4], [-1, 0, -1])
    if lane == 2:
        assert sequence[0][0][1][0, lane] != sequence[2][0][1][0, lane]


def _controls(sequence):
    initial, reference = sequence[0]
    np.testing.assert_array_equal(reference[2][0, 15], [0, 0])
    assert reference[1][0, 16] == -1
    assert reference[1][0, 17] == (1 if initial[0].dtype == np.float32 else -1)
    for result, _ in sequence[1:]:
        for current, original in zip(result, initial, strict=True):
            np.testing.assert_array_equal(current[:, 3:], original[:, 3:current.shape[1]])


def _zero_tie(sequence):
    result, reference = sequence[0]
    distance, chosen = (field.copy() for field in result)
    chosen[0, 15] = 1 - reference[1][0, 15]
    if distance.dtype == np.float32:
        _verify((distance, chosen), reference)
    else:
        with pytest.raises(AssertionError, match='C identity'):
            _verify((distance, chosen), reference)


def _reject_fault(sequence, fault):
    index = 2 if fault in ('positive_only', 'wrong_geom') else 1
    result, reference = sequence[index]
    distance, chosen = (field.copy() for field in result)
    old_distance, old_id = sequence[0][0]
    if fault == 'positive_only':
        chosen[distance <= 0] = -1
        distance[distance <= 0] = -1
    elif fault == 'ignore_valid':
        distance[0, 0], chosen[0, 0] = 0, 0
    elif fault == 'wrong_geom':
        chosen[0, 2] = old_id[0, 2]
    elif fault == 'bad_sentinel':
        distance[0, 16] = -2
    else:
        if fault != 'stale_dist':
            chosen[0, 1] = old_id[0, 1]
        if fault != 'stale_id':
            distance[0, 1] = old_distance[0, 1]
    with pytest.raises(AssertionError):
        _verify((distance, chosen), reference)


def test_chip_sequence():
    """Keep all launches on one worker: the assigned core is process-exclusive."""
    sequence, _ = _ray_zero_hit_run(np.float32)
    for lane in range(3):
        _same_slot(sequence, lane)
    _controls(sequence)
    _zero_tie(sequence)
    for fault in FAULTS:
        _reject_fault(sequence, fault)


@pytest.fixture(scope='module')
def cpu_sequence():
    return _ray_zero_hit_run(np.float64)[0]


@pytest.mark.parametrize('lane', [0, 1, 2], ids=['plane', 'sphere', 'change_geom'])
def test_same_slot(cpu_sequence, lane):
    _same_slot(cpu_sequence, lane)


def test_controls(cpu_sequence):
    _controls(cpu_sequence)


def test_zero_tie(cpu_sequence):
    _zero_tie(cpu_sequence)


@pytest.mark.parametrize('fault', FAULTS)
def test_reject_fault(cpu_sequence, fault):
    _reject_fault(cpu_sequence, fault)


RAY_SPLIT_QUERY_WIDTH = 137
INTERVALS = np.split(np.arange(RAY_SPLIT_QUERY_WIDTH), [11, 114])
SCHEDULES = ((0, 1, 2), (1, 0, 2))


def _wide(base):
    source = np.resize(np.arange(8), RAY_SPLIT_QUERY_WIDTH)
    points = base.ray_pnt[:, source].copy()
    lanes = np.flatnonzero(source != 2)
    points[:, lanes, 2] += lanes / 256
    return base.replace(ray_pnt=points, ray_vec=base.ray_vec[:, source])


def _ray_split_query_run(model, data):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    width = data.ray_pnt.shape[1]
    cpu = numpy_ref.run(model, data)
    if data.dtype == np.float64:
        return cpu.ray_dist, cpu.ray_geomid
    kernel = ray.build(model, G=1, nenv=1, nray=width)
    result = _chip(model, kernel, data)
    _testing.assert_kernel_fields('ray', '*', {'ray_dist': result[0]}, {'ray_dist': cpu.ray_dist})
    return result


def _packed(parts):
    indices = np.concatenate([ids for ids, _ in parts])
    fields = zip(*(result for _, result in parts), strict=True)
    return indices, tuple(np.concatenate(chunks, axis=1) for chunks in fields)


def _join(parts):
    indices, fields = _packed(parts)
    inverse = np.argsort(indices)
    np.testing.assert_array_equal(indices[inverse], np.arange(RAY_SPLIT_QUERY_WIDTH), err_msg='ray coverage')
    return tuple(field[:, inverse] for field in fields)


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def queries(request):
    mjm, model, base = mixed._scene(len(mixed.POSES), request.param)
    cases = {}
    for env in (0, 1, 5):
        data = _wide(_environment(base, env))
        reference = mixed._reference(mjm, data, None)
        full = _ray_split_query_run(model, data)
        mixed._check(full, reference, request.param)
        runs = []
        for schedule in SCHEDULES:
            parts = []
            for index in schedule:
                ids = np.roll(INTERVALS[index], index + 3)
                inputs = data.replace(ray_pnt=data.ray_pnt[:, ids], ray_vec=data.ray_vec[:, ids])
                result = _ray_split_query_run(model, inputs)
                assert all(field.shape == (1, len(ids)) for field in result)
                parts.append((ids, result))
            runs.append(parts)
        cases[env] = reference, full, runs
    return cases


@pytest.mark.parametrize('env', [0, 1, 5])
@pytest.mark.parametrize('schedule', [0, 1])
def test_split_matches_full(queries, env, schedule):
    reference, full, runs = queries[env]
    distance, chosen = _join(runs[schedule])
    assert distance.dtype == full[0].dtype
    mixed._check((distance, chosen), reference, distance.dtype)
    np.testing.assert_array_equal(distance, full[0])
    np.testing.assert_array_equal(chosen >= 0, full[1] >= 0)
    for ids in (*INTERVALS, np.arange(128, RAY_SPLIT_QUERY_WIDTH)):
        hit = chosen[0, ids] >= 0
        assert hit.any() and not hit.all()


def test_rounded_tie_ray_split_query(queries):
    reference, _, runs = queries[5]
    distance, chosen = _join(runs[1])
    if distance.dtype == np.float32:
        assert reference[1][0, 0] == mixed.TERRAIN
        for candidate in (mixed.BOX, mixed.TERRAIN):
            chosen[0, 0] = candidate
            mixed._check((distance, chosen), reference, distance.dtype)
    else:
        assert reference[1][0, 0] == mixed.BOX
        chosen[0, 0] = mixed.TERRAIN
        with pytest.raises(AssertionError, match='C identity'):
            mixed._check((distance, chosen), reference, distance.dtype)


def test_reject_duplicate_occurrence(queries):
    _, _, runs = queries[0]
    (ids, result), *rest = runs[0]
    repeated = ids.copy()
    repeated[-1] = repeated[0]
    with pytest.raises(AssertionError, match='ray coverage'):
        _join([(repeated, result), *rest])


@pytest.mark.parametrize('fault', ['stale_tail', 'append', 'forward_map', 'miss_dist', 'miss_id', 'wrong_geom'])
def test_reject_bad_join(queries, fault):
    reference, _, runs = queries[0]
    parts = runs[1]
    distance, chosen = _join(parts)
    if fault == 'stale_tail':
        (wide, old), (short, _), (last, _) = parts
        assert len(wide) > len(last) > len(short)
        tail = slice(len(short), len(last))
        for field, stale in zip((distance, chosen), old, strict=True):
            field[:, last[tail]] = stale[:, tail]
    elif fault in ('append', 'forward_map'):
        order, (distance, chosen) = _packed(parts)
        if fault == 'forward_map':
            distance, chosen = distance[:, order], chosen[:, order]
    elif fault == 'miss_dist':
        distance[chosen < 0] = -2
    elif fault == 'miss_id':
        chosen[distance < 0] = mixed.BOX
    else:
        chosen[chosen == mixed.BOX] = mixed.TERRAIN
    with pytest.raises(AssertionError):
        mixed._check((distance, chosen), reference, distance.dtype)


SIZE = 8
BASE = np.arange(SIZE)
RAY_AXIS_IDENTITY_ENVS = np.array([3, 6, 0, 5, 7, 1, 4, 2])
RAYS = np.array([5, 2, 7, 1, 0, 6, 3, 4])
ORDERS = {'base': (BASE, BASE), 'env': (RAY_AXIS_IDENTITY_ENVS, BASE), 'ray': (BASE, RAYS),
          'both': (RAY_AXIS_IDENTITY_ENVS, RAYS), 'reveal': (RAY_AXIS_IDENTITY_ENVS, RAYS)}


def _ray_axis_identity_scene(dtype):
    mjm, model, data = mixed._scene(SIZE, dtype)
    rows = BASE[:, None]
    columns = (BASE + rows) % SIZE
    points = data.ray_pnt[rows, columns]
    vectors = data.ray_vec[rows, columns]
    vectors *= np.exp2((2 * rows + BASE) % 3 - 1)[..., None]
    rotations = data.geom_xmat.copy()
    rotations[6:, mixed.BOX] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    return mjm, model, data.replace(ray_pnt=points, ray_vec=vectors, geom_xmat=rotations)


def _ray_axis_identity_chip(model, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.render.core.ray import kernel as ray

    kernel = ray.build(model, G=1, nenv=SIZE, nray=SIZE)
    batches = list(kernel.batches(data))
    assert len(batches) == SIZE
    state = _device.DeviceData(128 * SIZE, np.float32, {}, {}, {})
    for name, tiles in zip(kernel.reads, zip(*batches, strict=True), strict=True):
        state.fields[name] = (tiles[0].shape[1:], tiles[0].dtype)
        state.tensors[name] = [_device._upload_batch(tile, name, None) for tile in tiles]
    for name, dtype in zip(kernel.writes, (np.float32, np.int32), strict=True):
        state.fields[name] = ((1, 1, 1), np.dtype(dtype))
        state.tensors[name] = [None] * SIZE
    launches = []
    _device._launch(model, state, kernel, launches)
    assert [entry['executed'] for entry in launches] == ['chip'] * SIZE
    return tuple(_device.read_field(state, name).reshape(SIZE, 128)[:, :SIZE] for name in kernel.writes)


def _ray_axis_identity_restore(result, envs, rays):
    index = np.ix_(np.argsort(envs), np.argsort(rays))
    return tuple(field[index] for field in result)


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def ray_axis_identity_sequence(request):
    from tests.support import kernel_contract_checks as _testing

    dtype = request.param
    mjm, model, data = _ray_axis_identity_scene(dtype)
    reference = mixed._reference(mjm, data, None)
    results = {}
    for phase, (envs, rays) in ORDERS.items():
        if phase == 'reveal':
            positions = data.geom_xpos.copy()
            positions[0, mixed.BOX, 0] += 8
            data = data.replace(geom_xpos=positions)
            reference = mixed._reference(mjm, data, None)
        index = np.ix_(envs, rays)
        inputs = data.replace(geom_xpos=data.geom_xpos[envs], geom_xmat=data.geom_xmat[envs],
                              ray_pnt=data.ray_pnt[index], ray_vec=data.ray_vec[index])
        cpu = numpy_ref.run(model, inputs)
        actual = (cpu.ray_dist, cpu.ray_geomid)
        raw_reference = mixed._reference(mjm, inputs, None)
        mixed._check(actual, raw_reference, dtype)
        if dtype == np.float32:
            actual = _ray_axis_identity_chip(model, inputs)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu.ray_dist})
            mixed._check(actual, raw_reference, dtype)
        assert actual[0].dtype == dtype
        results[phase] = actual, reference
    return results


@pytest.mark.parametrize('phase', ORDERS)
def test_inverse_identity(ray_axis_identity_sequence, phase):
    raw, reference = ray_axis_identity_sequence[phase]
    actual = _ray_axis_identity_restore(raw, *ORDERS[phase])
    mixed._check(actual, reference, actual[0].dtype)
    assert not np.array_equal(reference[1], reference[1].T)
    assert np.all(np.any(reference[1] == -1, axis=1))


def test_reveal_runner_up(ray_axis_identity_sequence):
    before, (_, _, candidates) = ray_axis_identity_sequence['base']
    after = _ray_axis_identity_restore(ray_axis_identity_sequence['reveal'][0], *ORDERS['reveal'])
    terrain, mesh, box = candidates[0, 0]
    assert 0 < box < mesh < terrain
    assert before[1][0, 0] == mixed.BOX
    assert after[1][0, 0] == mixed.MESH
    assert after[0][0, 0] > before[0][0, 0]


def test_rounded_tie_ray_axis_identity(ray_axis_identity_sequence):
    (distance, chosen), reference = ray_axis_identity_sequence['base']
    cell = (5, 3)
    terrain, mesh, box = reference[2][cell]
    assert mesh > terrain
    if distance.dtype == np.float64:
        assert box < terrain and chosen[cell] == mixed.BOX
    else:
        assert box == terrain
        alternate = chosen.copy()
        for geom in (mixed.TERRAIN, mixed.BOX):
            alternate[cell] = geom
            mixed._check((distance, alternate), reference, distance.dtype)
        alternate[cell] = mixed.MESH
        with pytest.raises(AssertionError, match='not nearest'):
            mixed._check((distance, alternate), reference, distance.dtype)


@pytest.mark.parametrize('field', [0, 1], ids=['distance', 'geomid'])
@pytest.mark.parametrize('fault', ['transpose', 'env_only', 'ray_only'])
def test_reject_wrong_inverse(ray_axis_identity_sequence, field, fault):
    raw, reference = ray_axis_identity_sequence['both']
    restored = list(_ray_axis_identity_restore(raw, RAY_AXIS_IDENTITY_ENVS, RAYS))
    if fault == 'transpose':
        restored[field] = restored[field].T
    elif fault == 'env_only':
        restored[field] = _ray_axis_identity_restore(raw, RAY_AXIS_IDENTITY_ENVS, BASE)[field]
    else:
        restored[field] = _ray_axis_identity_restore(raw, BASE, RAYS)[field]
    with pytest.raises(AssertionError):
        mixed._check(restored, reference, restored[0].dtype)


BIDIRECTIONAL_RAY_ROOTS_XML = """<mujoco><worldbody>
  <geom type="sphere" group="0" pos="-2 0 0" size="1"/>
  <geom type="sphere" group="1" pos="2.5 0 0" size=".75"/>
</worldbody></mujoco>"""
PAIRS = {
    'gap_left': ((-.625, 0, 0), (1, 0, 0)),
    'gap_right': ((1.123456789, 0, 0), (1.23456789, 0, 0)),
    'inside_left': ((-1.625, 0, 0), (1, 0, 0)),
    'inside_right': ((2.25, 0, 0), (2, 0, 0)),
    'outside_left': ((-5, 0, 0), (1, 0, 0)),
    'outside_right': ((4.875, 0, 0), (.5, 0, 0)),
    'oblique': ((.25, .125, 0), (1, .125, 0)),
    'clear': ((.5, 1.25, 0), (1, 0, 0)),
    'surface': ((-1, 0, 0), (1, 0, 0)),
}
BIDIRECTIONAL_RAY_ROOTS_WIDTH = 2 * len(PAIRS)


def _inputs(dtype):
    mjm = mj.MjModel.from_xml_string(BIDIRECTIONAL_RAY_ROOTS_XML)
    source = mj.MjData(mjm)
    mj.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source], model, dtype)
    points, vectors = np.asarray(list(PAIRS.values()), dtype=dtype).transpose(1, 0, 2)
    return mjm, model, data.replace(ray_pnt=np.repeat(points, 2, axis=0)[None],
                                    ray_vec=np.stack((vectors, -vectors), axis=1).reshape(1, BIDIRECTIONAL_RAY_ROOTS_WIDTH, 3))


@pytest.fixture(scope='module', params=[np.float32, np.float64])
def bidirectional_ray_roots_frames(request):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    dtype = request.param
    mjm, model, data = _inputs(dtype)
    positions = data.geom_xpos.copy()
    positions[0, 1, 0] = -2.25 - 2**-28
    if dtype == np.float32:
        kernel = ray.build(model, G=1, nenv=1, nray=BIDIRECTIONAL_RAY_ROOTS_WIDTH)
    results = {}
    for name, inputs in [('base', data), ('reverse', data.replace(ray_vec=-data.ray_vec)),
                         ('tie', data.replace(geom_xpos=positions))]:
        reference = _reference(mjm, inputs, None)
        cpu = numpy_ref.run(model, inputs)
        actual = cpu.ray_dist, cpu.ray_geomid
        _check(actual, reference, dtype)
        if dtype == np.float32:
            actual = _chip(model, kernel, inputs)
            _check(actual, reference, dtype)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu.ray_dist})
        assert actual[0].dtype == dtype
        results[name] = actual, reference
    return results


def _pair(name):
    start = 2 * tuple(PAIRS).index(name)
    return slice(start, start + 2)


@pytest.mark.parametrize('name, winners, counts', [
    ('gap_left', (1, 0), (1, 1)),
    ('gap_right', (1, 0), (1, 1)),
    ('inside_left', (0, 0), (2, 1)),
    ('inside_right', (1, 1), (1, 2)),
    ('outside_left', (0, -1), (2, 0)),
    ('outside_right', (-1, 1), (0, 2)),
    ('oblique', (1, 0), (1, 1)),
    ('clear', (-1, -1), (0, 0)),
    ('surface', (0, 0), (2, 1)),
])
def test_opposite_roots(bidirectional_ray_roots_frames, name, winners, counts):
    lanes = _pair(name)
    (distance, ids), (_, _, candidates) = bidirectional_ray_roots_frames['base']
    np.testing.assert_array_equal((candidates[0, lanes] >= 0).sum(axis=1), counts)
    np.testing.assert_array_equal(ids[0, lanes], winners)
    if name == 'surface':
        np.testing.assert_array_equal(distance[0, lanes], 0)
    elif name != 'clear':
        assert distance[0, lanes.start] != distance[0, lanes.start + 1]
    for original, reversed_field in zip((distance, ids), bidirectional_ray_roots_frames['reverse'][0], strict=True):
        np.testing.assert_array_equal(reversed_field[0, lanes], original[0, lanes][::-1])


def test_rounded_entry_tie(bidirectional_ray_roots_frames):
    (distance, ids), (_, _, candidates) = bidirectional_ray_roots_frames['tie']
    lane = _pair('outside_left').start
    left, right = candidates[0, lane]
    if distance.dtype == np.float32:
        assert left == right == 2 and ids[0, lane] in (0, 1)
    else:
        assert 0 < right < left and ids[0, lane] == 1


@pytest.mark.parametrize('fault', ['absolute', 'negative', 'reverse_id', 'reverse_miss'])
def test_reject_wrong_half_ray(bidirectional_ray_roots_frames, fault):
    actual, reference = bidirectional_ray_roots_frames['base']
    distance, ids = (field.copy() for field in actual)
    lane = _pair('inside_left').start
    if fault == 'absolute':
        roots = (-distance[0, lane], distance[0, lane + 1])
        distance[0, lane + 1] = min(map(abs, roots))
    elif fault == 'negative':
        distance[0, lane] = -distance[0, lane + 1]
    elif fault == 'reverse_id':
        lane = _pair('gap_left').start
        ids[0, lane] = ids[0, lane + 1]
    else:
        lane = _pair('outside_left').start
        for field in (distance, ids):
            field[0, lane + 1] = field[0, lane]
    with pytest.raises(AssertionError):
        _check((distance, ids), reference, distance.dtype.type)


GEOMS = {
    'box': 'type="box" size=".75 .75 .5" group="4"',
    'mesh': 'type="mesh" mesh="cap" group="1"',
    'hfield': 'type="hfield" hfield="floor" group="3"',
}
RAY_WINNER_ORDERS = (tuple(GEOMS), ('mesh', 'hfield', 'box'))
RAY_WINNER_POSES = ((2.25, 1.123456789), (.75, 2.234567891), (-2.25, -1.125),
                    (-.5, -1.), (-.5 + 2**-28, -1.))


def _ray_winner_scene(order, dtype):
    geoms = ''.join(f'<geom name="{name}" {GEOMS[name]}/>' for name in order)
    mjm = mj.MjModel.from_xml_string(f'''<mujoco><asset>
        <hfield name="floor" size="2 2 1 .25" nrow="2" ncol="2"/>
        <mesh name="cap" vertex="-1 -1 0  1 -1 0  0 1 0  0 0 -1"/>
        </asset><worldbody>{geoms}</worldbody></mujoco>''')
    assert tuple(mjm.geom(index).name for index in range(mjm.ngeom)) == order
    model = loader.put_model(mjm).cast(dtype)
    source = mj.MjData(mjm)
    mj.mj_kinematics(mjm, source)
    data = loader.put_data(mjm, [source] * len(RAY_WINNER_POSES), model, dtype)
    positions = data.geom_xpos.copy()
    positions[:, [order.index('box'), order.index('mesh')], 2] += np.asarray(RAY_WINNER_POSES, dtype)
    points = np.tile(np.array([[-.25, .125, 4], [.625, .5, 4], [3, .2, 4],
                               [-.123456789, .112345678, 5.123456789]], dtype), (data.nenv, 1, 1))
    vectors = np.zeros_like(points)
    vectors[..., 2] = -1
    vectors[:, 3] = (.013456789, -.021234567, -1.23456789)
    return mjm, model, data.replace(geom_xpos=positions, ray_pnt=points, ray_vec=vectors)


def _ray_winner_chip(model, kernel, data):
    from neuron_sim.runtime import conv as _conv, device as _device

    outputs = []
    log = _device._LaunchLog()
    width = data.ray_pnt.shape[1]
    for ports in kernel.batches(data):
        state = _device.DeviceData(width, np.float32, {}, {}, {})
        for name, array in zip(kernel.reads, ports, strict=True):
            state.fields[name] = (array.shape[1:], array.dtype)
            state.tensors[name] = [_device._upload_batch(array, name, None)]
        for name, dtype in zip(kernel.writes, (np.float32, np.int32), strict=True):
            state.fields[name] = ((kernel.G, 1, 1), np.dtype(dtype))
            state.tensors[name] = [None]
        _device._launch(model, state, kernel, log)
        assert state.written == set(kernel.writes)
        outputs.append(tuple(_device.read_field(state, name).ravel() for name in kernel.writes))
    assert len(log) == len(log.allocations) == data.nenv
    for launch, allocation in zip(log, log.allocations, strict=True):
        assert launch['executed'] == 'chip' and launch['kernel'] == 'ray'
        assert 0 < launch['sbuf_peak'] == kernel.sbuf_peak <= _conv.CAPACITY
        assert 0 < allocation['sbuf_allocated'] == kernel.sbuf_allocated <= _conv.CAPACITY
        assert launch['instructions'] == kernel.instructions and sum(kernel.instructions.values()) > 0
    return tuple(np.stack(field) for field in zip(*outputs, strict=True))


def _ray_winner_run(order, dtype):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    mjm, model, data = _ray_winner_scene(order, dtype)
    results = {}
    for name in (*order, 'mixed'):
        mask = None if name == 'mixed' else tuple(int(group == mjm.geom(name).group[0]) for group in range(6))
        reference = _reference(mjm, data, mask)
        actual = numpy_ref.ray(model, data, data.ray_pnt, data.ray_vec, geomgroup=mask)
        _check(actual, reference, dtype)
        if dtype == np.float32:
            kernel = ray.build(model, G=1, nenv=data.nenv, nray=data.ray_pnt.shape[1], geomgroup=mask)
            chip = _ray_winner_chip(model, kernel, data)
            _check(chip, reference, dtype)
            _testing.assert_kernel_fields('ray', '*', {'ray_dist': chip[0]}, {'ray_dist': actual[0]})
            actual = chip
        results[name] = actual, reference
    return results


@pytest.fixture(scope='module', params=RAY_WINNER_ORDERS)
def ray_winner_runs(request):
    return request.param, {dtype: _ray_winner_run(request.param, dtype) for dtype in (np.float64, np.float32)}


def _leaf_minimum(leaves):
    distances, ids = (np.stack(fields, axis=-1) for fields in zip(*leaves, strict=True))
    valid = np.where(ids >= 0, distances, np.inf)
    nearest = valid.min(axis=-1)
    winner = np.where(valid == nearest[..., None], ids, np.iinfo(np.int32).max).min(axis=-1)
    return np.where(np.isfinite(nearest), nearest, -1), winner


@pytest.mark.parametrize('reverse', [False, True])
def test_joint_reduction(ray_winner_runs, reverse):
    order, results = ray_winner_runs
    for dtype, queries in results.items():
        (distance, ids), reference = queries['mixed']
        leaves = [queries[name][0] for name in order]
        reduced = _leaf_minimum(leaves[::-1] if reverse else leaves)
        _check(reduced, reference, dtype)
        for leaf_t, leaf_id in leaves:
            chosen = (leaf_id >= 0) & (leaf_id == ids)
            testing.assert_fields({'ray_dist': distance[chosen]}, {'ray_dist': leaf_t[chosen]}, 'ray', dtype=dtype)


@pytest.mark.parametrize('env,winner', list(enumerate(GEOMS)))
def test_three_valid_candidates(ray_winner_runs, env, winner):
    order, results = ray_winner_runs
    for queries in results.values():
        (_, ids), (_, _, candidates) = queries['mixed']
        depths = candidates[env, 0]
        assert np.all(depths > 0) and np.all(np.diff(np.sort(depths)) > .5)
        assert ids[env, 0] == depths.argmin() == order.index(winner)
        for geom, name in enumerate(order):
            (_, leaf_id), reference = queries[name]
            assert leaf_id[env, 0] == geom and reference[0][env, 0] == depths[geom]


def test_missing_mesh_and_all_miss(ray_winner_runs):
    order, results = ray_winner_runs
    for queries in results.values():
        (distance, ids), (_, _, candidates) = queries['mixed']
        np.testing.assert_array_equal((candidates[:, 1] >= 0).sum(axis=-1), 2)
        np.testing.assert_array_equal(queries['mesh'][0][1][:, 1], -1)
        np.testing.assert_array_equal(ids[:3, 1], [order.index(name) for name in ('box', 'box', 'hfield')])
        np.testing.assert_array_equal(distance[:, 2], -1)
        np.testing.assert_array_equal(ids[:, 2], -1)


def test_ties_and_rounding(ray_winner_runs):
    order, results = ray_winner_runs
    box, floor = map(order.index, ('box', 'hfield'))
    for dtype, queries in results.items():
        (distance, ids), reference = queries['mixed']
        depths = reference[2][:, 0]
        assert depths[3, floor] == depths[3, box] < depths[3, order.index('mesh')]
        assert depths[4, floor] - depths[4, box] == (0 if dtype == np.float32 else 2**-28)
        for alternate in (box, floor):
            changed = ids.copy()
            changed[3, 0] = alternate
            if dtype == np.float64 and alternate != reference[1][3, 0]:
                with pytest.raises(AssertionError, match='C identity'):
                    _check((distance, changed), reference, dtype)
            else:
                _check((distance, changed), reference, dtype)


@pytest.mark.parametrize('omitted', GEOMS.keys())
def test_reject_missing_leaf(ray_winner_runs, omitted):
    _, results = ray_winner_runs
    queries = results[np.float32]
    reduced = _leaf_minimum([queries[name][0] for name in GEOMS if name != omitted])
    with pytest.raises(AssertionError, match='ray_dist'):
        _check(reduced, queries['mixed'][1], np.float32)


@pytest.mark.parametrize('fault,reason', [('distance', 'ray_dist'), ('identity', 'not nearest'),
                                          ('false_miss', 'hit mask'), ('false_hit', 'hit mask')])
def test_reject_corruption_ray_winner(ray_winner_runs, fault, reason):
    _, results = ray_winner_runs
    queries = results[np.float32]
    actual, reference = queries['mixed']
    distance, ids = (field.copy() for field in actual)
    if fault == 'distance':
        distance[[0, 1], 0] = distance[[1, 0], 0]
    elif fault == 'identity':
        ids[[0, 1], 0] = ids[[1, 0], 0]
    elif fault == 'false_miss':
        distance[0, 0] = ids[0, 0] = -1
    else:
        distance[0, 2], ids[0, 2] = distance[0, 0], ids[0, 0]
    with pytest.raises(AssertionError, match=reason):
        _check((distance, ids), reference, np.float32)


LEAVES = ('box', 'mesh', 'hfield')
SIZES = (4, 128, 129)
TOLS = chip_measure.metrics.Tolerances.load().for_model('*')


def _ray_leaf_interleave_scene():
    source = mj.MjModel.from_xml_string('''<mujoco><asset>
        <mesh name="diamond" vertex="1 0 0 -1 0 0 0 .875 0 0 -.875 0 0 0 .75 0 0 -.75"/>
        <hfield name="slope" size="1.5 1 .75 .25" nrow="2" ncol="2"/>
        </asset><worldbody>
        <geom type="box" size=".75 .375 .5"/>
        <geom type="mesh" mesh="diamond"/>
        <geom type="hfield" hfield="slope"/>
        </worldbody></mujoco>''')
    source.hfield_data[:] = (0, .25, .5, 1)
    model = loader.put_model(source)
    return source, model, model.cast(np.float32)


def _build(model, leaf):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_extra import kernel as _ray_extra
    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh
    from neuron_sim.primitives.ray_prim import kernel as _ray_prim
    from neuron_sim.render.core.ray import kernel as ray

    context = ray._RayContext(1)
    inputs = [context.temp(1, width) for width in (3, 9, 3, 3)]
    work = _ray_extra._Math(context)
    point, vector = ray._local(work, (0,), *inputs)
    if leaf == 'box':
        hit, value = _ray_prim.emit_ray_box_hit(context, point, vector, model.geom_size[:1])
    elif leaf == 'mesh':
        columns = [ray._xyz_columns(work, tile) for tile in (point, vector)]
        hit, value = _ray_mesh.emit_ray_mesh_hit(context, *columns, mesh_coef(model, 0))
    else:
        hit, value = _ray_extra.emit_ray_hfield_hit(context, point, vector, _ray_extra.build(model))
    distance = context.select(hit, value, -1.)
    shapes, ops = tuple(context.shapes), tuple(context.ops)
    hit_slot, dist_slot = hit.slot, distance.slot
    context.instructions['DMA'] += 6

    @nki.jit
    def kernel(positions, matrices, points, directions):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, array in enumerate((positions, matrices, points, directions)):
            nisa.dma_copy(dst=slots[index], src=array)
        valid = nl.ndarray(shapes[hit_slot], nl.float32, buffer=nl.shared_hbm)
        result = nl.ndarray(shapes[dist_slot], nl.float32, buffer=nl.shared_hbm)
        _ray_extra.execute_ops(slots, ops)
        nisa.dma_copy(dst=valid, src=slots[hit_slot])
        nisa.dma_copy(dst=result, src=slots[dist_slot])
        return valid, result

    return _conv.Kernel('ray_' + leaf, ray.BINDING.reads, ('hit', 'ray_dist'), 1, context.instructions,
                        context.peak, kernel, shapes[:4])


def _ray_leaf_interleave_inputs(leaf, nenv, changed=False):
    family = LEAVES.index(leaf)
    rows = np.arange(nenv)
    edit = changed & (rows % 4 != 3)
    phase = rows + family
    position = np.column_stack((family * 3 + rows / 128, phase % 5 / 8, rows / 256 + .123456789))
    rotation = np.tile(np.eye(3), (nenv, 1, 1))
    miss = (phase % 4 == 1) ^ (rows >= 128)
    rotation[(phase % 2 == 1) | miss] = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    point = position + np.column_stack((np.where(miss, 3., .15123),
                                        np.full(nenv, -.08456), 2.3 + rows / 512))
    vector = np.column_stack((np.full(nenv, .0123), np.full(nenv, -.021), -1.23456789 - phase % 7 / 8))
    pose = edit & (rows % 4 != 2)
    position[pose, 0] += np.where(miss[pose], 2.53, 3.)
    position[pose, 2] += .3125
    rotation[pose] = rotation[pose] @ np.array(((0, 1, 0), (-1, 0, 0), (0, 0, 1)))
    rays = edit & (rows % 4 != 1)
    point[rays, 2] += .42789
    vector[rays] *= 1.375
    return position, rotation, point, vector


def _ray_leaf_interleave_reference(source, model, leaf, arrays):
    position, rotation, point, vector = arrays
    local = np.einsum('ei,eij->ej', point - position, rotation)
    direction = np.einsum('ei,eij->ej', vector, rotation)
    if leaf == 'box':
        value = numpy_ref.ray_geom(model.geom_size[0], local, direction, GeomType.BOX)
    elif leaf == 'mesh':
        value = numpy_ref.ray_mesh(model, 0, local, direction)
    else:
        value = numpy_ref.ray_hfield(model, 0, model.hfield_size[0], local, direction)
    assert value.dtype == point.dtype
    expected = np.empty(len(point))
    geom = LEAVES.index(leaf)
    data = mj.MjData(source)
    for row, (pos, mat, origin, vec) in enumerate(zip(*arrays, strict=True)):
        data.geom_xpos[geom] = pos
        data.geom_xmat[geom] = mat.ravel()
        if leaf == 'box':
            expected[row] = mj.mju_rayGeom(pos, mat.ravel(), source.geom_size[geom], origin, vec,
                                            source.geom_type[geom])
        else:
            intersect = mj.mj_rayMesh if leaf == 'mesh' else mj.mj_rayHfield
            expected[row] = intersect(source, data, geom, origin, vec)
    assert np.all(np.isfinite(expected)) and np.all((expected == -1) | (expected >= 0))
    assert not np.isnan(value).any()
    return np.where(np.isposinf(value), -1, value), expected


def _ray_leaf_interleave_check(hit, distance, reference, level='chip'):
    valid = reference >= 0
    np.testing.assert_array_equal(hit, valid, err_msg='hit mask')
    np.testing.assert_array_equal(distance >= 0, valid)
    np.testing.assert_array_equal(distance[~valid], -1)
    floor, limit = TOLS.lookup('ray', 'ray_dist', level)
    stats = chip_measure.compare(distance, reference, floor)
    ratio = stats['max_rel'] / limit
    assert ratio <= 1, (level, stats, limit)
    return ratio


def _execute(model, state, kernel, arrays, repeats):
    from neuron_sim.runtime import conv as _conv, device as _device

    batch = SimpleNamespace(nenv=state.nenv, **dict(zip(kernel.reads, arrays, strict=True)))
    for name in kernel.reads:
        state.tensors[name] = []
    for inputs in kernel.batches(batch):
        for name, array in zip(kernel.reads, inputs, strict=True):
            state.fields[name] = (array.shape[1:], array.dtype)
            state.tensors[name].append(_device._upload_batch(array, name, None))
    counts = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    for name in kernel.writes:
        state.fields[name] = ((1, 1, 1), np.dtype(np.float32))
        state.tensors.setdefault(name, [None] * len(counts))
    seconds = []
    for _ in range(repeats):
        log = _device._LaunchLog()
        _device._launch(model, state, kernel, log)
        assert [entry['nenv'] for entry in log] == counts
        assert all(entry['executed'] == 'chip' and entry['kernel'] == kernel.segment for entry in log)
        assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
        assert [entry['sbuf_allocated'] for entry in log.allocations] == [kernel.sbuf_allocated] * len(counts)
        seconds.append(sum(entry['seconds'] for entry in log))
        assert seconds[-1] > 0
    return tuple(_device.read_field(state, name).ravel() for name in kernel.writes), seconds


def _ray_leaf_interleave_run(scene, kernels, nenv):
    from neuron_sim.runtime import device as _device

    source, double, model = scene
    state = _device.DeviceData(nenv, np.float32, {}, {}, {})
    session = _device._runtime()[1]
    results, report = {}, {}
    for stage in ('isolated', 'changed', 'restore'):
        for leaf in LEAVES:
            kernel = kernels[leaf]
            original = _ray_leaf_interleave_inputs(leaf, nenv, stage == 'changed')
            arrays = tuple(array.astype(np.float32) for array in original)
            cpu64, ref64 = _ray_leaf_interleave_reference(source, double, leaf, original)
            cpu32, ref32 = _ray_leaf_interleave_reference(source, model, leaf, arrays)
            actual, times = _execute(model, state, kernel, arrays, 6 if stage == 'isolated' else 1)
            assert _device._runtime()[1] is session
            ratios = dict(float64_c=_ray_leaf_interleave_check(cpu64 >= 0, cpu64, ref64, 'float64'),
                          float32_c=_ray_leaf_interleave_check(cpu32 >= 0, cpu32, ref32, 'float32'),
                          chip_c=_ray_leaf_interleave_check(*actual, ref32),
                          chip_float32=_ray_leaf_interleave_check(*actual, cpu32))
            if stage == 'isolated':
                report[leaf] = dict(sbuf_allocated=kernel.sbuf_allocated, sbuf_estimate=kernel.sbuf_estimate,
                                    sbuf_peak=kernel.sbuf_peak, segment=kernel.segment,
                                    instructions=dict(kernel.instructions), level4_seconds=times[1:], level3={})
            assert kernel.sbuf_allocated == report[leaf]['sbuf_allocated']
            report[leaf]['level3'][stage] = dict(hits=int(actual[0].sum()), max_error_ratios=ratios)
            results[leaf, stage] = actual, ref32
    return results, report


@pytest.fixture(scope='module', params=SIZES)
def run(request):
    scene = _ray_leaf_interleave_scene()
    return _ray_leaf_interleave_run(scene, {leaf: _build(scene[2], leaf) for leaf in LEAVES}, request.param)[0]


@pytest.mark.parametrize('leaf', LEAVES)
def test_partial_update_and_restore(run, leaf):
    before, _ = run[leaf, 'isolated']
    after, _ = run[leaf, 'changed']
    restored, _ = run[leaf, 'restore']
    rows = np.arange(len(before[0]))
    for old, new, replay in zip(before, after, restored, strict=True):
        np.testing.assert_array_equal(old, replay)
        np.testing.assert_array_equal(old[3::4], new[3::4])
    np.testing.assert_array_equal(before[0][rows % 4 < 2], 1 - after[0][rows % 4 < 2])
    assert np.any(before[1][2::4] != after[1][2::4])
    if len(rows) > 128:
        assert before[0][128] != before[0][0]
        assert after[0][128] != after[0][0]


@pytest.mark.parametrize('leaf', LEAVES)
def test_reject_stale_and_foreign(run, leaf):
    before, _ = run[leaf, 'isolated']
    after, reference = run[leaf, 'changed']
    foreign, _ = run[LEAVES[LEAVES.index(leaf) - 1], 'changed']
    for wrong in (before, foreign, (before[0], after[1]), tuple(np.roll(field, 1) for field in after)):
        with pytest.raises(AssertionError):
            _ray_leaf_interleave_check(*wrong, reference)


RAY_MIXED_CANDIDATE_IDENTITY_GEOMS = {
    'left': 'type="box" pos="-.375 0 2.25" size=".125 .5 .25"',
    'ground': 'type="hfield" hfield="floor"',
    'right': 'type="box" pos=".25 0 2" size=".1875 .5 .5"',
    'cap': 'type="mesh" mesh="tetra" pos="0 0 1.123456789"',
}
RAY_MIXED_CANDIDATE_IDENTITY_ORDERS = (tuple(RAY_MIXED_CANDIDATE_IDENTITY_GEOMS), ('cap', 'right', 'ground', 'left'))
RAY_MIXED_CANDIDATE_IDENTITY_BASE = np.arange(131) % 7
RAY_MIXED_CANDIDATE_IDENTITY_PERM = np.random.default_rng(1338).permutation(len(RAY_MIXED_CANDIDATE_IDENTITY_BASE))
CHANGED = [0, 2, 4, 127, 128, 130]


def _ray_mixed_candidate_identity_scene(order):
    geoms = ''.join(f'<geom name="{name}" group="{index}" {RAY_MIXED_CANDIDATE_IDENTITY_GEOMS[name]}/>' for index, name in enumerate(order))
    mjm = mj.MjModel.from_xml_string(f'''<mujoco><asset>
        <hfield name="floor" size="2 2 1 .25" nrow="2" ncol="2"/>
        <mesh name="tetra" vertex="-1 -1 0  1 -1 0  0 1 0  0 0 -1"/>
        </asset><worldbody>{geoms}</worldbody></mujoco>''')
    source = mj.MjData(mjm)
    mj.mj_kinematics(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    return mjm, model, data


def _cases(data, order):
    points = np.array([[-.375, -.125, 4], [.25, -.125, 4], [0, .125, 4], [1.5, .125, 4],
                       [3, 0, 4], [.123456789, -.123456789, 5.123456789], [0, .125, 4]], np.float32)
    vectors = np.tile(np.array([0, 0, -1], np.float32), (len(points), 1))
    vectors[5] = (.0123456789, -.021234567, -1.23456789)
    vectors[6, 2] = 1

    def batch(indices):
        return data.replace(ray_pnt=points[indices][None], ray_vec=vectors[indices][None])

    original = batch(RAY_MIXED_CANDIDATE_IDENTITY_BASE)
    yield 'base', original
    yield 'permute', batch(RAY_MIXED_CANDIDATE_IDENTITY_BASE[RAY_MIXED_CANDIDATE_IDENTITY_PERM])
    yield 'repeat', batch(RAY_MIXED_CANDIDATE_IDENTITY_BASE[RAY_MIXED_CANDIDATE_IDENTITY_PERM])
    changed = RAY_MIXED_CANDIDATE_IDENTITY_BASE[RAY_MIXED_CANDIDATE_IDENTITY_PERM].copy()
    changed[CHANGED] = (changed[CHANGED] + 1) % len(points)
    yield 'replace', batch(changed)
    yield 'restore', original
    positions = data.geom_xpos.copy()
    positions[:, order.index('right'), 0] += 8
    yield 'reveal_mesh', original.replace(geom_xpos=positions.copy())
    positions[:, order.index('cap'), 0] += 8
    yield 'reveal_ground', original.replace(geom_xpos=positions.copy())
    positions[:, order.index('right')] = (.25, 0, -.5 + 2**-28)
    yield 'tie', original.replace(geom_xpos=positions.copy())
    positions[:, order.index('right'), 2] += 2**-20
    yield 'near', original.replace(geom_xpos=positions.copy())


def _chip(model, kernel, data):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    outputs = []
    for args in kernel.batches(data):
        state = _device.DeviceData(128, np.float32, {}, {}, {})
        for name, array in zip(kernel.reads, args, strict=True):
            state.fields[name] = (array.shape[1:], array.dtype)
            state.tensors[name] = [_device._upload_batch(array, name, None)]
        for name, dtype in zip(kernel.writes, (np.float32, np.int32), strict=True):
            state.fields[name] = ((1, 1, 1), np.dtype(dtype))
            state.tensors[name] = [None]
        launches = []
        _device._launch(model, state, kernel, launches)
        assert len(launches) == 1 and launches[0]['executed'] == 'chip'
        fields = _testing.resident_view(model, state).read(*kernel.writes)
        outputs.append(tuple(fields[name] for name in kernel.writes))
    width = data.ray_pnt.shape[1]
    return tuple(np.concatenate(parts).reshape(1, -1)[:, :width] for parts in zip(*outputs, strict=True))


@pytest.fixture(scope='module', params=RAY_MIXED_CANDIDATE_IDENTITY_ORDERS, name='mixed')
def ray_mixed_candidate_identity_mixed(request):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    order = request.param
    mjm, model, data = _ray_mixed_candidate_identity_scene(order)
    kernel = ray.build(model, G=1, nenv=1, nray=len(RAY_MIXED_CANDIDATE_IDENTITY_BASE))
    results = {}
    for name, inputs in _cases(data, order):
        actual = _chip(model, kernel, inputs)
        reference = _reference(mjm, inputs, None)
        _check(actual, reference, np.float32)
        cpu = numpy_ref.run(model, inputs)
        _testing.assert_kernel_fields('ray', '*', {'ray_dist': actual[0]}, {'ray_dist': cpu.ray_dist})
        results[name] = actual, reference
    return order, results


def test_interleaved_winners(mixed):
    order, results = mixed
    (distance, ids), (_, _, candidates) = results['base']
    assert distance.dtype == np.float32
    np.testing.assert_array_equal(ids[0, :4], [order.index(name) for name in ('left', 'right', 'cap', 'ground')])
    np.testing.assert_array_equal((candidates[0, :5] >= 0).sum(axis=1), [3, 3, 2, 1, 0])
    np.testing.assert_array_equal(ids[0, [4, 6]], -1)
    np.testing.assert_array_equal(distance[0, [4, 6]], -1)


@pytest.mark.parametrize('case', ['permute', 'repeat', 'restore'])
def test_replay(mixed, case):
    _, results = mixed
    for field, original in zip(results[case][0], results['base'][0], strict=True):
        np.testing.assert_array_equal(field, original if case == 'restore' else original[:, RAY_MIXED_CANDIDATE_IDENTITY_PERM])


def test_partial_replacement(mixed):
    _, results = mixed
    before = results['repeat'][0]
    after = results['replace'][0]
    for old, new in zip(before, after, strict=True):
        np.testing.assert_array_equal(np.delete(old, CHANGED), np.delete(new, CHANGED))
    assert np.all(before[1][0, CHANGED] != after[1][0, CHANGED])


def test_remove_nearest(mixed):
    order, results = mixed
    previous = -1
    for case, nearest in [('base', 'right'), ('reveal_mesh', 'cap'), ('reveal_ground', 'ground')]:
        (distance, ids), (_, _, candidates) = results[case]
        assert ids[0, 1] == order.index(nearest)
        assert distance[0, 1] > previous
        assert candidates[0, 1, ids[0, 1]] == candidates[0, 1, candidates[0, 1] >= 0].min()
        previous = distance[0, 1]


@pytest.mark.parametrize('case', ['tie', 'near'])
def test_tie_contract(mixed, case):
    order, results = mixed
    (distance, ids), reference = results[case]
    ground, box = order.index('ground'), order.index('right')
    candidates = reference[2][0, 1]
    assert candidates[ground] - candidates[box] == (0 if case == 'tie' else 2**-20)
    for alternate in (ground, box):
        changed = ids.copy()
        changed[0, 1] = alternate
        _check((distance, changed), reference, np.float32)


@pytest.mark.parametrize('error', ['stale', 'stale_farther', 'local'])
def test_reject_wrong_identity(mixed, error):
    order, results = mixed
    case = {'stale': 'reveal_mesh', 'stale_farther': 'restore', 'local': 'base'}[error]
    (distance, ids), reference = results[case]
    wrong = ids.copy()
    if error == 'stale':
        wrong[0, 1] = results['restore'][0][1][0, 1]
    elif error == 'stale_farther':
        wrong[0, 8] = results['replace'][0][1][0, 8]
        assert reference[2][0, 8, wrong[0, 8]] > reference[0][0, 8]
    else:
        boxes = [index for index, name in enumerate(order) if name in ('left', 'right')]
        wrong[0, 1] = boxes.index(int(ids[0, 1]))
    assert np.any(wrong != ids)
    with pytest.raises(AssertionError, match='not nearest'):
        _check((distance, wrong), reference, np.float32)


MODELS = ('ray', 'humanoid', 'convex')
RAY_SIZES = (128, 1024)
PARTS = ('_ray_prim', '_ray_mesh', '_ray_extra')


@pytest.mark.parametrize('case', ['planes', 'probes', 'minimal', 'spheres'])
def test_ray_projection_order(case):
    from neuron_sim.render.core.ray import kernel as ray

    for dtype in (np.float64, np.float32):
        mjm, model, data = projection.scene(case, dtype)
        reference = mixed._reference(mjm, data, None)
        cpu = numpy_ref.run(model, data)
        projection.surface.check(data, (cpu.ray_dist, cpu.ray_geomid), reference)
    width = data.ray_pnt.shape[1]
    kernel = ray.build(model, G=1, nenv=1, nray=width)
    outputs = [_chip(model, kernel, _environment(data, env)) for env in range(data.nenv)]
    actual = tuple(np.concatenate(parts) for parts in zip(*outputs, strict=True))
    assert 0 < kernel.sbuf_peak <= 212_984
    assert sum(kernel.instructions.values()) > 0
    projection.verify(data, actual, reference, cpu)


def build_stats(kernel, stats):
    assert 0 < kernel.sbuf_allocated <= 212_984
    assert kernel.sbuf_allocated == stats.pop('sbuf_bytes_per_partition')
    assert stats['neff_bytes'] > 0 and sum(stats['instructions'].values()) > 0
    stats.pop('build_sbuf_bytes_per_partition', None)
    stats.update(emitted=kernel.instructions, sbuf_peak=kernel.sbuf_peak, sbuf_estimate=kernel.sbuf_estimate,
                 sbuf_allocated=kernel.sbuf_allocated, input_shapes=kernel.shapes)
    return stats


def intersection(part):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives.ray_mesh import kernel as _ray_mesh

    if part == '_ray_prim':
        model = prim.model_for(prim.KINDS, count=1)
        kernel = prim.build(model)
        inputs = prim.inputs(kernel, 102)
        columns = [prim_c.compare(kind.name.lower(), model.geom_size[index], inputs[0][:, 0, :, index],
                                  inputs[1][:, 0, :, index], np.float32)
                   for index, kind in enumerate(prim.KINDS)]
        expected = [np.stack(columns, axis=-1)[:, None, None, :]]
        check = prim.check
    elif part == '_ray_mesh':
        model = mesh.layers(103)
        kernel = _ray_mesh.build(model)
        point = np.full(kernel.shapes[0], .25, 'f')
        point[..., 2] = 104
        point[1::4, ..., 2] = -2
        point[3::4, ..., 0] = 1.5
        vector = np.zeros_like(point)
        vector[..., 2] = -2
        vector[1::4] *= -1
        vector[2::4] = [1, 0, 0]
        inputs = point, vector
        expected = [np.tile(np.array([1, 1, np.inf, np.inf], 'f'), 32).reshape(128, 1, 1)]
        check = mesh.check
    else:
        assert part == '_ray_extra'
        terrain = extra.model(8, 8)
        function, context = extra.wrapper(terrain, ('cylinder', 'terrain'))
        point, vector = extra.rays(128)
        inputs = extra.pack(point, vector)
        kernel = _conv.Kernel(part, ('point', 'direction'), ('cylinder', 'terrain'), context.G,
                              context.instructions, context.peak, function, tuple(value.shape for value in inputs))
        expected = [extra.ray_cylinder(extra.SIZE[0], point, vector), extra.reference(terrain, point, vector)]
        mjm, mjd, _ = extra_c.terrain(8, 8)
        mjm.hfield_data[mjm.hfield_adr[1]:] = terrain.hfield_data[terrain.hfield_adr[0]:]
        mjm.hfield_size[1] = terrain.hfield_size[0]
        extra_c.check(expected[0], extra_c.cylinder_reference(np.float32(extra.SIZE[0]), point, vector), np.float32)
        extra_c.check(expected[1], extra_c.hfield_reference(mjm, mjd, point, vector), np.float32)
        check = extra.check
    with patch.object(chip_probe, 'resources', resources):
        probe = Probe(kernel)
    actual = probe.run(*inputs)
    errors = [float(check(value, target)) for value, target in zip(actual, expected, strict=True)]
    return dict(build_stats(kernel, probe.stats), launches=2, output_shapes=probe.shapes,
                reference='closed form' if part == '_ray_mesh' else 'float32 reference checked against MuJoCo C',
                compared=[target.size for target in expected], max_abs_hit=errors)


@pytest.mark.parametrize('part', PARTS)
def test_intersection(part):
    intersection(part)


def launch(view):
    view._data = launcher.run_segment(view._model, view._data, 'ray', device='trn')
    record = launcher.last_run()
    events = record['launches']
    assert record['execution'] == 'chip' and record['uploads'] == record['bytes_in'] == 0
    assert len(events) == view._data.nenv // 128
    assert all(event['kernel'] == 'ray' and event['executed'] == 'chip' and event['nenv'] == 128
               for event in events)
    return [event['seconds'] * 1e6 for event in events]


@pytest.mark.parametrize('nenv', RAY_SIZES)
def test_switch(tmp_path, nenv):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    path = tmp_path / 'winner.npz'
    winner.freeze(path, nenv)
    model = loader.put_model(loader.compile_source(winner.XML)).cast(np.float32)
    with np.load(path, allow_pickle=False) as packet:
        data = loader.make_data(model, nenv, np.float32).replace(**{key: packet[key] for key in BINDING.reads})
        reference = {name: packet[f'c_{name}'] for name in BINDING.writes}
        farther = packet['far_id']
    adapter = chip_measure.ResidentAdapter(str(chip_measure.ROOT))
    for lanes in ([0, 1], [1, 0], [0], [1], [0, 1]):
        request = adapter.set_inputs(model, data, ray_pnt=data.ray_pnt[:, lanes], ray_vec=data.ray_vec[:, lanes])
        view = _testing.resident_view(model, request)
        launch(view)
        kernel = ray.build_resident(model, len(lanes))
        assert kernel.shapes[-2:] == ((128, len(lanes), 3),) * 2
        actual = view.read(*BINDING.writes)
        expected = {name: value[:, lanes] for name, value in reference.items()}
        _testing.assert_kernel_fields('ray', '*', actual, expected)
    wrong = actual['ray_geomid'].copy()
    wrong[::128, 0] = farther[::128]
    with pytest.raises(AssertionError, match='ray_geomid'):
        _testing.assert_kernel_fields('ray', '*', dict(actual, ray_geomid=wrong), reference)
    positions = data.geom_xpos[:, :, 0].copy()
    changed = np.arange(0, nenv, 128)
    positions[changed] = positions[changed, ::-1]
    view.write(qpos=positions)
    view._data = launcher.run_segment(model, view._data, 'kinematics', device='trn')
    launch(view)
    after = view.read(*BINDING.writes)
    ids = reference['ray_geomid'].copy()
    ids[changed, 0] = 1 - ids[changed, 0]
    np.testing.assert_array_equal(after['ray_geomid'], ids)
    assert np.all(after['ray_dist'][changed, 0] != actual['ray_dist'][changed, 0])
    np.testing.assert_array_equal(after['ray_dist'][1::2], actual['ray_dist'][1::2])


@chip_measure.harness_path()
def resident(name, nenv, repeats):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.render.core.ray import kernel as ray

    adapter = chip_measure.ResidentAdapter(str(chip_measure.ROOT))
    adapter.outputs = BINDING.writes
    xml = chip_measure.mjref.model_files(name)[0]
    case = chip_measure.runner.build_case(chip_measure.segments.get('ray'), name, xml, nenv=nenv, seed=0, group=1)
    assert set(case.extras) == {'ray_pnt', 'ray_vec'}
    width = case.extras['ray_pnt'].shape[1]
    assert width > 0
    with chip_measure.mjref.loader_mode():
        model = adapter.put_model(case.mjm_e)
        data = adapter.put_data(case.mjm_e, case.inputs, model, np.dtype('float32'))
        assert data.ray_pnt.shape == data.ray_vec.shape == (nenv, 0, 3)
        data = adapter.set_inputs(model, data, **case.extras)
    view = _testing.resident_view(model, data)
    for field, values in view.read(*case.extras).items():
        assert values.shape == (nenv, width, 3)
        np.testing.assert_array_equal(values, case.extras[field].astype('f'), strict=True)
    stats = {}
    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        assert kernel is ray.build_resident(model, width)
        assert kernel.shapes[-2:] == ((128, width, 3),) * 2
        started = perf_counter()
        compiled, inputs = compile_neff(kernel, folder)
        stats['compile_s'] = perf_counter() - started
        assert tuple(value.shape for value in inputs.values()) == kernel.shapes
        assert all(value.dtype == np.float32 for value in inputs.values())
        stats['output_shapes'] = [tuple(spec.shape) for spec in compiled.output_specs]
        assert stats['output_shapes'] == [(128, width)] * 2
        stats.update(build_stats(kernel, resources(Path(folder))))
        return compiled, inputs

    with chip_measure.mjref.blocked() as calls:
        with patch.object(_device, '_compile_neff', observe):
            launch(view)
        assert _device.last_allocations() == [dict(kernel='ray', nenv=128, sbuf_allocated=stats['sbuf_allocated'])] * (
            nenv // 128)
        samples = [launch(view) for _ in range(repeats)]
    assert not calls
    actual = adapter.get_data(model, view._data)
    assert actual['ray_dist'].dtype == np.float32 and actual['ray_geomid'].dtype == np.int32
    reference, blocked = chip_measure.runner.execute(adapter, case, 'float32', 'reference')
    assert not blocked
    assert actual['ray_dist'].shape == actual['ray_geomid'].shape == (nenv, width)
    tolerances = chip_measure.metrics.Tolerances.load()
    checks = chip_measure.kernel_compare.kernel_vs_reference(case, actual, reference, tolerances, 'chip')
    assert checks and all(result.ok for result in checks), [result for result in checks if not result.ok]
    floor, _ = tolerances.for_model(name).lookup(case.key, 'ray_dist', 'chip')
    errors = {field: chip_measure.compare(actual[field], reference[field], floor, field == 'ray_geomid')
              for field in BINDING.writes}
    return dict(stats, model=name, nenv=nenv, nray=width, compared_per_field=nenv * width,
                chip_vs_float32_reference=errors, launches_per_step=len(samples[0]), timed_launches=np.size(samples),
                median_launch_us=float(np.median(samples)), median_step_us=median(map(sum, samples)),
                us_per_env_step=median(map(sum, samples)) / nenv)


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('nenv', RAY_SIZES)
def test_resident(model, nenv):
    resident(model, nenv, 1)


def measure():
    report = dict(target='trn2', device='trn', G=1, dtype='float32', segment='ray',
                  inputs='runner.build_case seed=0 group=1; adapter.set_inputs(**case.extras) before warmup',
                  timing='Warm blocking session.execute only; step sums physical batches, excludes host transfers.',
                  resources='emitted: source; instructions: post-coloring static BIR per build, not loop-expanded. '
                            'SBUF bytes/partition: build declaration, slot estimate and compiled allocation.',
                  intersections={part: intersection(part) for part in PARTS}, runs=[])
    for model in MODELS:
        for nenv in RAY_SIZES:
            result = resident(model, nenv, 1000 // (nenv // 128))
            report['runs'].append(result)
    return report


@pytest.fixture(scope='module')
def model():
    return loader.put_model(loader.compile_source(RESIDENT_RAY_SHAPE_XML)).cast(np.float32)


def scene(model, nenv, width):
    data = loader.make_data(model, nenv, np.float32)
    positions = np.zeros((nenv, model.ngeom, 3), np.float32)
    if model.ngeom:
        positions[:, :, 0] = (2, 4)
        positions[1::2, :, 0] = (4, 2)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (nenv, model.ngeom, 3, 3)).copy()
    points = np.zeros((nenv, width, 3), np.float32)
    points[..., 0] = np.arange(width) / 512
    directions = np.zeros_like(points)
    directions[:, ::2, 0] = 1
    directions[:, 1::2, 1] = 1
    return data.replace(geom_xpos=positions, geom_xmat=rotations, ray_pnt=points, ray_vec=directions)


def resident_ray_shape_run(model, data):
    from tests.support import kernel_contract_checks as _testing

    state = launcher.run_segment(model, data, 'ray', device='trn')
    launches = launcher.last_run()['launches']
    width = state.fields['ray_pnt'][0][0]
    rows = range(0, state.nenv, 128) if width and model.ngeom else ()
    assert [item['nenv'] for item in launches] == [min(128, state.nenv - start) for start in rows]
    assert all(item['kernel'] == 'ray' and item['executed'] == 'chip' for item in launches)
    return _testing.resident_view(model, state)


def check(model, data):
    expected = launcher.run_segment(model, data, 'ray', device='reference')
    view = resident_ray_shape_run(model, data)
    actual = view.read(*BINDING.writes)
    exported = loader.get_data(model, view._data)
    for name in BINDING.writes:
        np.testing.assert_array_equal(actual[name], getattr(expected, name), strict=True)
        np.testing.assert_array_equal(exported[name], actual[name], strict=True)
    return view


@pytest.mark.parametrize('nenv', [1, 128, 129, 1024])
def test_batches_and_replay(model, nenv):
    view = check(model, scene(model, nenv, 7))
    before = view.read(*BINDING.writes)
    again = resident_ray_shape_run(model, view._data).read(*BINDING.writes)
    for name in BINDING.writes:
        assert before[name].tobytes() == again[name].tobytes()


@pytest.mark.parametrize('field', ['geom_xpos', 'geom_xmat'])
def test_tail_pose_only(model, field):
    from neuron_sim.runtime import device as _device

    data = scene(model, 129, 7)
    ids = [128, 127, 0, 128]
    view = resident_ray_shape_run(model, data)
    before = view.read(*BINDING.writes)
    if field == 'geom_xpos':
        data.geom_xpos[128, 0, 0] = 6
    else:
        data.geom_xmat[128, 0] = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    _device.write(view._data, field, np.array([128]), getattr(data, field)[128:], view._recorder)
    resident_ray_shape_run(model, view._data)
    after = view.read(*BINDING.writes)
    selected = view.read(*BINDING.writes, env_ids=ids)
    assert after['ray_dist'][128, 0] == (3.375 if field == 'geom_xpos' else 1.5)
    assert after['ray_dist'][128, 0] != after['ray_dist'][0, 0]
    assert after['ray_geomid'][128, 0] == (1 if field == 'geom_xpos' else 0)
    for name in BINDING.writes:
        np.testing.assert_array_equal(after[name][:128], before[name][:128])
        np.testing.assert_array_equal(selected[name], after[name][ids])


def test_width_cache(monkeypatch):
    from neuron_sim.runtime import device as _device

    fresh = loader.put_model(loader.compile_source(RESIDENT_RAY_SHAPE_XML))
    compiled = []
    compile_kernel = _device._compile

    def record(kernel):
        compiled.append(kernel.shapes[-1])
        return compile_kernel(kernel)

    monkeypatch.setattr(_device, '_compile', record)
    for width in (48, 1, 7, 129, 0, 48):
        check(fresh, scene(fresh, 129, width))
    assert compiled == [(128, width, 3) for width in (48, 1, 7, 129)]


def test_reverse_resident(model):
    from neuron_sim.runtime import device as _device

    data = scene(model, 129, 7)
    view = check(model, data)
    _device.write(view._data, 'ray_vec', np.arange(129), -data.ray_vec, view._recorder)
    result = resident_ray_shape_run(model, view._data).read(*BINDING.writes)
    for value in result.values():
        np.testing.assert_array_equal(value, -1)


@pytest.mark.parametrize('old_width', [1, 7, 129])
def test_write_only(model, old_width, monkeypatch):
    from neuron_sim.runtime import device as _device

    data = scene(model, 129, 7).replace(ray_dist=np.full((129, old_width), np.nan, np.float32),
                                        ray_geomid=np.full((129, old_width), 123, np.int32))
    upload = _device._upload_batch

    def guard(array, name, transfers):
        assert name not in BINDING.writes
        return upload(array, name, transfers)

    monkeypatch.setattr(_device, '_upload_batch', guard)
    check(model, data)


@pytest.mark.parametrize('nenv,width', [(0, 7), (129, 0), (0, 0)])
def test_no_work(model, nenv, width):
    check(model, scene(model, nenv, width))


def test_empty_scene():
    empty = loader.put_model(loader.compile_source('<mujoco/>'))
    view = check(empty, scene(empty, 129, 7))
    for value in view.read(*BINDING.writes, env_ids=[128, 127, 0, 128]).values():
        np.testing.assert_array_equal(value, -1)


@pytest.mark.parametrize('name,tail,dtype,error', [
    ('ray_pnt', (7, 2), np.float32, ValueError), ('ray_vec', (6, 3), np.float32, ValueError),
    ('ray_vec', (7,), np.float32, ValueError), ('ray_pnt', (7, 3), np.int32, TypeError),
    ('ray_vec', (7, 3), np.int32, TypeError),
])
def test_invalid_inputs(model, name, tail, dtype, error):
    data = scene(model, 1, 7).replace(**{name: np.ones((1, *tail), dtype)})
    with pytest.raises(error, match='ray'):
        launcher.run_segment(model, data, 'ray', device='trn')


def test_missing_batch(model):
    from neuron_sim.runtime import device as _device

    state = _device.upload(model, scene(model, 129, 7))
    state.tensors['ray_vec'].pop()
    with pytest.raises(ValueError, match='ray_vec'):
        launcher.run_segment(model, state, 'ray', device='trn')


@pytest.mark.parametrize('group', [0, 1])
def test_official(group):
    with chip_measure.harness_path():
        adapter = chip_measure.adapters.EngineAdapter(str(chip_measure.ROOT))
        xml = chip_measure.mjref.model_files('ray')[0]
        case = chip_measure.runner.build_case(chip_measure.segments.get('ray'), 'ray', xml, nenv=128, seed=0, group=group)
        with chip_measure.mjref.loader_mode():
            model = adapter.put_model(case.mjm_e)
            data = adapter.put_data(case.mjm_e, case.inputs, model, np.float32)
            assert data.ray_pnt.shape == data.ray_vec.shape == (128, 0, 3)
            assert data.ray_dist.shape == data.ray_geomid.shape == (128, 0)
            data = adapter.set_inputs(model, data, **case.extras)
            assert data.ray_pnt.shape == data.ray_vec.shape == (128, 48, 3)
            assert data.ray_dist.shape == data.ray_geomid.shape == (128, 0)
        numpy_ref, blocked = chip_measure.runner.execute(adapter, case, 'float32', 'reference')
        assert not blocked
        with chip_measure.mjref.blocked() as calls:
            view = resident_ray_shape_run(model, data)
        got = loader.get_data(model, view._data)
        tols = chip_measure.metrics.Tolerances.load()
        checks = chip_measure.kernel_compare.kernel_vs_reference(case, got, numpy_ref, tols, 'chip')
        checks += chip_measure.runner.compare(case, got, tols, 'float32', 'float32', calls)
        assert checks and all(result.ok for result in checks), [result for result in checks if not result.ok]
