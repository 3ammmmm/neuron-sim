"""Closed-form bending paths and independent planar force assembly.

Independent histories on NKI and the lowered trn2 program.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_bend_plasticity.reference import run
from neuron_sim.cable.core.cable_bend_plasticity.reference import run as reference
from tests.support import compiled as compiled_support

EDGES = np.array([[0, 1], [1, 2]])
NORMAL = [0, 0, 1]

BOUND = 16 * float(np.finfo(np.float32).eps)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, scale=None):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    assert np.isfinite(actual).all()
    if scale is None:
        scale = np.abs(reference)
    bound = 16 * float(np.finfo(actual.dtype).eps) * (1 + scale)
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert ratio.max() <= 1


def hinge(dtype, curvature):
    half = curvature / 2
    cosine = (1 - half**2) / (1 + half**2)
    sine = curvature / (1 + half**2)
    return np.array([[[-2, 0, 0], [0, 0, 0], [3 * cosine, 3 * sine, 0]]], dtype=dtype)


def planar_load(curvature, moment, lengths=(2, 3)):
    factor = moment * (1 + curvature**2 / 4)
    first = np.array([0, -factor / lengths[0], 0])
    last = moment * np.array([curvature, curvature**2 / 4 - 1, 0]) / lengths[1]
    return np.array([first, -first - last, last])


def test_reference_load_unload_reverse(dtype):
    permanent = history = 0
    for curvature, trial, moment, offset, accumulated, yielded in [
        (0.5, 2, 2, 0, 0, False),
        (2, 8, 5, 0.75, 0.75, True),
        (0.75, 0, 0, 0.75, 0.75, False),
        (0, -3, -3, 0.75, 0.75, False),
        (-2, -11, -7, -0.25, 1.75, True),
        (0, 1, 1, -0.25, 1.75, False),
    ]:
        result = run(hinge(dtype, curvature), EDGES, NORMAL, 4, 0.875, 2, permanent, history, [True, False, True])
        for field in result:
            assert field.dtype == (bool if field is result.hinge_valid or field is result.yielded else dtype)
        np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]])
        np.testing.assert_array_equal(result.yielded, [[False, yielded, False]])
        for field, value in [(result.curvature, curvature), (result.trial_moment, trial),
                             (result.moment, moment), (result.plastic_curvature, offset)]:
            check(field, [[[0, 0], [value, 0], [0, 0]]])
        check(result.history, [[0, accumulated, 0]])
        loads = planar_load(curvature, moment)
        check(result.node_force[0], loads)
        check(result.reaction[0], -loads * np.array([[1], [0], [1]]))
        if not yielded:
            np.testing.assert_array_equal(result.plastic_curvature, permanent)
            np.testing.assert_array_equal(result.history, history)
            np.testing.assert_array_equal(result.trial_moment, result.moment)
        permanent, history = result.plastic_curvature, result.history


@pytest.mark.parametrize('stiffness,limit,expected', [(0, 1, 0), (3, 4, 6), (3, 0, 0), (3, 0.5, 1.5)])
def test_reference_perfect_plasticity(dtype, stiffness, limit, expected):
    result = run(hinge(dtype, 2), EDGES, [0, 0, -2], stiffness, limit)
    increment = max(2 - limit, 0) if stiffness else 0
    np.testing.assert_array_equal(result.yielded, [[False, increment > 0, False]])
    np.testing.assert_array_equal(result.history, [[0, increment, 0]])
    np.testing.assert_array_equal(result.plastic_curvature[0, 1], [-increment, 0])
    np.testing.assert_array_equal(result.moment[0, 1], [-expected, 0])
    check(result.node_force[0], planar_load(2, expected))
    np.testing.assert_array_equal(result.reaction, 0)


def test_twisted_material_radial_return(dtype):
    permanent = np.array([[[0, 0], [0.25, 0], [0, 0]]], dtype=dtype)
    result = run(hinge(dtype, 2), EDGES, [[2, 0, 3], [1, 2, 0]], 4, 0.25, 1, permanent, 0.25)
    np.testing.assert_array_equal(permanent[0, 1], [0.25, 0])
    np.testing.assert_array_equal(result.curvature[0, 1], [1, -1])
    np.testing.assert_array_equal(result.trial_moment[0, 1], [3, -4])
    check(result.moment[0, 1], [1.2, -1.6])
    check(result.plastic_curvature[0, 1], [0.7, -0.6])
    check(result.history, [[0.25, 1, 0.25]])
    check(result.node_force[0], [[0, -1.4, -0.6], [-2.8 / 3, 1.4, 0.6 - 1.6 / 3], [2.8 / 3, 0, 1.6 / 3]])


def test_hardened_threshold(dtype):
    points = np.repeat(hinge(dtype, 2), 129, axis=0)
    limit = np.linspace(0.75, 1.75, len(points), dtype=dtype)[:, None]
    result = run(points, EDGES, NORMAL, 2, limit, 1, [0.5, 0], 0.5)
    radius = 2 * limit[:, 0].astype(np.float64) + 0.5
    boundary = np.abs(3 - radius) < 16 * np.finfo(dtype).eps * (radius + 1)
    assert boundary.sum() == 1
    np.testing.assert_array_equal(result.yielded[:, 1], radius < 3)
    increment = np.maximum(3 - radius, 0) / 3
    check(result.history[:, 1], 0.5 + increment)
    check(result.plastic_curvature[:, 1, 0], 0.5 + increment)
    check(result.moment[:, 1, 0], 3 - 2 * increment)


@pytest.mark.parametrize('case', ['left', 'right', 'reversal', 'parallel', 'missing'])
def test_inactive_preserves_state(dtype, case):
    points = hinge(dtype, 2)
    material = np.array([NORMAL, NORMAL], dtype=dtype)
    if case == 'left':
        points[:, 0] = points[:, 1]
    elif case == 'right':
        points[:, 2] = points[:, 1]
    elif case == 'reversal':
        points[:, 2] = points[:, 0]
    elif case == 'parallel':
        material[1] = [0, 2, 0]
    else:
        material[0] = 0
    permanent = np.arange(6, dtype=dtype).reshape(1, 3, 2)
    history = np.array([[3, 5, 7]], dtype=dtype)
    with np.errstate(all='raise'):
        result = run(points, EDGES, material, 4, 0.125, 1, permanent.copy(), history.copy(), True)
    np.testing.assert_array_equal(result.plastic_curvature, permanent)
    np.testing.assert_array_equal(result.history, history)
    for name, field in result._asdict().items():
        if name not in ('plastic_curvature', 'history'):
            np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_rotated_shuffled_chain(dtype, count):
    rotation, _ = np.linalg.qr(np.random.default_rng(2020).normal(size=(count, 3, 3)))
    points = np.array([[-2, 0, 0], [0, 0, 0], [0, 3, 0], [4, 3, 0], [4, 5, 0]])
    edges = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
    fixed = (np.arange(count)[:, None] + np.arange(5)) % 2 == 0
    stiffness = np.array([0, 1, 0.5, 1.5, 0])
    result = run((points @ rotation).astype(dtype), edges, rotation[:, 2:3], stiffness, [0, 1, 3, 0.5, 0], fixed=fixed)
    np.testing.assert_array_equal(result.hinge_valid, np.tile([False, True, True, True, False], (count, 1)))
    np.testing.assert_array_equal(result.yielded, np.tile([False, True, False, True, False], (count, 1)))
    check(result.history, np.tile([0, 1, 0, 1.5, 0], (count, 1)))
    terms = np.zeros((count, 5, 3, 3))
    for slot, (curvature, moment, lengths) in enumerate([(2, 1, (2, 3)), (-2, -1, (3, 4)), (2, 0.75, (4, 2))]):
        loads = planar_load(curvature, moment, lengths)
        if slot == 1:
            loads = loads @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        terms[:, slot:slot + 3, :, slot] = loads @ rotation
        for offset, field in enumerate((result.force_start, result.force_middle, result.force_end)):
            check(field[:, slot + 1], terms[:, slot + offset, :, slot])
    check(result.node_force, terms.sum(axis=-1), np.abs(terms).sum(axis=-1))
    reactions = np.where(fixed[..., None, None], -terms, 0)
    check(result.reaction, reactions.sum(axis=-1), np.abs(reactions).sum(axis=-1))
    np.testing.assert_array_equal(result.reaction, np.where(fixed[..., None], -result.node_force, 0))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    from neuron_sim.cable.core.cable_bend_plasticity import kernel as cable

    if request.param == 'nki':
        return cable.run
    compiler = compiled_support.fresh()
    launches = count()

    def compiled(*args):
        data = cable._data(*args)
        kernel = cable.build(args[0].shape[1], args[1])
        assert kernel.sbuf_peak <= 212984
        chunks = []
        for batch in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert neff and Path(neff).stat().st_size
            chunks.append(outputs)
        fields = []
        for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
            host = getattr(data, name)
            field = np.concatenate(parts)[:data.nenv].reshape(host.shape)
            if host.dtype == np.bool_:
                assert field.dtype == np.int32 and np.isin(field, (0, 1)).all()
                field = field.astype(bool)
            fields.append(field)
        return cable.CableBendPlasticity(*fields)

    return compiled


def compare(actual, expected, edges):
    assert actual._fields == expected._fields
    assembled = np.abs(expected.force_middle.astype(np.float64))
    for start, end in edges:
        assembled[:, start] += np.abs(expected.force_start[:, end])
        assembled[:, end] += np.abs(expected.force_end[:, start])
    maximum = 0.
    for name, want in expected._asdict().items():
        got = getattr(actual, name)
        assert got.dtype == want.dtype and got.shape == want.shape
        if want.dtype == np.bool_:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        assert got.dtype == np.float32 and np.isfinite(got).all()
        scale = assembled if name in ('node_force', 'reaction') else np.abs(want.astype(np.float64))
        ratio = np.abs(got.astype(np.float64) - want) / (BOUND * (1 + scale))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        maximum = max(maximum, ratio.max())


def step(launch, points, edges=EDGES, material=NORMAL, stiffness=4., limit=.875, hardening=2.,
         state=(0., 0.), fixed=False, previous=None):
    inputs = points, edges, material, stiffness, limit, hardening
    device_state, reference_state = (state, state) if previous is None else (
        (previous[0].plastic_curvature, previous[0].history), (previous[1].plastic_curvature, previous[1].history))
    expected = reference(*inputs, *reference_state, fixed)
    actual = launch(*inputs, *device_state, fixed)
    compare(actual, expected, edges)
    for field, original in zip((actual.plastic_curvature, actual.history), device_state, strict=True):
        unchanged = ~expected.yielded
        initial = np.broadcast_to(np.asarray(original, np.float32), field.shape)
        np.testing.assert_array_equal(field[unchanged], initial[unchanged])
    np.testing.assert_array_equal(actual.reaction, np.where(np.broadcast_to(fixed, points.shape[:2])[..., None],
                                                          -actual.node_force, 0))
    return actual, expected


@pytest.mark.simulator
def test_kernel_load_unload_reverse(launch):
    previous = None
    for curvature, yielded in [(2, True), (0, False), (1, False), (0, False), (-2, True), (0, False)]:
        previous = step(launch, hinge(np.float32, curvature), previous=previous, fixed=[True, False, True])
        result = previous[0]
        assert result.yielded[0, 1] == yielded
        if not curvature:
            assert np.linalg.norm(result.node_force) > 0
    assert result.history[0, 1] > 1 and result.plastic_curvature[0, 1, 0] < 0


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_rotated(launch, count):
    rotation, _ = np.linalg.qr(np.random.default_rng(120).normal(size=(count, 3, 3)))
    points = np.array([[-2, 0, 0], [0, 0, 0], [0, 3, 0], [4, 3, 0], [4, 5, 0]])
    edges = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
    fixed = (np.arange(count)[:, None] + np.arange(5)) % 2 == 0
    result, _ = step(launch, (points @ rotation).astype(np.float32), edges, rotation[:, 2:3].astype(np.float32),
                     [1, 1, .5, 1.5, 1], [1, 1, 3, .5, 1], .25, fixed=fixed)
    assert result.hinge_valid[:, 1:4].all()
    assert np.all(np.linalg.norm(result.node_force[:, 2], axis=-1) > 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['left', 'right', 'reversal', 'parallel', 'missing'])
def test_invalid(launch, case):
    points = hinge(np.float32, 2)
    material = np.tile(NORMAL, (2, 1))
    if case == 'left':
        points[:, 0] = points[:, 1]
    elif case == 'right':
        points[:, 2] = points[:, 1]
    elif case == 'reversal':
        points[:, 2] = points[:, 0]
    elif case == 'parallel':
        material[0] = [1, 0, 0]
    else:
        material[1] = 0
    result, _ = step(launch, points, material=material, state=([.5, -.75], .3), fixed=True)
    assert not result.hinge_valid.any() and not result.node_force.any()


@pytest.mark.simulator
@pytest.mark.parametrize('stiffness,limit', [(0, 1), (3, 4), (3, 0), (3, .5)])
def test_kernel_perfect_plasticity(launch, stiffness, limit):
    step(launch, hinge(np.float32, 2), material=[0, 0, -2], stiffness=stiffness, limit=limit, hardening=0)


@pytest.mark.simulator
def test_twisted(launch):
    result, _ = step(launch, hinge(np.float32, 2), material=[[2, 0, 3], [1, 2, 0]], limit=.25,
                     hardening=1, state=([.25, 0], .25), fixed=[False, True, False])
    assert np.all(result.moment[0, 1] != 0)


@pytest.mark.simulator
def test_threshold(launch):
    points = np.repeat(hinge(np.float32, 2), 129, axis=0)
    limits = np.linspace(.75, 1.75, 129, dtype=np.float32)[:, None]
    radius = 2 * limits + .5
    boundary = np.abs(3 - radius) < BOUND * (radius + 1)
    assert boundary.sum() == 1
    step(launch, points, stiffness=2, limit=limits, hardening=1, state=([.5, 0], .5))


@pytest.mark.simulator
def test_disconnected(launch):
    points = np.arange(15, dtype=np.float32).reshape(1, 5, 3)
    step(launch, points, np.array([[4, 2], [0, 3]]), state=([1., -2.], .625), fixed=True)


@pytest.mark.simulator
def test_interrupted_chain(launch):
    edges = np.array([[4, 1], [3, 0], [1, 3], [2, 4]])
    points = np.tile(np.array([[4, 5, 1], [0, 3, 0], [-2, 0, 0], [4, 3, 0], [0, 0, 0]], np.float32), (7, 1, 1))
    material = np.tile(np.array(NORMAL, np.float32), (7, 4, 1))
    points[1, 1] = points[1, 4]
    material[2, 2] = 0
    points[3, 3] = points[3, 4]
    history = np.arange(35, dtype=np.float32).reshape(7, 5) / 32
    state = np.stack((history / 2, -history / 4), axis=-1), history
    result, _ = step(launch, points, edges, material, .75, .25, .5, state, fixed=history > .4)
    np.testing.assert_array_equal(result.hinge_valid[:4].sum(axis=1), [3, 1, 1, 2])
