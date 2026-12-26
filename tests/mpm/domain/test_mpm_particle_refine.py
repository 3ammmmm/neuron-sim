"""Closed-form child displacements and conservation checks for MPM refinement.

The kernel cases exercise the same refinement transactions in both NKI execution levels.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.domain.mpm_particle_refine.reference import mpm_particle_refine


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, nenv=1):
    def batch(values, kind=dtype):
        return np.repeat(np.asarray(values, dtype=kind)[None], nenv, axis=0)

    phase = batch([-1, 7, -1, 3, 7, -1], np.int32)
    mass = batch([0, 4, 0, 2, 5, 0])
    volume = batch([0, 3, 0, 1, 2, 0])
    position = batch(np.arange(18).reshape(6, 3) / 8)
    velocity = position[..., ::-1] - dtype(1)
    gradient = batch(np.arange(54).reshape(6, 3, 3) / 32)
    affine = gradient - dtype(0.75)
    affine[:, 4] = [[0, -2, 0], [2, 0, 0], [0, 0, 0]]
    history = np.arange(nenv * 24, dtype=dtype).reshape(nenv, 6, 2, 2)
    state = Particles(position, velocity, mass, volume, phase, phase >= 0, gradient, affine, history)
    parents = batch([4, -1, 1], np.int32)
    count = batch([3, 0, 2], np.int32)
    fraction = batch([[0.2, 0.3, 0.5], [np.nan]*3, [0.75, 0.25, np.nan]])
    offset = batch([[[1, 0, 1], [0, 2, -1], [1, -1, 0]], [[np.nan]*3]*3,
                    [[-1, 0, 2], [1, 1, 3], [np.nan]*3]])
    return state, parents, count, fraction, offset


def unchanged(output, original, index):
    for actual, expected in zip(output, original, strict=True):
        assert actual.dtype == expected.dtype
        assert actual[index].tobytes() == expected[index].tobytes()


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mass_moments_and_field(dtype, nenv):
    state, parents, count, fraction, offset = scene(dtype, nenv)
    rng = np.random.default_rng(60)
    offset[1:] = rng.uniform(-1, 1, offset[1:].shape)
    state.particle_velocity[1:] = rng.uniform(-1, 1, state.particle_velocity[1:].shape)
    state.particle_mass[1:, 4] = rng.uniform(1, 5, nenv - 1)
    for field in (*state, parents, count, fraction, offset):
        field.flags.writeable = False
    out, slots, failed = mpm_particle_refine(state, parents, count, fraction, offset)
    np.testing.assert_array_equal(failed, np.zeros(nenv, bool), strict=True)
    layout = [[4, 0, 2], [-1]*3, [1, 5, -1]]
    np.testing.assert_array_equal(slots, np.tile(layout, (nenv, 1, 1)))
    assert out.particle_valid.all()
    unchanged(out, state, (slice(None), 3))
    peak = 0.0

    def check(actual, expected):
        nonlocal peak
        ratio = abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
        assert np.all(ratio <= 1), ratio
        peak = max(peak, np.max(ratio))

    for env in range(nenv):
        for group, parent, children in ((0, 4, [4, 0, 2]), (2, 1, [1, 5])):
            source = env, parent
            target = env, children
            weights = fraction[env, group, :len(children)].astype(float)
            points = offset[env, group, :len(children)].astype(float)
            origin = state.particle_position[source].astype(float)
            speed = state.particle_velocity[source].astype(float)
            mass = float(state.particle_mass[source])
            volume = float(state.volume[source])
            positions = out.particle_position[target].astype(float)
            velocities = out.particle_velocity[target].astype(float)
            masses = out.particle_mass[target].astype(float)
            volumes = out.volume[target].astype(float)
            for row, slot in enumerate(children):
                delta = np.average(points[row] - points, axis=0, weights=weights)
                check(positions[row], origin + delta)
                check(velocities[row], speed + state.affine[source].astype(float).dot(delta))
                check(masses[row], mass * weights[row] / weights.sum())
                check(volumes[row], volume * weights[row] / weights.sum())
                for field in ('material', 'deformation_gradient', 'affine', 'history'):
                    np.testing.assert_array_equal(getattr(out, field)[env, slot], getattr(state, field)[source])
            check(masses.sum(), mass)
            check(volumes.sum(), volume)
            check(np.average(positions, axis=0, weights=masses), origin)
            check(masses @ velocities, mass * speed)


def test_scalar_history_and_stationary_children(dtype):
    state, parents, count, fraction, offset = scene(dtype)
    state = state._replace(history=state.history[..., 0, 1])
    state.particle_velocity.fill(0)
    state.affine.fill(0)
    count[0, 0] = 0
    out, slots, failed = mpm_particle_refine(state, parents, count, fraction, offset)
    assert not failed.any()
    np.testing.assert_array_equal(slots[0], [[-1]*3, [-1]*3, [1, 0, -1]])
    unchanged(out, state, (0, slice(2, None)))
    np.testing.assert_array_equal(out.particle_velocity, 0)
    np.testing.assert_array_equal(out.history[0, :2], [5, 5])
    np.testing.assert_array_equal(out.particle_position[0, :2], [[1.875, 1.25, 1.375], [-0.125, 0.25, 0.375]])


@pytest.mark.parametrize('bad', [[0, 1], [-0.5, 1.5], [0.2, 0.3], [0.8, 0.8], [np.nan, 0.5], [np.inf, 0.5]])
def test_bad_fraction_rolls_back_prior_parent(dtype, bad):
    state, parents, count, fraction, offset = scene(dtype)
    fraction[0, 2, :2] = bad
    out, slots, failed = mpm_particle_refine(state, parents, count, fraction, offset)
    np.testing.assert_array_equal(failed, [True])
    np.testing.assert_array_equal(slots, -1)
    unchanged(out, state, 0)


def test_mixed_capacity_and_invalid_requests(dtype):
    state, parents, count, fraction, offset = scene(dtype, 129)
    parents[1, 2] = 4
    parents[2, 2] = 0
    parents[3, 2] = 6
    count[4, 2] = -1
    count[5, 2] = 4
    offset[6, 2, 1, 0] = np.inf
    state.particle_mass[7, 1] = 0
    state.volume[8, 1] = np.nan
    state.material[9, 1] = -1
    state.particle_valid[128, 5] = True
    state.particle_mass[128, 5] = state.volume[128, 5] = 1
    state.material[128, 5] = 9
    count[127, 0] = 0
    out, slots, failed = mpm_particle_refine(state, parents, count, fraction, offset)
    rejected = np.zeros(129, bool)
    rejected[1:10] = rejected[128] = True
    np.testing.assert_array_equal(failed, rejected)
    unchanged(out, state, rejected)
    np.testing.assert_array_equal(slots[rejected], -1)
    np.testing.assert_array_equal(slots[127, 2], [1, 0, -1])
    np.testing.assert_array_equal(out.history[127, 0], state.history[127, 1])
    np.testing.assert_array_equal(out.particle_valid[127], [True, True, False, True, True, False])
    assert out.particle_valid[126].all()


def test_dynamic_width_and_holes(dtype):
    state, parents, count, fraction, offset = scene(dtype, 3)
    parents[:, 0] = [3, 1, 4]
    count[:] = [[4, 0, 0], [2, 0, 0], [1, 0, 0]]
    fraction = np.full((3, 3, 5), np.nan, dtype=dtype)
    fraction[0, 0, :4] = 0.25
    fraction[1, 0, :2] = [0.125, 0.875]
    fraction[2, 0, 0] = 1
    offset = np.full((*fraction.shape, 3), 5, dtype=dtype)
    state.particle_valid[1, 0] = True
    state.particle_valid[2] = True
    out, slots, failed = mpm_particle_refine(state, parents, count, fraction, offset)
    assert not failed.any()
    np.testing.assert_array_equal(slots[:, 0], [[3, 0, 2, 5, -1], [1, 2, -1, -1, -1], [4, -1, -1, -1, -1]])
    np.testing.assert_array_equal(slots[:, 1:], -1)
    np.testing.assert_array_equal(out.particle_mass[0], [0.5, 4, 0.5, 0.5, 5, 0.5])
    np.testing.assert_array_equal(out.particle_mass[1], [0, 0.5, 3.5, 2, 5, 0])
    np.testing.assert_array_equal(out.particle_velocity[1, 2], state.particle_velocity[1, 1])
    unchanged(out, state, 2)


def test_zero_child_width(dtype):
    state, parents, count, fraction, offset = scene(dtype, 2)
    count[0] = 0
    out, slots, failed = mpm_particle_refine(state, parents, count, fraction[:, :, :0], offset[:, :, :0])
    np.testing.assert_array_equal(failed, [False, True])
    assert slots.shape == (2, 3, 0)
    unchanged(out, state, slice(None))


def test_no_requests(dtype):
    state, *inputs = scene(dtype)
    out, slots, failed = mpm_particle_refine(state, *(field[:, :0] for field in inputs))
    assert slots.shape == (1, 0, 3)
    assert not failed.any()
    unchanged(out, state, 0)
    for actual, original in zip(out, state, strict=True):
        assert not np.shares_memory(actual, original)


def test_layout_and_precision(dtype):
    state, parents, count, fraction, offset = scene(dtype)
    with pytest.raises(ValueError):
        mpm_particle_refine(state, parents, count, fraction, offset[..., :2])
    with pytest.raises(TypeError):
        mpm_particle_refine(state, parents.astype(dtype), count, fraction, offset)
    with pytest.raises(TypeError):
        mpm_particle_refine(state, parents, count, fraction.astype(np.float16), offset)


def _scene(nenv):
    rng = np.random.default_rng(160)

    def values(*tail):
        return rng.uniform(-1, 1, (nenv, 6, *tail)).astype(np.float32)

    def batch(row, dtype=np.int32):
        return np.repeat(np.array(row, dtype)[None], nenv, axis=0)

    material = batch([-1, 31, -1, 17, 16777219, -1])
    state = Particles(values(3), values(3), values() + 2, values() + 3, material, material >= 0,
                      values(3, 3), values(3, 3), values(2, 2))
    parent = batch([4, 1])
    count = batch([3, 2])
    fraction = batch([[.2, .3, .5], [.75, .25, np.nan]], np.float32)
    offset = values(3).reshape(nenv, 2, 3, 3)
    offset[:, 1, 2] = np.inf
    return state, parent, count, fraction, offset


def _check(outputs, expected, state):
    slots, failed = outputs[-2:]
    np.testing.assert_array_equal(slots, expected.child_slot)
    np.testing.assert_array_equal(failed, expected.unhandled)
    unchanged = np.ones_like(state.particle_valid)
    env, group, child = np.nonzero(slots >= 0)
    unchanged[env, slots[env, group, child]] = False
    peak = 0.
    fields = zip(Particles._fields, outputs[:-2], expected.particles, state, strict=True)
    for name, actual, reference, original in fields:
        assert actual[unchanged].tobytes() == original[unchanged].astype(actual.dtype).tobytes(), name
        if name in ("particle_position", "particle_velocity", "particle_mass", "volume"):
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference))
            finite = np.isfinite(reference)
            np.testing.assert_array_equal(actual[~finite], reference[~finite])
            target = reference[finite].astype(np.float64)
            ratio = abs(actual[finite] - target) / (16 * np.finfo(np.float32).eps * (abs(target) + 1))
            assert np.all(ratio <= 1), (name, ratio.max())
            peak = max(peak, ratio.max(initial=0.))
        else:
            assert actual.tobytes() == reference.astype(actual.dtype).tobytes(), name
    return Particles(*(array.astype(field.dtype, copy=False) for array, field in zip(outputs[:-2], state, strict=True)))


@pytest.fixture(params=[pytest.param("nki", marks=pytest.mark.simulator),
                        pytest.param("trn2", marks=pytest.mark.compiled)])
def refine(request, tmp_path, monkeypatch):
    from neuron_sim.mpm.domain.mpm_particle_refine.kernel import build
    from neuron_sim.runtime.conv import CAPACITY

    from tests.support.compiled import compile_trn2

    def launch(state, parent, count, fraction, offset, frame=0):
        expected = mpm_particle_refine(state, parent, count, fraction, offset)
        nenv, requests, width = fraction.shape
        kernel = build(capacity=state.volume.shape[1], requests=requests, width=width,
                       history=state.history[0, 0].size)
        assert 0 < kernel.sbuf_peak <= CAPACITY
        data = SimpleNamespace(nenv=nenv, **state._asdict(), parent_slot=parent, count=count,
                               fraction=fraction, offset=offset)
        chunks = []
        for batch, inputs in enumerate(kernel.batches(data)):
            if request.param == "nki":
                output = kernel.simulate_batch(*inputs)
            else:
                folder = tmp_path / f"{frame}-{batch}"
                folder.mkdir()
                path, output = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(path).stat().st_size > 0
            dtypes = (*kernel.dtypes[:9], *((np.int32,) * (len(kernel.output_names) - 9)))
            for result, dtype in zip(output, dtypes, strict=True):
                assert result.dtype == dtype and result.shape[:2] == (128, 1)
            chunks.append(output)
        assert len(chunks) == (nenv + 127) // 128
        arrays = dict(zip(kernel.output_names, zip(*chunks, strict=True), strict=True))
        outputs = []
        for name, field in zip(kernel.writes, (*state, fraction, expected.unhandled), strict=True):
            if field.size:
                outputs.append(np.concatenate(arrays[name]).reshape(-1, *field.shape[1:])[:nenv])
            else:
                assert name == "child_slot" and name not in arrays
                outputs.append(np.empty(field.shape, np.int32))
        return _check(outputs, expected, state), outputs[-2], outputs[-1]

    return launch


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_holes_and_parent_order(refine, nenv):
    state, parent, count, fraction, offset = _scene(nenv)
    parent[1::2] = [1, 4]
    if nenv > 1:
        state.particle_valid[-1, [0, 3]] = [True, False]
        state.history[-1, 4] = 160
    result, slots, failed = refine(state, parent, count, fraction, offset)
    assert not failed.any()
    np.testing.assert_array_equal(slots[0], [[4, 0, 2], [1, 5, -1]])
    np.testing.assert_array_equal(result.history[0, 2], state.history[0, 4])
    if nenv > 1:
        np.testing.assert_array_equal(slots[-1], [[4, 2, 3], [1, 5, -1]])


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_overflow_atomic(refine):
    state, *requests = _scene(7)
    state.particle_valid[1:, 5] = True
    state.particle_valid[-1] = True
    state.particle_position[1:, 2] = [-0., np.nan, np.inf]
    _, slots, failed = refine(state, *requests)
    np.testing.assert_array_equal(failed, [0, 1, 1, 1, 1, 1, 1])
    assert (slots[1:] == -1).all()


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_invalid_parent(refine):
    state, parent, count, fraction, offset = _scene(10)
    parent[1:5, 1] = [4, -1, 6, 0]
    state.material[5, 1] = -1
    state.particle_mass[6:8, 1] = [0, np.inf]
    state.volume[8:, 1] = [-1, np.nan]
    _, _, failed = refine(state, parent, count, fraction, offset)
    assert not failed[0] and failed[1:].all()


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_invalid_child(refine):
    state, parent, count, fraction, offset = _scene(12)
    count[1:3, 1] = [-1, 4]
    fraction[3:9, 1, 1] = [0, -.1, 1.2, np.nan, np.inf, .26]
    offset[9:, 1, 1, 2] = [np.nan, np.inf, -np.inf]
    _, _, failed = refine(state, parent, count, fraction, offset)
    assert not failed[0] and failed[1:].all()


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_disabled_and_single(refine):
    state, parent, count, fraction, offset = _scene(7)
    count[:] = 0
    parent[:, 1] = -99
    fraction[:] = np.nan
    offset[:] = np.inf
    count[1:, 0] = 1
    fraction[1:, 0, 0] = 1
    offset[1:, 0, 0] = 1e5
    _, slots, failed = refine(state, parent, count, fraction, offset)
    assert not failed.any() and (slots[0] == -1).all() and (slots[1:, 0, 0] == 4).all()


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_repeat(refine):
    state, parent, count, fraction, offset = _scene(7)
    count[:, 0] = 0
    first, slots, _ = refine(state, parent, count, fraction, offset)
    parent[:, 0] = slots[:, 1, 1]
    count[:] = [3, 0]
    fraction[:, 0, 2] += np.finfo(np.float32).eps * 2
    second, slots, failed = refine(first, parent, count, fraction, offset, frame=1)
    assert not failed.any() and second.particle_valid.all()
    np.testing.assert_array_equal(slots[0, 0], [0, 2, 5])
    np.testing.assert_array_equal(second.history[:, 5], state.history[:, 1])


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_middle_disabled(refine):
    state, *_ = _scene(1)
    state = state._replace(history=state.history[:, :, 0, 1])
    parent = np.array([[1, 1, 3]], np.int32)
    count = np.array([[4, 0, 1]], np.int32)
    fraction = np.full((1, 3, 4), np.nan, np.float32)
    fraction[0, 0] = [.1, .2, .3, .4]
    fraction[0, 2, 0] = 1
    offset = np.arange(36, dtype=np.float32).reshape(1, 3, 4, 3) / 16
    offset[:, 1] = np.nan
    _, slots, failed = refine(state, parent, count, fraction, offset)
    assert not failed.any()
    np.testing.assert_array_equal(slots[0], [[1, 0, 2, 5], [-1] * 4, [3, -1, -1, -1]])


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("requests,width", [(0, 3), (2, 0)])
def test_empty_axes(refine, requests, width):
    state, parent, count, fraction, offset = _scene(3)
    count[0] = 0
    count[1] = [-1, 0]
    _, slots, failed = refine(state, parent[:, :requests], count[:, :requests],
                              fraction[:, :requests, :width], offset[:, :requests, :width])
    assert slots.shape == (3, requests, width)
    np.testing.assert_array_equal(failed, [False, bool(requests), bool(requests)])
