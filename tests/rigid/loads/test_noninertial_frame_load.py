"""Check moving-frame wrenches against world motion of material points, then compare all four wrenches and both totals before and after trn2 lowering.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.rigid.loads.noninertial_frame_load.reference import noninertial_frame_load
from neuron_sim.rigid.loads.noninertial_frame_load.reference import noninertial_frame_load as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def skew(vector):
    first, second, third = vector
    return np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])


def world_loads(rotation, acceleration, omega, alpha, center, velocity, spin, point, offsets, weights):
    """Differentiate world position = origin + rotation @ material_position twice."""
    rotation_rate = rotation @ skew(omega)
    points = center + offsets
    speeds = velocity + offsets @ skew(spin).T
    transport = np.stack((
        np.broadcast_to(rotation @ acceleration, points.shape),
        points @ (rotation_rate @ skew(omega)).T,
        2 * speeds @ rotation_rate.T,
        points @ (rotation @ skew(alpha)).T,
    ))
    forces = -weights[:, None] * transport
    arms = (points - point) @ rotation.T
    return np.concatenate((forces, np.cross(arms, forces)), axis=-1)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_world_material_points(dtype, nenv, record_property):
    rng = np.random.default_rng(9037)
    batch = (nenv, 4)
    position, velocity, spin, point = rng.uniform(-1, 1, (4, *batch, 3)).astype(dtype)
    acceleration, omega, alpha = rng.uniform(-1, 1, (3, nenv, 3)).astype(dtype)
    rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 3, 3)))
    rotation = rotation.astype(dtype)
    offsets = rng.integers(-6, 7, (*batch, 3, 3)) / 8
    offsets = np.concatenate((offsets, -offsets), axis=2)
    weights = np.tile(rng.integers(1, 5, (*batch, 3)) / 8, (1, 1, 2))
    generators = np.cross(np.eye(3)[:, None, :], offsets[:, :, None])
    inertia = np.einsum('ebipk,ebjpk,ebp->ebij', generators, generators, weights).astype(dtype)
    mass = weights.sum(axis=-1).astype(dtype)
    selected = rng.random(batch) > .3
    selected[0] = [True, False, True, True]
    inputs = position, velocity, mass, inertia, acceleration, omega, alpha
    for array in (*inputs, spin, point, selected, rotation):
        array.flags.writeable = False
    result = noninertial_frame_load(*inputs, angular_velocity=spin, moment_origin=point,
                                     selected=selected, frame_to_world=rotation)
    reference = np.zeros((4, *batch, 6, 6))
    for env, body in zip(*np.nonzero(selected), strict=True):
        vectors = (rotation[env], acceleration[env], omega[env], alpha[env], position[env, body],
                   velocity[env, body], spin[env, body], point[env, body])
        reference[:, env, body] = world_loads(*(value.astype(float) for value in vectors),
                                               offsets[env, body], weights[env, body])
    actual = np.stack((*result[:4], np.concatenate((result.force, result.moment), axis=-1)))
    assert all(field.dtype == dtype for field in result)
    assert actual.shape == (5, *batch, 6)
    np.testing.assert_array_equal(actual[:, ~selected], 0)
    terms = reference.sum(axis=-2)
    expected = np.concatenate((terms, terms.sum(axis=0, keepdims=True)))
    scale = np.concatenate((abs(reference).sum(axis=-2), abs(terms).sum(axis=0, keepdims=True)))
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    record_property('max_ratio', float(ratio.max()))
    assert ratio.max() <= 1


@pytest.mark.parametrize('acceleration, omega, alpha, position, velocity, force, moment', [
    ((0, 0, 0), (0, 0, 0), (0, 0, 0), (1, 2, 3), (5, -3, 4), (0, 0, 0), (0, 0, 0)),
    ((2, -1, 0), (0, 0, 0), (0, 0, 0), (0, 0, 3), (1, 0, 0), (-4, 2, 0), (-6, -12, 0)),
    ((0, 0, 0), (0, 0, 2), (0, 0, 0), (3, 0, 1), (0, 0, 0), (24, 0, 0), (0, 24, 0)),
    ((0, 0, 0), (0, 0, 2), (0, 0, 0), (0, 0, 0), (3, 0, 0), (0, -24, 0), (0, 0, 0)),
    ((0, 0, 0), (0, 0, 0), (0, 0, 2), (3, 0, 0), (0, 0, 0), (0, -12, 0), (0, 0, -44)),
], ids=['uniform', 'translation', 'steady_rotation', 'coriolis', 'angular_acceleration'])
def test_axis_loads(dtype, acceleration, omega, alpha, position, velocity, force, moment):
    result = noninertial_frame_load(np.array([[position]], dtype), np.array([[velocity]], dtype),
                                    [2], np.diag([2, 3, 4]), acceleration, omega, alpha)
    np.testing.assert_array_equal(result.force, [[force]])
    np.testing.assert_array_equal(result.moment, [[moment]])


def test_offset_and_world_axes(dtype):
    position = np.zeros((2, 1, 3), dtype)
    quarter_turn = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    result = noninertial_frame_load(position, position, 3, np.eye(3), [1, 0, 0], [0]*3, [0]*3,
                                    moment_origin=[[0, 2, 0], [0, 0, 1]], frame_to_world=quarter_turn)
    np.testing.assert_array_equal(result.force, [[[0, -3, 0]], [[0, -3, 0]]])
    np.testing.assert_array_equal(result.moment, [[[0, 0, -6]], [[-3, 0, 0]]])


def test_excluded_slots(dtype):
    position = np.array([[[1, 0, 0], [np.nan]*3]], dtype)
    inertia = np.array([np.eye(3), np.full((3, 3), np.nan)], dtype)
    result = noninertial_frame_load(position, position, [1, np.nan], inertia, [0]*3, [0, 0, 1], [0]*3,
                                    selected=[True, False], angular_velocity=position)
    np.testing.assert_array_equal(result.force, [[[1, -2, 0], [0, 0, 0]]])
    for field in result:
        np.testing.assert_array_equal(field[:, 1], 0)


@pytest.mark.parametrize('batch', [(0, 3), (7, 0)])
def test_empty_batch(dtype, batch):
    position = np.zeros((*batch, 3), dtype)
    result = noninertial_frame_load(position, position, 1, np.eye(3), [0]*3, [0]*3, [0]*3)
    assert result.force.shape == result.moment.shape == position.shape
    assert all(field.size == 0 and field.dtype == dtype for field in result)


CASES = [('translation', 1), ('rotation', 7), ('spin', 7), ('euler', 1),
         ('zero', 7), ('members', 7), ('mixed', 129)]


def _inputs(case, nenv):
    rng = np.random.default_rng(190)

    def vectors(*shape):
        return rng.uniform(-1, 1, (*shape, 3)).astype(np.float32)

    position, velocity, spin = vectors(3, nenv, 3)
    acceleration, omega, alpha = vectors(3, nenv)
    mass = rng.uniform(.1, 2, (nenv, 3)).astype(np.float32)
    points = vectors(nenv, 3, 3)
    second = points @ points.swapaxes(-1, -2)
    inertia = np.eye(3, dtype=np.float32) * np.trace(second, axis1=-2, axis2=-1)[..., None, None] - second
    options = dict(angular_velocity=spin, moment_origin=vectors(nenv, 3))
    if case not in ('mixed', 'members'):
        if case != 'translation':
            acceleration.fill(0)
        if case not in ('rotation', 'spin'):
            omega.fill(0)
        if case != 'euler':
            alpha.fill(0)
        velocity.fill(0)
        if case != 'spin':
            options = {}
        if case == 'translation':
            mass, inertia, acceleration = mass[0], inertia[0], acceleration[0]
        if case == 'spin':
            position.fill(0)
    else:
        selected = (np.arange(nenv)[:, None] + np.arange(3)) % 3 != 0
        axes = np.broadcast_to(np.eye(3, dtype=np.float32), (nenv, 3, 3)).copy()
        axes[::2] = [[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]]
        options.update(selected=selected, frame_to_world=axes)
        if case == 'members':
            options['moment_origin'] = vectors(nenv)
            for field in (position, velocity, spin, mass, inertia):
                field[~selected] = np.nan
    return (position, velocity, mass, inertia, acceleration, omega, alpha), options


def _check(case, actual, expected, options):
    assert actual._fields == expected._fields
    for name, value, ref in zip(expected._fields, actual, expected, strict=True):
        assert value.dtype == ref.dtype == np.float32 and value.shape == ref.shape
        assert np.isfinite(value).all() and np.isfinite(ref).all()
        error = np.abs(value.astype(np.float64) - ref)
        bound = 16 * np.finfo(np.float32).eps * (np.abs(ref.astype(np.float64)) + 1)
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, value[worst], ref[worst])
        if not ref.any():
            np.testing.assert_array_equal(value, ref)
        if 'selected' in options:
            assert not value[~options['selected']].view(np.uint32).any()


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    import nki

    from neuron_sim.rigid.loads.noninertial_frame_load import kernel as load

    args, options = _inputs(case, nenv)
    expected = numpy_ref(*args, **options)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
        actual = load.noninertial_frame_load(*args, **options)
    assert simulate.call_count == (nenv + 127) // 128
    _check(case, actual, expected, options)


@pytest.mark.simulator
def test_nki_reuse():
    from neuron_sim.rigid.loads.noninertial_frame_load import kernel as load

    kernel = load.build(3, G=2)
    args, options = _inputs('mixed', 129)
    for _ in range(2):
        _check('reuse', kernel.run(*args, **options), numpy_ref(*args, **options), options)
        options['selected'] = ~options['selected']
        args[3][:] *= .5
        args[5][:] *= -1


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(case, nenv, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.rigid.loads.noninertial_frame_load import kernel as load
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.namespace()
    args, options = _inputs(case, nenv)
    expected = numpy_ref(*args, **options)
    kernel = load.build(args[0].shape[1])
    chunks = []
    for index, inputs in enumerate(kernel.batches(kernel.prepare(*args, **options))):
        folder = tmp_path / str(index)
        folder.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](kernel.function, *inputs, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
        stats = resources(folder)
        counts = compiler['instruction_counts'](folder)
        assert Path(neff).stat().st_size and counts['TENSOR_TENSOR'] > 0 and counts['COPY_PREDICATED'] > 0
        assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= CAPACITY
        chunks.append(outputs)
    assert len(chunks) == (nenv + 127) // 128
    actual = load.NoninertialFrameLoad(*(np.concatenate(parts)[:nenv, 0] for parts in zip(*chunks, strict=True)))
    _check(case, actual, expected, options)
