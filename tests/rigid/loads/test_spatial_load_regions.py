"""Scalar point reference and exact moving-frame examples, then the same moving-frame cases on the NKI simulator and lowered trn2 programs.
"""

from contextlib import nullcontext
from itertools import count
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.rigid.loads.spatial_load_regions.reference import spatial_load_regions
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, regions=1, points=1):
    def vectors(count):
        return np.zeros((nenv, count, 3), dtype=dtype)

    def identity(count):
        return np.tile(np.array([1, 0, 0, 0], dtype=dtype), (nenv, count, 1))

    return dict(step=np.zeros(nenv, int), start=np.zeros((nenv, regions), int), stop=np.ones((nenv, regions), int),
                region_pos=vectors(regions), region_quat=identity(regions), inner=vectors(regions) + 1,
                outer=vectors(regions) + 2, local_force=vectors(regions), body_id=np.ones((nenv, points), int),
                local_pos=vectors(points), xpos=vectors(4), xquat=identity(4), xipos=vectors(4))


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat.astype(float))
    return matrix.reshape(3, 3)


def _reference(case):
    nenv, regions = case['start'].shape
    points = case['body_id'].shape[1]
    active = np.zeros((nenv, regions), bool)
    coord = np.empty((nenv, regions, points, 3))
    weight = np.zeros(coord.shape[:-1])
    force = np.zeros((nenv, points, 3))
    wrench = np.zeros((*case['xpos'].shape[:2], 6))
    force_scale = np.zeros_like(force)
    wrench_scale = np.zeros_like(wrench)
    for row, region in np.ndindex(active.shape):
        slot = row, region
        active[slot] = case['start'][slot] <= case['step'][row] < case['stop'][slot]
        frame = _rotation(case['region_quat'][slot])
        for sample in range(points):
            target = row, case['body_id'][row, sample]
            point = case['xpos'][target] + _rotation(case['xquat'][target]) @ case['local_pos'][row, sample]
            local = frame.T @ (point - case['region_pos'][slot])
            coord[row, region, sample] = local
            if not active[slot]:
                continue
            factor = 1.0
            for axis, distance in enumerate(abs(local)):
                low = float(case['inner'][slot][axis])
                high = float(case['outer'][slot][axis])
                if distance >= high:
                    factor = 0.0
                elif distance > low:
                    fraction = (distance - low) / (high - low)
                    factor *= 1 - 3 * fraction**2 + 2 * fraction**3
            weight[row, region, sample] = factor
            load = frame @ (factor * case['local_force'][slot].astype(float))
            force[row, sample] += load
            force_scale[row, sample] += abs(load)
            dx, dy, dz = point - case['xipos'][target]
            fx, fy, fz = load
            contribution = np.array([fx, fy, fz, dy*fz - dz*fy, dz*fx - dx*fz, dx*fy - dy*fx])
            wrench[target] += contribution
            wrench_scale[target] += abs(contribution)
    return active, coord, weight, force, wrench, force_scale, wrench_scale


def _check(actual, expected, dtype, scale=None):
    assert actual.shape == expected.shape and actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(float) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max(initial=0)


def _random_case(dtype, nenv):
    rng = np.random.default_rng(710)
    case = _case(dtype, nenv, 4, 8)
    for name in ('xquat', 'region_quat'):
        quat = rng.normal(size=case[name].shape)
        case[name][:] = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    for name in ('xpos', 'xipos', 'region_pos', 'local_pos', 'local_force'):
        case[name][:] = rng.uniform(-0.75, 0.75, case[name].shape)
    case['inner'][:] = rng.uniform(0, 0.5, case['inner'].shape)
    case['outer'][:] = case['inner'] + rng.uniform(1, 2, case['inner'].shape)
    case['step'][:] = np.arange(nenv) % 3
    case['start'][:] = [-1, 0, 1, 2]
    case['stop'][:] = [1, 3, 2, 4]
    case['body_id'][:] = rng.integers(1, 4, case['body_id'].shape)
    return case


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_scalar_reference(dtype, nenv):
    case = _random_case(dtype, nenv)
    for field in case.values():
        field.flags.writeable = False
    active, coord, weight, force, wrench, force_scale, wrench_scale = _reference(case)
    result = spatial_load_regions(**case)
    np.testing.assert_array_equal(result.active, active, strict=True)
    _check(result.region_coord, coord, dtype)
    _check(result.weight, weight, dtype)
    _check(result.point_force, force, dtype, force_scale)
    _check(result.xfrc_applied, wrench, dtype, wrench_scale)
    endpoints = (weight == 0) | (weight == 1)
    np.testing.assert_array_equal(result.weight[endpoints], weight[endpoints])
    np.testing.assert_array_equal(result.xfrc_applied[:, 0], 0)


def test_common_rigid_transform(dtype):
    case = _random_case(dtype, 7)
    active, coord, weight, force, wrench, force_scale, wrench_scale = _reference(case)
    for name in ('xpos', 'xipos', 'region_pos'):
        case[name][:] = case[name][..., [2, 0, 1]] + np.array([1, -1, 0.5], dtype=dtype)
    for name in ('xquat', 'region_quat'):
        for quat in case[name].reshape(-1, 4):
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, np.full(4, 0.5), quat.astype(float))
            quat[:] = rotated
    result = spatial_load_regions(**case)
    np.testing.assert_array_equal(result.active, active, strict=True)
    order = [2, 0, 1, 5, 3, 4]
    _check(result.region_coord, coord, dtype)
    _check(result.weight, weight, dtype)
    _check(result.point_force, force[..., order[:3]], dtype, force_scale[..., order[:3]])
    _check(result.xfrc_applied, wrench[..., order], dtype, wrench_scale[..., order])


def test_box_boundaries_and_corner(dtype):
    case = _case(dtype, points=7)
    case['local_pos'][0, :, 0] = [0, -1, 1.25, -1.5, 2, -3, 1.75]
    case['local_pos'][0, -1, 1:] = [-1.5, 1.5]
    case['local_force'][:] = [0, 0, 4]
    result = spatial_load_regions(**case)
    expected = np.array([1, 1, 27/32, 0.5, 0, 0, 5/128], dtype=dtype)
    np.testing.assert_array_equal(result.weight[0, 0], expected, strict=True)
    np.testing.assert_array_equal(result.point_force[0, :, 2], 4 * expected)


def test_moving_region_and_com(dtype):
    case = _case(dtype)
    case['xpos'][0, 1] = [4, 2, 1]
    case['xipos'][0, 1] = [4, 2, 0]
    case['local_pos'][:] = [0, 1.5, 0]
    case['inner'][:] = [1, 0, 0]
    case['outer'][:] = [2, 1, 1]
    case['local_force'][:] = [4, 0, 0]
    case['region_pos'][:] = [4, 2, 1]
    np.testing.assert_array_equal(spatial_load_regions(**case).xfrc_applied, 0)
    case['region_quat'][:] = 0.5
    rotated = spatial_load_regions(**case)
    np.testing.assert_array_equal(rotated.region_coord[0, 0, 0], [1.5, 0, 0])
    np.testing.assert_array_equal(rotated.weight, 0.5)
    np.testing.assert_array_equal(rotated.xfrc_applied[0, 1], [0, 2, 0, -2, 0, 0])
    case['region_pos'][0, 0, 1] += 1
    np.testing.assert_array_equal(spatial_load_regions(**case).xfrc_applied[0, 1], [0, 4, 0, -4, 0, 0])


def test_overlap_and_expiry(dtype):
    case = _case(dtype, regions=3)
    case['start'][:] = [1, 2, 2]
    case['stop'][:] = [3, 4, 2]
    case['local_force'][:] = [[2, 1, 0], [-2, 1, 0], [0, 0, 9]]
    for step, expected in enumerate(([0, 0, 0], [2, 1, 0], [0, 2, 0], [-2, 1, 0], [0, 0, 0])):
        case['step'][:] = step
        result = spatial_load_regions(**case)
        np.testing.assert_array_equal(result.point_force[0, 0], expected)
        np.testing.assert_array_equal(result.xfrc_applied[0, 1, :3], expected)
        np.testing.assert_array_equal(result.weight[0, :, 0], [step in (1, 2), step in (2, 3), False])


def test_symmetric_and_single_samples(dtype):
    case = _case(dtype, points=3)
    case['body_id'][:] = [1, 2, 1]
    case['local_pos'][0, :, 0] = [-1, 1, 1]
    case['local_force'][:] = [0, 3, 0]
    result = spatial_load_regions(**case)
    np.testing.assert_array_equal(result.xfrc_applied[0, 1], [0, 6, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.xfrc_applied[0, 2], [0, 3, 0, 0, 0, 3])


@pytest.mark.parametrize(('regions', 'points'), [(0, 3), (2, 0)])
def test_reference_empty_tables(dtype, regions, points):
    result = spatial_load_regions(**_case(dtype, 7, regions, points))
    assert result.region_coord.shape == (7, regions, points, 3)
    assert result.point_force.shape == (7, points, 3)
    np.testing.assert_array_equal(result.xfrc_applied, 0)


@pytest.mark.parametrize(('name', 'value'), [('inner', -1), ('inner', 2), ('outer', 0.5), ('inner', np.nan),
                                            ('outer', np.inf), ('body_id', 0), ('body_id', 4), ('start', 2),
                                            ('region_quat', 1), ('xquat', 2), ('local_force', np.nan)])
def test_bad_inputs(name, value):
    case = _case(np.float64, 7, 2, 3)
    case['step'][:] = 5
    case[name].flat[-1] = value
    with pytest.raises(ValueError):
        spatial_load_regions(**case)


@pytest.mark.parametrize('name', ['step', 'local_pos', 'outer'])
def test_bad_layout(name):
    case = _case(np.float64, 7, 2, 3)
    case[name] = case[name][..., :1] if name == 'outer' else case[name].astype(np.float32)
    with pytest.raises(ValueError):
        spatial_load_regions(**case)


TOL = 16 * np.finfo(np.float32).eps


def _compare(actual, expected, case):
    np.testing.assert_array_equal(actual.active, expected.active, strict=True)
    target = np.arange(len(actual.active))[:, None], case['body_id']
    arm = case['xpos'][target] - case['xipos'][target] + _math.rotate(case['local_pos'], case['xquat'][target])
    world = (_math.quat_to_mat(case['region_quat']) @ case['local_force'][..., None])[..., 0]
    terms = expected.weight[..., None] * world[:, :, None]
    loads = np.concatenate((expected.point_force, np.cross(arm, expected.point_force)), axis=-1)
    body_scale = np.zeros_like(expected.xfrc_applied, dtype=float)
    np.add.at(body_scale, target, abs(loads))
    scales = (abs(expected.region_coord), abs(expected.weight), abs(terms).sum(axis=1, dtype=float), body_scale)
    for name, scale in zip(expected._fields[1:], scales, strict=True):
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        error = abs(got.astype(float) - ref)
        ratio = error / (TOL * (1 + scale.astype(float)))
        worst = np.unravel_index(ratio.argmax(), ratio.shape) if ratio.size else ()
        assert (ratio <= 1).all(), (name, worst, got[worst], ref[worst])
        if name == 'weight':
            exact = (ref == 0) | (ref == 1)
        elif name == 'point_force':
            exact = ~(expected.weight != 0).any(axis=1)
        elif name == 'xfrc_applied':
            exact = ~(body_scale != 0).any(axis=-1)
        else:
            continue
        np.testing.assert_array_equal(got[exact].view(np.uint32), ref[exact].view(np.uint32))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path):
    from neuron_sim.rigid.loads.spatial_load_regions import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    batches = count()
    if request.param == 'trn2':
        compiler = compiled_support.fresh()

    def run(case, kernel=None):
        expected = spatial_load_regions(**case)
        for array in case.values():
            array.flags.writeable = False
        witness = _testing.simulator_only() if request.param == 'nki' else nullcontext()
        with witness:
            data = device.bind(**case)
            if kernel is None:
                kernel = device.build(data.start.shape[1], data.body_id.shape[1], data.xpos.shape[1])
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            simulate = kernel.simulate_batch

            def launch(*inputs):
                if request.param == 'nki':
                    outputs = simulate(*inputs)
                else:
                    folder = tmp_path / str(next(batches))
                    folder.mkdir()
                    neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                if 'active' in kernel.output_names:
                    assert outputs[0].dtype == np.int32 and np.isin(outputs[0], [0, 1]).all()
                return outputs

            with patch.object(kernel, 'simulate_batch', side_effect=launch) as dispatch:
                actual = kernel.simulate(data)
                assert dispatch.call_count == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
        _compare(actual, expected, case)
        return actual

    return run


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_poses_and_repeated_targets(execute, nenv):
    case = _random_case(np.float32, nenv)
    if nenv == 129:
        case['body_id'][-1] = 3
        case['local_pos'][-1, 0] = 0
        case['region_pos'][-1, 1] = case['xpos'][-1, 3]
    result = execute(case)
    assert result.xfrc_applied[..., 3:].any()


@pytest.mark.simulator
def test_moving_frame_and_com(execute):
    from neuron_sim.rigid.loads.spatial_load_regions import kernel as device

    kernel = device.build(1, 1, 4)
    for body, position, quat, coord, force, torque in (
        (1, [2, -1.5, 0], [.5] * 4, [1.5, 0, 0], [0, 1, 0], [0, 0, 1.5]),
        (2, [1, 0, 0], [1, 0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 2]),
    ):
        case = _case(np.float32)
        case['body_id'][:] = body
        case['local_pos'][:] = [2, 0, 0]
        case['xipos'][0, body] = [.5, body - 1, 0]
        case['region_pos'][:] = position
        case['region_quat'][:] = quat
        case['local_force'][:] = [2, 0, 0]
        result = execute(case, kernel)
        np.testing.assert_array_equal(result.region_coord[0, 0, 0], coord)
        np.testing.assert_allclose(result.xfrc_applied[0, body], force + torque, atol=TOL, rtol=TOL)


@pytest.mark.simulator
def test_box_boundaries(execute):
    case = _case(np.float32, 1, 1, 7)
    case['local_pos'][0] = [[-2, 0, 0], [0, -1, 0], [0, 0, 2], [1, 1, 1], [1.5] * 3, [0, 0, -1.25], [0, 3, 0]]
    case['local_force'][:] = [0, 8, 0]
    result = execute(case)
    np.testing.assert_array_equal(result.weight[0, 0, [0, 1, 2, 3, 6]], [0, 1, 0, 1, 0])
    np.testing.assert_allclose(result.weight[0, 0, 4:6], [.125, .84375], atol=TOL, rtol=TOL)


@pytest.mark.simulator
def test_overlap_and_integer_windows(execute):
    case = _case(np.float32, 5, 3, 2)
    base = 2**30
    case['step'][:] = base + np.arange(5)
    case['start'][:] = [base + 1, base + 2, base]
    case['stop'][:] = [base + 3, base + 4, base]
    case['local_force'][:] = [[3, 1, 0], [-3, 1, 0], [9, 9, 9]]
    case['local_pos'][:] = [[1, 0, 0], [-1, 0, 0]]
    result = execute(case)
    np.testing.assert_array_equal(result.xfrc_applied[:, 1, :2], [[0, 0], [6, 2], [0, 4], [-6, 2], [0, 0]])
    np.testing.assert_array_equal(result.xfrc_applied[..., 3:], 0)


@pytest.mark.simulator
def test_inactive_and_rejected_batches(execute):
    from neuron_sim.rigid.loads.spatial_load_regions import kernel as device

    case = _case(np.float32, 7, 2, 3)
    case['step'][:] = -1
    case['region_pos'][:] = [1, 2, 3]
    case['local_force'][:] = 4
    result = execute(case)
    np.testing.assert_array_equal(result.region_coord[0, 0, 0], [-1, -2, -3])
    for name, value in (('body_id', 0), ('body_id', 4), ('start', 2), ('inner', -1), ('outer', 1),
                        ('region_quat', 1), ('xquat', 2), ('local_pos', np.nan), ('local_force', np.inf)):
        invalid = case[name].copy()
        invalid.flat[-1] = value
        with pytest.raises(ValueError):
            device.run(**(case | {name: invalid}))
    for name, invalid in (('step', case['step'].astype(float)), ('outer', case['outer'][..., :1]),
                          ('xpos', case['xpos'].astype(float)), ('stop', case['stop'] + 2**31)):
        with pytest.raises(ValueError):
            device.run(**(case | {name: invalid}))


@pytest.mark.simulator
@pytest.mark.parametrize(('regions', 'points'), [(0, 3), (2, 0)])
def test_kernel_empty_tables(execute, regions, points):
    execute(_case(np.float32, 7, regions, points))
