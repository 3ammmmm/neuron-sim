"""Check each contact row by probing point velocities and applying unit impulses, then the kernel against the reference.

The kernel cases run the same contact batches through NKI and compiled trn2 simulation.
"""

from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_body_response.reference import pgs_body_response
from neuron_sim.solver.pgs.pgs_body_response.reference import pgs_body_response as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference(body_id, frame, arm, active, cvel, inv_mass, inv_inertia):
    nenv, ncon = active.shape
    nbody = cvel.shape[1]
    nrow = 3 * ncon
    frame, arm, cvel, inv_mass, inv_inertia = (
        value.astype(np.float64) for value in (frame, arm, cvel, inv_mass, inv_inertia)
    )
    ndof = 6 * nbody
    result = np.zeros((nenv, nrow, ndof + 1 + nrow))
    for env in range(nenv):
        probes = np.zeros((ndof + 1 + nrow, nbody, 6))
        probes[:ndof] = np.eye(ndof).reshape(ndof, nbody, 6)
        probes[ndof] = cvel[env]
        for slot in np.flatnonzero(active[env]):
            for axis, impulse in enumerate(frame[env, slot]):
                change = probes[ndof + 1 + 3 * slot + axis]
                for side, body in enumerate(body_id[env, slot]):
                    force = impulse if side else -impulse
                    torque = np.cross(arm[env, slot, side], force)
                    change[body, :3] += inv_inertia[env, body] @ torque
                    change[body, 3:] += inv_mass[env, body] * force

        for slot in np.flatnonzero(active[env]):
            points = []
            for side, body in enumerate(body_id[env, slot]):
                spin = np.cross(probes[:, body, :3], arm[env, slot, side])
                points.append(probes[:, body, 3:] + spin)
            result[env, 3 * slot:3 * slot + 3] = frame[env, slot] @ (points[1] - points[0]).T
    return result[..., :ndof], result[..., ndof], result[..., ndof + 1:]


def _reference_check(*inputs):
    expected = _reference(*inputs)
    with np.errstate(all='raise'):
        actual = pgs_body_response(*inputs)
    for value, target in zip(actual, expected, strict=True):
        assert value.dtype == inputs[1].dtype
        np.testing.assert_array_equal(value, target)
    return actual


def _reference_scene(dtype, pairs, nenv=1):
    ncon = len(pairs)
    body_id = np.broadcast_to(np.array(pairs, np.int32).reshape(ncon, 2), (nenv, ncon, 2)).copy()
    frame = np.empty((nenv, ncon, 3, 3), dtype)
    for slot in range(ncon):
        frame[:, slot] = np.roll(np.eye(3), slot, axis=0)
    active = np.ones((nenv, ncon), bool)
    rng = np.random.default_rng(210)
    arm = rng.integers(-4, 5, (nenv, ncon, 2, 3)).astype(dtype) / 2
    cvel = rng.integers(-8, 9, (nenv, 4, 6)).astype(dtype) / 4
    cvel[:, 0] = 0
    inv_mass = np.tile(np.array([0, 0.5, 2, 1], dtype), (nenv, 1))
    tensor = np.array([[4, -1, 1], [-1, 5, 2], [1, 2, 6]], dtype) / 4
    tensors = np.array([tensor * 0, tensor, np.diag([2, 1, 3]), tensor[::-1, ::-1]], dtype)
    inv_inertia = np.tile(tensors, (nenv, 1, 1, 1))
    return body_id, frame, arm, active, cvel, inv_mass, inv_inertia


@pytest.mark.parametrize('pair', [(0, 1), (2, 0), (1, 3)])
@pytest.mark.parametrize('centered', [True, False])
def test_single_contact(dtype, pair, centered):
    inputs = _reference_scene(dtype, [pair])
    if centered:
        inputs[2].fill(0)
    _reference_check(*inputs)


@pytest.mark.parametrize('other', [(1, 3), (3, 1), (2, 3), (3, 2), (2, 1), (0, 3)])
def test_shared_body(dtype, other):
    _, _, matrix = _reference_check(*_reference_scene(dtype, [(1, 2), other]))
    assert bool(np.any(matrix[:, :3, 3:])) == (other != (0, 3))


def test_shared_body_angular_cross_term(dtype):
    """Orthogonal normals cancel translation; torques -Z and +X probe -Iinv[z,x]."""
    inputs = _reference_scene(dtype, [(2, 1), (1, 3)])
    _, frame, arm = inputs[:3]
    frame[0, 1] = np.eye(3)[[1, 2, 0]]
    arm[0, 0, 1] = [0, 1, 0]
    arm[0, 1, 0] = [0, 0, 1]
    _, _, matrix = _reference_check(*inputs)
    assert matrix[0, 0, 3] == matrix[0, 3, 0] == -0.25


def test_only_shared_body_is_fixed(dtype):
    _, _, matrix = _reference_check(*_reference_scene(dtype, [(0, 1), (2, 0)]))
    assert np.all(matrix.diagonal(axis1=1, axis2=2) > 0)
    np.testing.assert_array_equal(matrix[:, :3, 3:], 0)
    np.testing.assert_array_equal(matrix[:, 3:, :3], 0)


def test_swap_one_contact(dtype):
    inputs = _reference_scene(dtype, [(1, 2), (2, 0)])
    body_id, _, arm = inputs[:3]
    jac, velocity, matrix = _reference_check(*inputs)
    body_id[:, 0] = body_id[:, 0, ::-1].copy()
    arm[:, 0] = arm[:, 0, ::-1].copy()
    swapped = _reference_check(*inputs)
    sign = np.array([-1, -1, -1, 1, 1, 1])
    np.testing.assert_array_equal(swapped[0], jac * sign[:, None])
    np.testing.assert_array_equal(swapped[1], velocity * sign)
    np.testing.assert_array_equal(swapped[2], matrix * sign[:, None] * sign)


@pytest.mark.parametrize('mask', [[], [False, False], [True, False, True], [False, True]])
def test_invalid_slots(dtype, mask):
    inputs = _reference_scene(dtype, [(1, 2)] * len(mask))
    body_id, frame, arm, active = inputs[:4]
    active[:] = mask
    body_id[~active] = [-1, 99]
    frame[~active] = np.nan
    arm[~active] = np.nan
    _reference_check(*inputs)


@pytest.mark.parametrize('nenv', [7, 129])
def test_mixed_batch(dtype, nenv):
    inputs = _reference_scene(dtype, [(0, 1), (2, 1), (3, 2)], nenv)
    body_id, _, _, active, _, inv_mass, inv_inertia = inputs
    active[0] = False
    active[1::3, 1] = False
    body_id[1::2, 2] = [1, 3]
    inv_mass[-1, 1] = 0
    inv_inertia[-1, 1] = 0
    _reference_check(*inputs)


def test_oblique_frame_prescribed_motion(dtype):
    inputs = _reference_scene(dtype, [(0, 1)])
    _, frame, arm, _, cvel, inv_mass, inv_inertia = inputs
    frame[:] = [[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]]
    arm[:] = [0, 0, 1]
    cvel[:, 1] = [0, 1, 0, 0, 0, 0]
    inv_mass.fill(0)
    inv_inertia.fill(0)
    _, velocity, matrix = _reference_check(*inputs)
    np.testing.assert_array_equal(velocity, frame[:, :, :, 0].reshape(1, 3))
    np.testing.assert_array_equal(matrix, 0)


def _simulate(kernel, *args):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*args)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def launch(request, tmp_path):
    if request.param == 'level1':
        return _simulate

    from tests.support import compiled as compiler_source

    compiler = compiler_source.fresh()
    batches = count()

    def compiled(kernel, *args):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = compiler.instruction_counts(folder)
        assert counts['TENSOR_TENSOR'] > 0 and counts['TENSOR_REDUCE'] > 0
        return outputs

    return compiled


def _kernel_scene(nenv, pairs, nbody=4):
    rng = np.random.default_rng(121 + nenv)
    ncon = len(pairs)
    mass = rng.uniform(.2, 1, (nenv, nbody)).astype(np.float32)
    mass[:, 0] = 0
    tensor = np.array([[1, .125, .25], [.125, 1, -.125], [.25, -.125, .75]], np.float32)
    return SimpleNamespace(
        nenv=nenv, body_id=np.tile(np.array(pairs, np.int32), (nenv, 1, 1)),
        frame=np.tile(np.eye(3, dtype=np.float32), (nenv, ncon, 1, 1)),
        arm=rng.uniform(-.75, .75, (nenv, ncon, 2, 3)).astype(np.float32),
        active=np.ones((nenv, ncon), bool), cvel=rng.uniform(-1, 1, (nenv, nbody, 6)).astype(np.float32),
        inv_mass=mass, inv_inertia=mass[..., None, None] * tensor)


def _kernel_check(name, actual, target):
    assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
    np.testing.assert_array_equal(actual[target == 0], target[target == 0], strict=True)
    ratio = np.zeros(target.shape, np.float64)
    expected = target[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - expected) / (1 + np.abs(expected))
    index = np.unravel_index(ratio.argmax(), ratio.shape)
    report = f'{name} max={ratio[index]:.10g} env={index[0]} index={tuple(map(int, index[1:]))}'
    assert np.all(ratio <= 16 * np.finfo(np.float32).eps), report


def _run(launch, data, kernel):
    args = tuple(getattr(data, name) for name in kernel.reads)
    with np.errstate(invalid='ignore'):
        expected = reference(*args)
        batches = []
        for batch, inputs in enumerate(kernel.batches(data)):
            indices = np.arange(batch * 128, (batch + 1) * 128)
            indices[indices >= data.nenv] = 0
            for port in (0, 3):
                packed = args[port][indices].astype(np.int32).reshape(kernel.shapes[port])
                np.testing.assert_array_equal(inputs[port], packed, strict=True)
            outputs = launch(kernel, *inputs)
            rows = 3 * data.active.shape[1]
            for output, width in zip(outputs, (6 * data.cvel.shape[1], 1, rows), strict=True):
                assert output.shape == (128, 1, rows, width) and output.dtype == np.float32
            batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    outputs = []
    for name, parts, target in zip(kernel.writes, zip(*batches, strict=True), expected, strict=True):
        actual = np.concatenate(parts).reshape(-1, *target.shape[1:])[:data.nenv]
        _kernel_check(name, actual, target)
        outputs.append(actual)
    np.testing.assert_array_equal(outputs[0], expected[0], strict=True)
    return outputs


@pytest.mark.simulator
def test_level1_empty_capacity():
    from neuron_sim.solver.pgs.pgs_body_response import kernel as pgs_body_response

    kernel = pgs_body_response.build(ncon=0, nbody=2)
    assert kernel.sbuf_peak == 0 and not any(kernel.instructions.values())
    assert _simulate(kernel) == ()


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['center', 'cross', 'same', 'fixed', 'prescribed', 'mixed', 'withdraw', 'bad'])
def test_response(launch, nenv, case):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_body_response import kernel as pgs_body_response

    data = _kernel_scene(nenv, [(0, 1)], 2) if case == 'center' else _kernel_scene(nenv, [(2, 1), (1, 3)])
    if case == 'center':
        data.arm.fill(0)
    elif case == 'cross':
        data.frame[:, 1] = np.eye(3)[[1, 2, 0]]
        data.arm[:, 0, 1] = [0, 1, 0]
        data.arm[:, 1, 0] = [0, 0, 1]
    elif case == 'same':
        data.body_id[:, 0] = [1, 1]
        data.body_id[:, 1] = [3, 3]
        data.arm[:, 1, 1] = data.arm[:, 1, 0]
    elif case == 'fixed':
        data.body_id[:] = [[0, 1], [2, 0]]
    elif case == 'prescribed':
        data.inv_mass.fill(0)
        data.inv_inertia.fill(0)
    elif case == 'mixed':
        data = _kernel_scene(nenv, [(0, 1), (2, 3), (3, 1)])
        data.frame[:, 0] = np.array([[1, -2, 2], [2, 2, 1], [-2, 1, 2]], np.float32) / 3
        data.frame[:, 2] = [[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]]
        data.body_id[1::2, 0] = [3, 2]
        data.active[::3, 1] = False
        data.active[1::5] = False
        data.active[-1] = [True, False, True]
    elif case == 'bad':
        data.cvel[-1, 1, 3] = np.inf
        if nenv > 1:
            data.frame[1, 0, 0, 1] = np.nan

    kernel = pgs_body_response.build(ncon=data.active.shape[1], nbody=data.cvel.shape[1])
    assert kernel.reads == ('body_id', 'frame', 'arm', 'active', 'cvel', 'inv_mass', 'inv_inertia')
    assert kernel.writes == ('efc_J', 'efc_vel', 'matrix')
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY and kernel.instructions['DMA'] == 10
    jac, velocity, matrix = _run(launch, data, kernel)
    if case == 'center':
        np.testing.assert_array_equal(velocity, data.cvel[:, 1, 3:] - data.cvel[:, 0, 3:])
        np.testing.assert_array_equal(matrix, data.inv_mass[:, 1, None, None] * np.eye(3))
    elif case == 'cross':
        for cross in (matrix[:, 0, 3], matrix[:, 3, 0]):
            np.testing.assert_array_equal(cross, -data.inv_inertia[:, 1, 2, 0])
    elif case == 'same':
        assert jac[:, :3, 6:9].any()
        np.testing.assert_array_equal(jac[:, :, 9:12], 0)
        np.testing.assert_array_equal(matrix[:, 3:], 0)
    elif case == 'fixed':
        np.testing.assert_array_equal(matrix[:, :3, 3:], 0)
        np.testing.assert_array_equal(matrix[:, 3:, :3], 0)
        assert np.all(matrix.diagonal(axis1=1, axis2=2) > 0)
    elif case == 'prescribed':
        np.testing.assert_array_equal(matrix, 0)
        assert velocity.any()
    elif case == 'withdraw':
        assert matrix[:, :3, 3:].any()
        data.active[:, 1] = False
        data.active[-1] = False
        data.body_id[~data.active] = [-1, 99]
        data.arm[~data.active] = np.nan
        data.frame[~data.active] = np.inf
        after = _run(launch, data, kernel)
        for field in after:
            np.testing.assert_array_equal(field[:, 3:], 0)
            np.testing.assert_array_equal(field[-1], 0)
        np.testing.assert_array_equal(after[2][:, :, 3:], 0)
        np.testing.assert_array_equal(after[2][:-1, :3, :3], matrix[:-1, :3, :3])
