"""Independent rigid-motion and per-body checks for kinetic views.

Run the same runtime snapshots through NKI and compiled trn2 simulation.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.sensors.observation.view_kinetic_partition.reference import view_kinetic_partition
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _matvec(matrix, vector):
    return np.einsum('...ij,...j->...i', matrix, vector)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.fixture
def check(dtype):
    ratios = []

    def compare(actual, expected):
        assert actual.dtype == dtype
        reference = np.asarray(expected, np.float64)
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
        ratio = np.max(np.abs(actual.astype(np.float64) - reference) / bound, initial=0)
        assert ratio <= 1, (actual, expected, ratio)
        ratios.append(ratio)

    yield compare


def _reference_snapshot(dtype, nenv, nbody, nset):
    rng = np.random.default_rng(26)
    shape = (nenv, nbody, 3)
    vectors = [rng.uniform(-1, 1, shape).astype(dtype) for _ in range(3)]
    mass = rng.uniform(0.5, 2, shape[:2]).astype(dtype)
    tensor = np.array([[2, 0.5, -0.25], [0.5, 2.5, 0.25], [-0.25, 0.25, 2]], dtype)
    inertia = mass[..., None, None] * tensor
    membership = np.ones((nenv, nset, nbody), bool)
    dynamic = np.ones_like(mass, bool)
    return *vectors, mass, inertia, membership, dynamic


def _reference(position, velocity, spin, mass, inertia):
    center = np.average(position, axis=0, weights=mass)
    mean = np.average(velocity, axis=0, weights=mass)
    gram = np.zeros((3, 3))
    momentum = np.zeros(3)
    total = 0.0
    for point, speed, angular, weight, tensor in zip(position, velocity, spin, mass, inertia, strict=True):
        basis = np.cross(np.eye(3), point - center)
        gram += weight * basis @ basis.T + tensor
        momentum += weight * basis @ speed + tensor @ angular
        total += 0.5 * (weight * (speed @ speed) + angular @ tensor @ angular)
    fit = np.linalg.solve(gram, momentum)
    translation = 0.5 * mass.sum() * (mean @ mean)
    rotation = 0.5 * fit @ gram @ fit
    return mass.sum(), center, mean, gram, momentum, fit, total, translation, rotation, total - translation - rotation


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_independent_body_sum(dtype, check, nenv):
    args = _reference_snapshot(dtype, nenv, 6, 3)
    membership, dynamic = args[-2:]
    dynamic[::2, 4] = False
    membership[:, 1, 2:] = False
    membership[:, 2, :3] = False
    membership[::2, 2, 1] = True
    for field in args[:-2]:
        field[~dynamic] = np.nan if field.ndim > 2 else 3
    for field in args:
        field.setflags(write=False)
    partition = view_kinetic_partition(*args)
    np.testing.assert_array_equal(partition.rank, 3)
    energy_sum = partition.translational + partition.rotational + partition.internal
    for env, group in np.ndindex(nenv, 3):
        selected = membership[env, group] & dynamic[env]
        expected = _reference(*(field[env, selected].astype(np.float64) for field in args[:-2]))
        for field, reference in zip(partition[:5] + partition[6:], expected, strict=True):
            check(field[env, group], reference)
        check(energy_sum[env, group], expected[6])
    order = np.arange(nenv)[::-1]
    replay = view_kinetic_partition(*(field[order] for field in args))
    for field, reordered in zip(partition, replay, strict=True):
        np.testing.assert_array_equal(reordered, field[order])


@pytest.mark.parametrize('spin', [[0, 0, 0], [1, -2, 3]])
def test_rigid_motion_parallel_axis(dtype, check, spin):
    position, velocity, omega, mass, inertia, members, dynamic = _reference_snapshot(dtype, 1, 2, 1)
    center = np.array([8, -5, 10], dtype)
    mean = np.array([2, -1, 3], dtype)
    radius = np.array([[-3, 0, 0], [1, 0, 0]], dtype)
    position[:] = center + radius
    mass[:] = [1, 3]
    inertia[:] = np.eye(3)
    omega[:] = spin
    velocity[:] = mean + np.cross(omega, radius)
    result = view_kinetic_partition(position, velocity, omega, mass[0], inertia, members, dynamic[0])
    moment = np.diag([2, 14, 14])
    check(result.center, center)
    check(result.center_velocity, mean)
    check(result.inertia, moment)
    check(result.angular_momentum, moment @ spin)
    check(result.angular_velocity, spin)
    check(result.translational, 28)
    check(result.rotational, 0.5 * np.dot(spin, moment @ spin))
    check(result.internal, 0)
    check(result.total, 28 + 0.5 * np.dot(spin, moment @ spin))


def test_switch_and_coincident_bodies(dtype, check):
    args = _reference_snapshot(dtype, 129, 3, 2)
    position, velocity, omega, mass, inertia, membership, dynamic = args
    position.fill(0)
    mass[:] = [1, 1, 0]
    inertia[:] = np.eye(3)
    velocity[:] = [[2, 0, 0], [-2, 0, 0], [np.nan] * 3]
    omega[:] = [[0, 0, 3], [0, 0, -3], [np.nan] * 3]
    membership[:, 1, :2] = False
    before = view_kinetic_partition(*args)
    membership[::2, 0, 0] = False
    dynamic[1::2, 1] = False
    after = view_kinetic_partition(*args)
    check(before.internal[:, 0], 13)
    check(before.rotational[:, 0], 0)
    check(before.translational[:, 0], 0)
    check(after.center_velocity[::2, 0], [-2, 0, 0])
    check(after.angular_velocity[1::2, 0], [0, 0, 3])
    check(after.internal[:, 0], 0)
    check(after.total[:, 0], 6.5)
    for field in after:
        np.testing.assert_array_equal(field[:, 1], 0)


@pytest.mark.parametrize('line', [False, True])
def test_reference_minimum_norm(dtype, check, line):
    args = _reference_snapshot(dtype, 129, 2, 1)
    position, velocity, omega, mass, inertia = args[:5]
    position[:] = [[-1, -1, 0], [1, 1, 0]] if line else 0
    mass.fill(1)
    inertia.fill(0)
    omega[:] = [5, 3, 2]
    velocity[:] = np.cross(omega, position)
    result = view_kinetic_partition(*args)
    np.testing.assert_array_equal(result.rank, 2 if line else 0)
    check(result.angular_velocity, [1, -1, 2] if line else 0)
    check(result.angular_momentum, [4, -4, 8] if line else 0)
    check(result.rotational, 12 if line else 0)
    check(result.internal, 0)


def test_near_singular_row(dtype, check):
    args = _reference_snapshot(dtype, 129, 1, 1)
    position, velocity, omega, mass, inertia = args[:5]
    position.fill(0)
    velocity.fill(0)
    omega[:] = [1, 2, 3]
    mass.fill(1)
    inertia[:] = np.eye(3)
    inertia[128, 0, 0, 0] = np.finfo(dtype).eps
    result = view_kinetic_partition(*args)
    near = np.flatnonzero(inertia[:, 0, 0, 0] < 64 * 3 * np.finfo(dtype).eps)
    np.testing.assert_array_equal(near, [128])
    np.testing.assert_array_equal(result.rank[:128], 3)
    np.testing.assert_array_equal(result.rank[near], 2)
    check(result.angular_velocity[:128], [1, 2, 3])
    check(result.rotational[:128], 7)
    for field in result:
        assert np.isfinite(field).all()
    matrix = inertia[near, 0].astype(np.float64)
    rhs = _matvec(matrix, omega[near, 0].astype(np.float64))
    solution = result.angular_velocity[near, 0].astype(np.float64)
    scale = _matvec(abs(matrix), abs(solution)) + abs(rhs) + 1
    ratio = np.max(abs(_matvec(matrix, solution) - rhs) / (16 * np.finfo(dtype).eps * scale))
    assert ratio <= 1


@pytest.mark.parametrize('shape', [(0, 4, 1), (7, 0, 2), (1, 2, 0), (7, 4, 2)])
def test_empty(dtype, shape):
    args = _reference_snapshot(dtype, *shape)
    args[-2].fill(False)
    result = view_kinetic_partition(*args)
    for field in result:
        assert field.shape[:2] == (shape[0], shape[2])
        np.testing.assert_array_equal(field, 0)


def test_mujoco_articulated_energy():
    model = mujoco.MjModel.from_xml_string('''
    <mujoco><worldbody><body><freejoint/>
      <geom type="box" size=".2 .3 .4" mass="2" pos=".2 0 .1"/>
      <body pos=".5 0 .3"><joint axis="0 1 0"/>
        <geom type="box" size=".1 .2 .3" mass="1" pos="0 .3 .2"/>
      </body>
    </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qpos[-1] = 0.7
    data.qvel[:] = [1, 2, -1, 3, -2, 1, 4]
    mujoco.mj_forward(model, data)
    mujoco.mj_energyVel(model, data)
    motion = np.empty((model.nbody, 6))
    for body in range(model.nbody):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, motion[body], 0)
    axes = data.ximat.reshape(-1, 3, 3)
    tensor = (axes * model.body_inertia[:, None]) @ axes.swapaxes(-1, -2)
    result = view_kinetic_partition(data.xipos[None], motion[None, :, 3:], motion[None, :, :3], model.body_mass,
                                    tensor[None], np.ones((1, 1, model.nbody), bool), model.body_dofnum > 0)
    bound = 16 * np.finfo(np.float64).eps * (1 + data.energy[1])
    assert abs(result.total.item() - data.energy[1]) <= bound
    assert abs((result.translational + result.rotational + result.internal).item() - data.energy[1]) <= bound
    assert result.internal.item() > 0


@pytest.mark.parametrize('index, error', [
    (0, TypeError), (3, ValueError), (4, ValueError), (5, TypeError), (6, ValueError),
])
def test_invalid_inputs(index, error):
    args = list(_reference_snapshot(np.float32, 1, 2, 1))
    args[index] = {0: args[0].astype(float), 3: -args[3], 4: args[4][..., 0],
                   5: args[5].astype(int), 6: args[6][:, :1]}[index]
    with pytest.raises(error):
        view_kinetic_partition(*args)


BOUND = 16 * np.finfo(np.float32).eps


def _compare(actual, expected):
    worst = (0., '')
    for name, reference in expected._asdict().items():
        result = getattr(actual, name)
        assert result.shape == reference.shape
        if name == 'rank':
            assert result.dtype == np.int32
            np.testing.assert_array_equal(result, reference)
            continue
        assert result.dtype == reference.dtype == np.float32
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[expected.mass == 0], 0)
        error = abs(result.astype(float) - reference)
        ratio = error / (BOUND * (1 + abs(reference.astype(float))))
        worst = max(worst, (float(ratio.max()), name))
    assert worst[0] <= 1, worst


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sensors.observation.view_kinetic_partition import kernel as device
    from tests.support import kernel_contract_checks as _testing

    launches = []
    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compile_trn2 = compiled_support.namespace()['compile_trn2']

        def compiled(kernel, *args):
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                path, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(path).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert outputs[kernel.writes.index('rank')].dtype == np.int32
            launches.append(path)
            return outputs

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', compiled)

    def evaluate(args, kernel=None):
        expected = view_kinetic_partition(*args)
        data = device.bind(*args)
        nenv, nset, nbody = data.membership.shape
        kernel = kernel or device.build(nbody=nbody, nset=nset)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                result = kernel.simulate(data)
        else:
            start = len(launches)
            result = kernel.simulate(data)
            assert len(launches) - start == (nenv + 127) // 128
        _compare(result, expected)
        return result

    return evaluate


def _kernel_snapshot(nenv, nbody=4, nset=2):
    rng = np.random.default_rng(126)
    shape = (nenv, nbody, 3)
    vectors = [rng.uniform(-1, 1, shape).astype(np.float32) for _ in range(3)]
    mass = rng.uniform(.5, 2, shape[:2]).astype(np.float32)
    basis = rng.uniform(-.5, .5, (*shape, 3)).astype(np.float32)
    inertia = basis @ basis.swapaxes(-1, -2) + np.eye(3, dtype=np.float32)
    return *vectors, mass, inertia, np.ones((nenv, nset, nbody), bool), np.ones_like(mass, bool)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_overlapping_sets(run, nenv):
    args = _kernel_snapshot(nenv, 6, 3)
    membership, dynamic = args[-2:]
    membership[:, 1, ::2] = False
    membership[:, 2, 1::3] = False
    dynamic[1::3, 2] = False
    if nenv == 129:
        membership[128, 0] = False
        args[1][128] += 2
    result = run(args)
    assert result.mass[0, 0] > result.mass[0, 1] > 0
    if nenv == 129:
        assert result.mass[128, 0] == 0 and result.mass[128, 1] > 0


@pytest.mark.parametrize('spin', [[0, 0, 0], [1, -2, 3]])
def test_rigid(run, spin):
    position, velocity, omega, mass, inertia, membership, dynamic = _kernel_snapshot(1, 2, 1)
    radius = np.array([[-3, 0, 0], [1, 0, 0]], np.float32)
    position[:] = radius + [8, -5, 10]
    mass[:] = [1, 3]
    inertia[:] = np.eye(3)
    omega[:] = spin
    velocity[:] = np.cross(omega, radius) + [2, -1, 3]
    result = run((position, velocity, omega, mass[0], inertia, membership, dynamic[0]))
    np.testing.assert_array_equal(result.inertia[0, 0], np.diag([2, 14, 14]))
    assert result.internal.item() <= BOUND
    assert abs(result.translational.item() - 28) <= BOUND * 29


def test_coincident_internal_and_exclusions(run):
    args = _kernel_snapshot(7)
    position, velocity, omega, mass, inertia, membership, dynamic = args
    position.fill(0)
    mass[:] = [1, 1, 0, 2]
    inertia[:] = np.eye(3)
    velocity[:, :2] = [[2, 0, 0], [-2, 0, 0]]
    omega[:, :2] = [[0, 0, 3], [0, 0, -3]]
    dynamic[:, 3] = False
    membership[:, 1, :2] = False
    for field in (position, velocity, omega, inertia):
        field[:, 2:] = np.nan
    result = run(args)
    np.testing.assert_array_equal(result.internal[:, 0], 13)
    np.testing.assert_array_equal(result.rotational, 0)
    assert (abs(result.translational) <= BOUND).all()


def test_inertia_scale(run):
    args = _kernel_snapshot(7, 2, 1)
    scale = np.array([1e-25, 1e-20, 1e-10, 1., 1e10, 1e20, 1e25], np.float32)
    args[0].fill(0)
    args[4][:] *= scale[:, None, None, None]
    result = run(args)
    np.testing.assert_array_equal(result.rank, 3)


@pytest.mark.simulator
def test_reuse_runtime_inputs(run):
    from neuron_sim.sensors.observation.view_kinetic_partition import kernel as device

    args = _kernel_snapshot(7)
    kernel = device.build(nbody=4, nset=2)
    before = run(args, kernel)
    args[5][::2, 0, :2] = False
    args[6][1::2, 2] = False
    args[1][1::2, 0] *= -1
    args[2][::2, 3] += 1
    after = run(args, kernel)
    assert (after.mass[:, 0] < before.mass[:, 0]).all()
    assert (after.internal[:, 1] != before.internal[:, 1]).all()


@pytest.mark.parametrize('rank', [0, 1, 2])
def test_kernel_minimum_norm(run, rank):
    args = _kernel_snapshot(7, 2, 1)
    position, velocity, omega, mass, inertia = args[:5]
    position[:] = [[-1, -1, 0], [1, 1, 0]] if rank == 2 else 0
    mass.fill(1)
    inertia.fill(0)
    if rank == 1:
        inertia[..., :2, :2] = 1
    omega[:] = [5, 3, 2]
    velocity[:] = np.cross(omega, position)
    result = run(args)
    np.testing.assert_array_equal(result.rank, rank)
    expected = np.array([[0, 0, 0], [4, 4, 0], [1, -1, 2]])[rank]
    assert (abs(result.angular_velocity - expected) <= BOUND * (abs(expected) + 1)).all()


def test_cutoff_tail(run):
    args = _kernel_snapshot(129, 1, 1)
    args[2][:] = [1, 2, 3]
    args[4][:] = np.eye(3)
    args[4][127:, 0, 0, 0] = np.array([4, 2]) * np.finfo(np.float32).eps
    result = run(args)
    np.testing.assert_array_equal(result.rank[:128], 3)
    assert result.rank[128, 0] == 2
    reference = view_kinetic_partition(*args)
    values = np.linalg.eigvalsh(reference.inertia[:, 0])
    cutoff = 3 * np.finfo(np.float32).eps * values[:, -1]
    near = np.flatnonzero(values[:, 0] < 64 * cutoff)
    threshold = abs(values - cutoff[:, None]) < BOUND * (1 + cutoff[:, None])
    assert threshold.sum() <= .01 * threshold.size
    assert near.size <= .02 * len(values)
    matrix = reference.inertia[near, 0].astype(float)
    rhs = reference.angular_momentum[near, 0].astype(float)
    fit = result.angular_velocity[near, 0].astype(float)
    ratio = abs(_matvec(matrix, fit) - rhs) / (BOUND * (_matvec(abs(matrix), abs(fit)) + abs(rhs) + 1))
    assert ratio.max() <= 1
