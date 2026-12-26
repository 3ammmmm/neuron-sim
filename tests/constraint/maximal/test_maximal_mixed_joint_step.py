"""Independent dense spatial replay of an ordered joint graph, then the kernel against the reference.

The kernel cases compare independent NKI and scheduled trn2 trajectories with the reference step.
"""

import subprocess
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_mixed_joint_step import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_mixed_joint_step.reference import Joint, run
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _scene(dtype, count=1):
    rng = np.random.default_rng(2016)

    def vectors():
        return rng.uniform(-0.25, 0.25, (count, 5, 3)).astype(dtype)

    quat = np.concatenate((np.ones((count, 5, 1)), vectors() / 4), axis=-1)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    anchor = vectors()[:, :2] / 3
    joints = [Joint('ball', (0, 1), anchor),
              Joint('hinge', (1, 2), -anchor, local_axis=((0, 1, 0), (0, 0.99, 0.1)),
                    reference=6.25, limits=(6.6, 7), target_speed=0.42, max_force=1.2),
              Joint('slider', (2, 3), anchor, local_axis=(1, 1, 0), refquat=(0.96, 0, 0, 0.28),
                    limits=(-1, -0.12), target_speed=-0.3, max_force=0.65)]
    inertia = np.array([[1.3, 0.1, 0], [0.1, 1, -0.05], [0, -0.05, 1.1]], dtype=dtype)
    return dict(xpos=vectors(), xquat=quat.astype(dtype), velocity=vectors(), omega=vectors(),
                mass=rng.uniform(0.8, 1.5, (count, 5)).astype(dtype),
                inertia=np.tile(inertia, (count, 5, 1, 1)), force=vectors(), torque=vectors(),
                gravity=np.array([0.1, 0, -1.5], dtype=dtype), dt=np.linspace(0.05, 0.09, count, dtype=dtype),
                joints=joints, beta=dtype(0.032), iterations=4, fixed=np.zeros((count, 5), bool),
                kinematic=np.zeros((count, 5), bool))


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3)


def _cross(vector):
    return np.cross(vector, np.eye(3)).T


def _replay(data, env):
    dtype = data['xpos'].dtype
    count, bodies = data['mass'].shape
    joints, rounds = data['joints'], data['iterations']

    def value(raw, *tail):
        return np.broadcast_to(np.asarray(raw, dtype=dtype), (count, *tail))[env].astype(float)

    pos, quat = (data[key][env].astype(float) for key in ('xpos', 'xquat'))
    rotations = np.array([_rotation(item) for item in quat])
    step = float(data['dt'][env])
    gain = float(data['beta']) / step
    twist = np.hstack([data[key][env] for key in ('velocity', 'omega')]).astype(float)
    inverse = np.zeros((bodies, 6, 6))
    movable = (data['mass'][env] > 0) & ~data['fixed'][env] & ~data['kinematic'][env]
    for body in np.flatnonzero(movable):
        mass = float(data['mass'][env, body])
        rotation = rotations[body]
        world = rotation @ data['inertia'][env, body] @ rotation.T
        inverse[body, :3, :3] = np.eye(3) / mass
        inverse[body, 3:, 3:] = np.linalg.inv(world)
        spin = twist[body, 3:]
        net = data['torque'][env, body] - np.cross(spin, world @ spin)
        twist[body, 3:] += step * np.linalg.solve(world, net)
        twist[body, :3] += step * (data['gravity'].astype(float) + data['force'][env, body].astype(float) / mass)

    history = [twist.copy()]
    motor = np.zeros((rounds + 1, len(joints)))
    limit = np.zeros((*motor.shape, 2))
    inactive = np.ones((rounds, len(joints)), bool)
    for turn in range(1, rounds + 1):
        for index, joint in enumerate(joints):
            left, right = joint.body_id
            pair = [left, right]
            if not np.broadcast_to(joint.valid, (count,))[env] or not movable[pair].any():
                continue
            inactive[turn - 1, index] = False
            metric = np.zeros((12, 12))
            metric[:6, :6], metric[6:, 6:] = inverse[pair]
            state = twist[pair].ravel()
            arms = np.einsum('ijk,ik->ij', rotations[pair], value(joint.local_anchor, 2, 3))
            gap = pos[right] + arms[1] - pos[left] - arms[0]
            identity = np.eye(3)
            point = np.hstack((-identity, _cross(arms[0]), identity, -_cross(arms[1])))
            angular = np.zeros((3, 12))
            angular[:, 3:6], angular[:, 9:] = -identity, identity
            rows, error = point, gap
            hinge = joint.kind == 'hinge'
            if joint.kind != 'ball':
                axes = value(joint.local_axis, 2, 3)
                axes /= np.linalg.norm(axes, axis=1, keepdims=True)
                axis = rotations[left] @ axes[0]
                transverse = np.linalg.svd(axis[None])[2][1:]
                if hinge:
                    other = rotations[right] @ axes[1]
                    rows = np.vstack((point, -transverse @ _cross(other) @ angular))
                    error = np.r_[gap, transverse @ other]
                    axial = axis @ angular
                    relative = np.empty(4)
                    mujoco.mju_mulQuat(relative, quat[left] * [1, -1, -1, -1], quat[right])
                    angle = 2 * np.arctan2(relative[1:] @ axes[0], relative[0])
                    coord = angle + 2 * np.pi * np.round((value(joint.reference) - angle) / (2 * np.pi))
                else:
                    point[:, 3:6] += _cross(gap)
                    rows = np.vstack((transverse @ point, angular))
                    target, rotation_error = np.empty(4), np.empty(3)
                    mujoco.mju_mulQuat(target, quat[left], value(joint.refquat, 4))
                    mujoco.mju_subQuat(rotation_error, quat[right], target)
                    error = np.r_[transverse @ gap, _rotation(target) @ rotation_error]
                    axial, coord = axis @ point, axis @ gap
            response = rows @ metric @ rows.T
            state -= metric @ rows.T @ np.linalg.solve(response, rows @ state + gain * error)
            if joint.kind != 'ball':
                direction = metric @ axial
                denom = axial @ direction
                low, high = value(joint.limits, 2)
                for side, bound in enumerate((low, high)):
                    sign = 1 - 2 * side
                    depth = sign * (bound - coord)
                    if depth >= 0:
                        previous = limit[turn - 1, index, side]
                        total = max(0, previous + (gain * depth - sign * (axial @ state)) / denom)
                        state += sign * (total - previous) * direction
                        limit[turn, index, side] = total
                budget = value(joint.max_force) * step
                old = motor[turn - 1, index]
                desired = old + (value(joint.target_speed) - axial @ state) / denom
                total = min(0 if coord >= high else budget, max(0 if coord <= low else -budget, desired))
                state += (total - old) * direction
                motor[turn, index] = total
            twist[pair] = state.reshape(2, 6)
        history.append(twist.copy())

    for body in np.flatnonzero(movable):
        pos[body] += step * twist[body, :3]
        mujoco.mju_quatIntegrate(quat[body], rotations[body].T @ twist[body, 3:], step)
    return dict(velocity=twist[:, :3], omega=twist[:, 3:], xpos=pos, xquat=quat,
                velocity_history=np.array(history)[..., :3], omega_history=np.array(history)[..., 3:],
                limit_impulse=limit, motor_impulse=motor, no_response=inactive)


def _reference_compare(key, actual, want):
    want = np.asarray(want, dtype=float)
    assert actual.shape == want.shape
    ratio = abs(actual.astype(float) - want) / (16 * np.finfo(actual.dtype).eps * (1 + abs(want)))
    assert ratio.max(initial=0) <= 1, (key, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
    return ratio.max(initial=0)


def _check(data):
    originals = {key: item.copy() for key, item in data.items() if isinstance(item, np.ndarray)}
    expected = [_replay(data, env) for env in range(len(data['xpos']))]
    result = run(**data)
    dtype = data['xpos'].dtype
    peak = 0
    for key, actual in result._asdict().items():
        want = np.array([row[key] for row in expected])
        if key == 'no_response':
            np.testing.assert_array_equal(actual, want, strict=True)
            continue
        assert actual.dtype == dtype
        peak = max(peak, _reference_compare(key, actual, want))
    fixed = data['fixed'] | data['kinematic'] | (data['mass'] == 0)
    for key in ('xpos', 'xquat', 'velocity', 'omega'):
        assert getattr(result, key)[fixed].tobytes() == originals[key][fixed].tobytes()
    for key in ('velocity', 'omega'):
        history = getattr(result, key + '_history').swapaxes(1, 2)[fixed]
        assert history.tobytes() == np.broadcast_to(originals[key][fixed, None], history.shape).tobytes()
    for totals in (result.motor_impulse, result.limit_impulse):
        blocked = totals[:, 1:][result.no_response]
        assert blocked.tobytes() == np.zeros_like(blocked).tobytes()
    for key, original in originals.items():
        assert original.tobytes() == data[key].tobytes()
    return result


@pytest.mark.parametrize('graph', ['chain', 'loop', 'fixed', 'disconnected'])
def test_replay(dtype, graph):
    data = _scene(dtype, 129)
    if graph == 'loop':
        data['joints'].append(Joint('ball', (3, 0)))
    elif graph == 'fixed':
        data['fixed'][:, 0] = True
        data['kinematic'][::3, 3] = True
        data['mass'][1::3, 2] = 0
    elif graph == 'disconnected':
        data['joints'][1] = data['joints'][1]._replace(valid=np.arange(129) % 3 == 1)
        data['joints'].append(Joint('hinge', (3, 4), valid=np.arange(129) != 128))
    result = _check(data)
    assert np.any(result.limit_impulse[:, 1:] != result.limit_impulse[:, :-1])
    assert np.any(result.motor_impulse[:, 1:] != 0)
    assert np.any(result.limit_impulse[:, 2:] != result.limit_impulse[:, 1:-1])


def test_latest_velocity_and_order(dtype):
    data = _scene(dtype)
    for key in ('velocity', 'omega', 'force', 'torque', 'gravity', 'xpos'):
        data[key].fill(0)
    data['xquat'][:] = [1, 0, 0, 0]
    data['mass'].fill(1)
    data['velocity'][0, 0, 0] = 8
    data['iterations'] = 1
    data['joints'] = [Joint('ball', (0, 1)), Joint('hinge', (1, 2)), Joint('slider', (2, 3))]
    _reference_compare('forward', _check(data).velocity[0, :, 0], [4, 2, 1, 1, 0])
    data['joints'].reverse()
    _reference_compare('reverse', _check(data).velocity[0, :, 0], [4, 4, 0, 0, 0])
    data['joints'].reverse()
    data['joints'][1] = data['joints'][1]._replace(valid=False)
    _reference_compare('disabled', _check(data).velocity[0, :, 0], [4, 4, 0, 0, 0])


@pytest.mark.parametrize('case', ['empty', 'zero_rounds', 'disabled', 'immovable'])
def test_free_paths(dtype, case):
    data = _scene(dtype, 7)
    if case == 'empty':
        data['joints'] = []
    elif case == 'zero_rounds':
        data['iterations'] = 0
    elif case == 'disabled':
        data['joints'] = [joint._replace(valid=False) for joint in data['joints']]
    else:
        data['fixed'][:, :4] = True
    result = _check(data)
    assert result.no_response.all()
    assert not result.motor_impulse.any() and not result.limit_impulse.any()
    for history in (result.velocity_history, result.omega_history):
        assert history.tobytes() == np.broadcast_to(history[:, :1], history.shape).tobytes()


@pytest.mark.parametrize('kind', ['ball', 'hinge', 'slider'])
def test_rank_rejection_blocks_axis(dtype, kind):
    data = _scene(dtype)
    data['fixed'][:, 0] = True
    data['xquat'][:] = [1, 0, 0, 0]
    data['mass'][:, 1] = 1 / np.finfo(dtype).eps**2
    data['inertia'][:, 1] = np.eye(3)
    data['joints'] = [Joint(kind, (0, 1), ((0, 0, 0), (1, 0, 0)), limits=(1, 2), target_speed=2, max_force=3)]
    result = run(**data)
    free = _replay(dict(data, joints=[]), 0)
    assert result.no_response.all()
    assert not result.motor_impulse.any() and not result.limit_impulse.any()
    for key in ('velocity_history', 'omega_history', 'xpos', 'xquat'):
        _reference_compare(key, getattr(result, key)[0], free[key])
    for history in (result.velocity_history, result.omega_history):
        assert history.tobytes() == np.broadcast_to(history[:, :1], history.shape).tobytes()


@pytest.mark.parametrize('kind', ['hinge', 'slider'])
def test_stop_and_step_budget(dtype, kind):
    data = _scene(dtype, 3)
    for key in ('velocity', 'omega', 'force', 'torque', 'gravity', 'xpos'):
        data[key].fill(0)
    data['xquat'][:] = [1, 0, 0, 0]
    data['fixed'][:, 0] = True
    data['mass'].fill(1)
    data['inertia'][:] = np.eye(3)
    data['dt'].fill(0.125)
    data['joints'] = [Joint(kind, (0, 1), limits=((0, 1), (-1, 0), (0, 0)), target_speed=2, max_force=1)]
    speed = 'omega' if kind == 'hinge' else 'velocity'
    data[speed][:, 1, 2] = [-1, 1, -1]
    result = _check(data)
    for turn in range(1, data['iterations'] + 1):
        np.testing.assert_array_equal(result.motor_impulse[:, turn, 0], [0.125, 0, 0])
        lower = 1 if turn == 1 else 0.875
        np.testing.assert_array_equal(result.limit_impulse[:, turn, 0], [[lower, 0], [0, 1], [1, 0]])


CASES = [('chain', 1, 1), ('loop', 7, 3), ('broken', 129, 4), ('fixed', 7, 2),
         ('disabled', 7, 2), ('stops', 7, 3), ('rejected', 7, 2), ('zero', 1, 0), ('empty', 7, 2)]


def _inputs(case, count, rounds):
    data = _scene(np.float32, count)
    data['iterations'] = rounds
    joints = data['joints']
    if case == 'loop':
        joints.append(numpy_ref.Joint('ball', (3, 0)))
    elif case == 'broken':
        joints[1] = joints[1]._replace(valid=np.arange(count) % 3 == 1)
        joints[2] = joints[2]._replace(valid=np.arange(count) != 128)
    elif case == 'fixed':
        data['fixed'][:, 0] = True
        data['kinematic'][::3, 3] = True
        data['mass'][1::3, 2] = 0
        data['velocity'][:, 0, 1] = -0.
    elif case == 'disabled':
        data['joints'] = [joint._replace(valid=False) for joint in joints]
    elif case == 'rejected':
        data['fixed'][:, :2] = True
        data['xquat'][:] = [1, 0, 0, 0]
        joints[1] = joints[1]._replace(local_axis=((0, 0, 1), (0, 0, -1)))
    elif case == 'stops':
        joints[1] = joints[1]._replace(limits=np.tile([5.5, 5.9], (count, 1)), target_speed=-1.)
        joints[2] = joints[2]._replace(limits=(.6, 1.), target_speed=1.)
    elif case == 'empty':
        data['joints'] = []
    return data


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    programs = {}

    def launch(key, leaf, args):
        from nki import _config

        from neuron_sim.runtime import conv as _conv

        if key not in programs:
            tools = compiled_support.namespace()
            folder = tmp_path_factory.mktemp(leaf.segment)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = tools['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
            assert neff and Path(neff).stat().st_size and outputs is not None
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            programs[key] = folder
            return outputs
        folder = programs[key]
        work = folder / 'sg00'
        graph, = work.glob('bir_debug.*after-hbm_usage*.json')
        root = Path(find_spec('neuronxcc').origin).parent
        for name, value in zip(leaf.reads, args, strict=True):
            path = work / f'{name}.npy'
            assert path.exists()
            np.save(path, value)
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(leaf.writes))]
        for path in paths:
            path.unlink()
        subprocess.run([root / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                        f'--program-dir={folder}', f'--act-root-json={root}/pwp/pwp_bin_trainium/act_info.json'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return launch


def _kernel_compare(actual, expected, data):
    assert actual._fields == expected._fields
    peak = 0.
    worst = None
    for name, value in actual._asdict().items():
        ref = getattr(expected, name)
        assert value.shape == ref.shape and value.dtype == ref.dtype
        if name == 'no_response':
            np.testing.assert_array_equal(value, ref)
            continue
        assert value.dtype == np.float32 and np.isfinite(value).all() and np.isfinite(ref).all()
        target = ref.astype(float)
        ratio = abs(value - target) / (16 * np.finfo(np.float32).eps * (1 + abs(target)))
        if ratio.max(initial=0) > peak:
            peak = ratio.max()
            worst = name, np.unravel_index(ratio.argmax(), ratio.shape)
    assert peak <= 1, (peak, worst)
    fixed = data['fixed'] | data['kinematic'] | (data['mass'] == 0)
    for name in ('velocity', 'omega', 'xpos', 'xquat'):
        assert getattr(actual, name)[fixed].tobytes() == data[name][fixed].tobytes()
    for totals in (actual.limit_impulse, actual.motor_impulse):
        blocked = totals[:, 1:][expected.no_response]
        assert blocked.tobytes() == np.zeros_like(blocked).tobytes()
        assert not totals[:, 0].any()
    for history in (actual.velocity_history, actual.omega_history):
        unchanged = expected.no_response.all(axis=2)
        assert history[:, 1:][unchanged].tobytes() == history[:, :-1][unchanged].tobytes()
        held = history.swapaxes(1, 2)[fixed]
        assert held.tobytes() == np.broadcast_to(held[:, :1], held.shape).tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['level1', pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count,rounds', CASES)
def test_step(level, case, count, rounds, compiled):
    from neuron_sim.constraint.maximal.maximal_mixed_joint_step import kernel
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    data = _inputs(case, count, rounds)
    expected = numpy_ref.run(**data)
    topology = tuple((joint.kind, joint.body_id) for joint in data['joints'])
    batches = (count + 127) // 128
    trace = []
    previous = {}
    free = {}
    initial = {}

    def launch(leaf, *args):
        stage, batch = divmod(len(trace), batches)
        fields = dict(zip(leaf.reads, args, strict=True))
        assert 0 < leaf.sbuf_peak <= _conv.CAPACITY
        if not stage:
            initial[batch] = fields
        else:
            for name in ('velocity', 'omega', 'limit_impulse', 'motor_impulse'):
                if name not in fields:
                    continue
                if name in previous[batch]:
                    assert fields[name].tobytes() == previous[batch][name].tobytes()
                else:
                    assert not fields[name].any()
            for name in ('xpos', 'xquat', 'dt', 'inv_mass', 'inv_inertia'):
                if name in fields:
                    source = free[batch] if name.startswith('inv_') else initial[batch]
                    assert fields[name].tobytes() == source[name].tobytes()
        key = leaf.segment, leaf.shapes, topology if leaf.segment == kernel.BINDING.segment else ()
        outputs = leaf.simulate_batch(*args) if level == 'level1' else compiled(key, leaf, args)
        previous[batch] = dict(zip(leaf.writes, outputs, strict=True))
        if 'no_response' in previous[batch]:
            flags = previous[batch]['no_response']
            assert flags.dtype == np.int32 and np.isin(flags, [0, 1]).all()
        if not stage:
            free[batch] = previous[batch]
        trace.append((stage, batch, leaf.segment))
        return outputs

    with _testing.simulator_only() if level == 'level1' else nullcontext():
        actual = kernel.run(**data, launch=launch)
    stages = ['maximal_free_motion'] + [kernel.BINDING.segment] * (rounds if topology else 0) + [kernel.POSE.segment]
    assert trace == [(stage, batch, name) for stage, name in enumerate(stages) for batch in range(batches)]
    _kernel_compare(actual, expected, data)
    if case == 'rejected':
        assert actual.no_response[:, :, :2].all() and not actual.no_response[:, :, 2].any()
    if case in ('loop', 'broken', 'stops'):
        assert np.any(actual.limit_impulse[:, 2:] != actual.limit_impulse[:, 1:-1])
        assert np.any(actual.motor_impulse[:, 1:] != 0)
