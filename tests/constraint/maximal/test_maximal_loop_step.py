"""Exercise the complete exchange in NKI and trn2 instruction simulation.

The reference is compared with independent graph reachability, MuJoCo rotations and dense spatial solves.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.maximal.maximal_loop_step import reference as loop
from neuron_sim.constraint.maximal.maximal_loop_step import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_loop_step import static as schema
from tests.support.chip_probe import resources


def _scene(model, count):
    data = schema.make_data(model, count, np.float32)
    rng = np.random.default_rng(904)
    for values in (data.xpos, data.velocity, data.omega, data.local_anchor, data.xquat):
        values[:] = rng.normal(0, .2, values.shape)
    data.xquat[:] /= np.linalg.norm(data.xquat, axis=-1, keepdims=True)
    data.inv_mass[:] = rng.uniform(.6, 1.5, data.inv_mass.shape)
    basis = rng.normal(0, .2, data.inv_inertia.shape)
    data.inv_inertia[:] = basis @ basis.swapaxes(-1, -2) + .7 * np.eye(3)
    data.enabled[:] = True
    for name in schema.HISTORY + ('response', 'no_response'):
        getattr(data, name).fill(17)
    return data


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.constraint.maximal.maximal_loop_step import kernel as maximal_loop_step
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    def launch(kernel, data):
        assert maximal_loop_step.BINDING is schema.BINDING
        assert kernel.reads == schema.BINDING.reads and kernel.writes == schema.BINDING.writes
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        before = {spec.name: getattr(data, spec.name).copy() for spec in schema.FIELDS}
        if request.param == 'nki':
            with simulator_only():
                actual = kernel.simulate(data)
        else:
            from tests.support.compiled import compile_trn2

            chunks = {name: [] for name in kernel.writes}
            for args in kernel.batches(data):
                folder = tmp_path_factory.mktemp('loop')
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
                assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
                for name, array in zip(kernel.output_names, outputs, strict=True):
                    target = before[name]
                    assert array.dtype == (np.float32 if target.dtype == np.float32 else np.int32)
                    if target.dtype == bool:
                        assert np.isin(array, [0, 1]).all()
                    chunks[name].append(array.reshape(128 * kernel.G, *target.shape[1:]).astype(target.dtype))
            actual = data.replace(**{name: np.concatenate(parts)[:data.nenv] if parts else np.empty_like(before[name])
                                     for name, parts in chunks.items()})
        for name, original in before.items():
            assert getattr(data, name).tobytes() == original.tobytes()
        return actual

    return launch


def _check(actual, expected, names):
    for name in names:
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.shape == reference.shape and result.dtype == reference.dtype
        if reference.dtype != np.float32:
            np.testing.assert_array_equal(result, reference, err_msg=name)
            continue
        error = abs(result.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float))))
        worst = ratio.max(initial=0)
        assert worst <= 1, name


@pytest.fixture(scope='module')
def graph(execute):
    from neuron_sim.constraint.maximal.maximal_loop_step import kernel as maximal_loop_step

    model = schema.LoopModel(4, [[0, 1], [2, 0], [1, 2], [2, 3], [1, 0]], [23, 7, 19, 4, 2147483647], 1, 1)
    data = _scene(model, 129)
    data.enabled[:128] = np.arange(128)[:, None] & (1 << np.arange(5)) != 0
    data.enabled[0] = True
    data.enabled[-1, 4] = False
    data.local_anchor[~data.enabled] = np.nan
    data.fixed[::3, 1] = True
    data.kinematic[::4, 0] = True
    data.fixed[31] = True
    data.xpos[data.fixed, 1] = -0.
    data.omega[data.kinematic, 2] = -0.
    actual = execute(maximal_loop_step.build(model), data)
    return data, actual, numpy_ref.run(model, data)


def test_topology(graph):
    _, actual, expected = graph
    _check(actual, expected, ('active', 'closure', 'history_id', 'history_body_id'))
    np.testing.assert_array_equal(actual.closure[0], [True, False, False, False, True])
    assert not actual.active[:, 3].any()
    assert actual.history_id[0, 4] == 2147483647


def test_pose(graph):
    data, actual, expected = graph
    _check(actual, expected, ('xpos', 'xquat', 'position_history'))
    assert np.any(actual.xpos != data.xpos) and np.any(actual.xquat != data.xquat)


def test_speed(graph):
    data, actual, expected = graph
    _check(actual, expected, ('velocity', 'omega', 'velocity_history', 'impulse'))
    assert np.any(actual.velocity != data.velocity) and np.any(actual.omega != data.omega)


def test_response(graph):
    _, actual, expected = graph
    _check(actual, expected, ('response', 'no_response'))
    assert actual.no_response[31].all() and actual.active[31].any()
    assert not actual.impulse[actual.no_response].view('u4').any()
    assert not actual.response[~actual.active].view('u4').any()


def test_support(graph):
    data, actual, _ = graph
    support = data.fixed | data.kinematic
    for name in schema.STATE:
        assert getattr(actual, name)[support].tobytes() == getattr(data, name)[support].tobytes()
    assert np.any(actual.velocity_history[0, 0, 0])


def test_open(graph):
    data, actual, _ = graph
    inactive = ~actual.active
    for name in ('velocity_history', 'position_history'):
        assert not getattr(actual, name).swapaxes(1, 2)[inactive].view('u4').any()
    for name in schema.STATE:
        untouched = inactive.all(axis=1)
        assert getattr(actual, name)[untouched].tobytes() == getattr(data, name)[untouched].tobytes()


def test_tail(graph):
    _, actual, expected = graph
    assert not np.array_equal(actual.active[0], actual.active[128])
    for name in schema.BINDING.writes:
        np.testing.assert_allclose(getattr(actual, name)[128].astype(float), getattr(expected, name)[128],
                                   atol=16 * np.finfo(np.float32).eps, rtol=16 * np.finfo(np.float32).eps)


def test_wrong_edge(graph):
    _, actual, expected = graph
    broken = actual.replace(history_body_id=actual.history_body_id[:, ::-1])
    with pytest.raises(AssertionError):
        _check(broken, expected, ('history_body_id',))


def test_cross_environment(graph):
    _, actual, expected = graph
    broken = actual.replace(velocity=np.roll(actual.velocity, 1, axis=0))
    with pytest.raises(AssertionError):
        _check(broken, expected, ('velocity',))


@pytest.mark.simulator
def test_two_steps(execute):
    from neuron_sim.constraint.maximal.maximal_loop_step import kernel as maximal_loop_step

    model = schema.LoopModel(2, [[0, 1], [0, 1]], [37, 5], 2, 2)
    kernel = maximal_loop_step.build(model, G=2)
    data = _scene(model, 7)
    data.local_anchor[:, 1] = data.local_anchor[:, 0]
    data.enabled[:6:2, 1] = False
    data.kinematic[1::3, 0] = True
    first = execute(kernel, data)
    expected = numpy_ref.run(model, data)
    _check(first, expected, kernel.writes)
    enabled = data.enabled.copy()
    enabled[:6, 1] = ~enabled[:6, 1]
    moving = ~data.kinematic
    moving[:, 1] = False
    next_data = first.replace(enabled=enabled, kinematic=moving)
    second = execute(kernel, next_data)
    _check(second, numpy_ref.run(model, expected.replace(enabled=enabled, kinematic=moving)), kernel.writes)
    assert second.active[0].all() and not second.active[1].any()
    assert first.active[6].all() and second.active[6].all()
    assert not second.impulse[1].any() and not second.position_history[1].any()


@pytest.mark.simulator
def test_mass_weighted(execute):
    from neuron_sim.constraint.maximal.maximal_loop_step import kernel as maximal_loop_step

    model = schema.LoopModel(2, [[0, 1], [1, 0]], [9, 2], 1, 1)
    data = schema.make_data(model, 1, np.float32)
    data.inv_mass[:] = [1, 3]
    data.enabled[:] = True
    data.xpos[0, 1] = [4, -8, 12]
    data.velocity[0, 0] = [8, -4, 4]
    actual = execute(maximal_loop_step.build(model), data)
    _check(actual, numpy_ref.run(model, data), schema.BINDING.writes)
    np.testing.assert_array_equal(actual.xpos[0], [[1, -2, 3]] * 2)
    np.testing.assert_array_equal(actual.velocity[0], [[6, -3, 3]] * 2)
    np.testing.assert_array_equal(actual.impulse[0], [[0, 0, 0], [-2, 1, -1]])


@pytest.mark.simulator
def test_zero_rounds(execute):
    from neuron_sim.constraint.maximal.maximal_loop_step import kernel as maximal_loop_step

    model = schema.LoopModel(3, [[0, 1], [1, 2], [2, 0]], [8, 3, 6], 0, 0)
    data = _scene(model, 1)
    actual = execute(maximal_loop_step.build(model), data)
    _check(actual, numpy_ref.run(model, data), schema.BINDING.writes)
    for name in schema.STATE:
        assert getattr(actual, name).tobytes() == getattr(data, name).tobytes()
    assert actual.velocity_history.any() and actual.position_history.any() and not actual.impulse.any()


@pytest.mark.simulator
def test_empty(execute):
    from neuron_sim.constraint.maximal.maximal_loop_step import kernel as maximal_loop_step

    model = schema.LoopModel(2, np.empty((0, 2), np.int32), np.empty(0, np.int32), 1, 2)
    data = _scene(model, 1)
    actual = execute(maximal_loop_step.build(model), data)
    _check(actual, numpy_ref.run(model, data), schema.BINDING.writes)


RING = ((0, 1), (1, 2), (2, 0))
IDS = (23, 7, 19)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_scene(dtype, edges=RING, ids=IDS, count=7, rounds=(2, 3)):
    model = schema.LoopModel(int(np.max(edges)) + 1, edges, ids, *rounds)
    data = schema.make_data(model, count, dtype)
    rng = np.random.default_rng(903)
    for field in (data.xpos, data.velocity, data.omega, data.local_anchor, data.xquat):
        field[:] = rng.normal(0, 0.25, field.shape)
    data.xquat[:] /= np.linalg.norm(data.xquat, axis=-1, keepdims=True)
    data.inv_mass[:] = rng.uniform(0.25, 1.6, data.inv_mass.shape)
    basis = rng.normal(0, 0.25, data.inv_inertia.shape)
    data.inv_inertia[:] = basis @ basis.swapaxes(-1, -2) + 0.5 * np.eye(3)
    data.enabled[:] = True
    return model, data


def _connected(model, enabled, slot, earlier):
    start, target = model.body_id[slot]
    reached = {start}
    for _ in range(model.nbody):
        for other in np.flatnonzero(enabled):
            if other == slot or (earlier and model.joint_id[other] > model.joint_id[slot]):
                continue
            pair = set(model.body_id[other])
            if reached & pair:
                reached.update(pair)
    return enabled[slot] and target in reached


def _reference(model, data, env):
    active, closure = (np.array([_connected(model, data.enabled[env], slot, earlier)
                                for slot in range(model.nlink)]) for earlier in (False, True))
    order = sorted(np.flatnonzero(active), key=model.joint_id.__getitem__)
    position = data.xpos[env].astype(float)
    quat = data.xquat[env].astype(float)
    speeds = np.column_stack((data.velocity[env], data.omega[env])).astype(float).ravel()
    support = data.fixed[env] | data.kinematic[env]
    inverse = np.zeros((speeds.size, speeds.size))
    for body in np.flatnonzero(~support):
        offset = 6 * body
        inverse[offset:offset+3, offset:offset+3] = np.eye(3) * data.inv_mass[env, body]
        inverse[offset+3:offset+6, offset+3:offset+6] = data.inv_inertia[env, body]

    def constraint(slot, world=False):
        jac = np.zeros((3, speeds.size))
        points = []
        for side, body in enumerate(model.body_id[slot]):
            frame = np.empty(9)
            mujoco.mju_quat2Mat(frame, quat[body])
            rotation = frame.reshape(3, 3)
            arm = data.local_anchor[env, slot, side].astype(float)
            offset = np.empty(3)
            mujoco.mju_rotVecQuat(offset, arm, quat[body])
            points.append(position[body] + offset)
            angular = np.cross(np.eye(3), offset).T
            if not world:
                angular = angular @ rotation
            jac[:, 6*body:6*body+6] = (2*side - 1) * np.hstack((np.eye(3), angular))
        return points[1] - points[0], jac

    pos_hist = np.zeros((model.position_iterations + 1, model.nlink, 3))
    for step in range(len(pos_hist)):
        if step:
            for slot in order:
                error, jac = constraint(slot)
                block = jac @ inverse @ jac.T
                if block.any():
                    correction = (inverse @ jac.T @ np.linalg.solve(block, -error)).reshape(-1, 6)
                    for body in model.body_id[slot]:
                        position[body] += correction[body, :3]
                        mujoco.mju_quatIntegrate(quat[body], correction[body, 3:], 1.)
        for slot in order:
            pos_hist[step, slot] = constraint(slot)[0]

    jac = np.zeros((model.nlink, 3, speeds.size))
    for slot in order:
        jac[slot] = constraint(slot, world=True)[1]
    for body in range(model.nbody):
        frame = np.empty(9)
        mujoco.mju_quat2Mat(frame, quat[body])
        angular = slice(6*body + 3, 6*body + 6)
        rotation = frame.reshape(3, 3)
        inverse[angular, angular] = rotation @ inverse[angular, angular] @ rotation.T
    response = jac @ inverse @ jac.swapaxes(1, 2)
    rows = jac[order].reshape(-1, speeds.size)
    matrix = rows @ inverse @ rows.T
    live = matrix.diagonal() > 0
    lower = np.tril(matrix[np.ix_(live, live)])
    total = np.zeros(len(rows))
    vel_hist = np.zeros((model.velocity_iterations + 1, model.nlink, 3))
    for step in range(len(vel_hist)):
        if step:
            total[live] -= np.linalg.solve(lower, (rows @ speeds + matrix @ total)[live])
        updated = speeds + inverse @ rows.T @ total
        vel_hist[step] = jac @ updated
    impulse = np.zeros((model.nlink, 3))
    impulse[order] = total.reshape(-1, 3)
    spatial = updated.reshape(-1, 6)
    return dict(active=active, closure=closure, history_id=np.where(active, model.joint_id, -1),
                history_body_id=np.where(active[:, None], model.body_id, -1), no_response=~response.any(axis=(1, 2)),
                xpos=position, xquat=quat, velocity=spatial[:, :3], omega=spatial[:, 3:], impulse=impulse,
                position_history=pos_hist, velocity_history=vel_hist, response=response)


def _ratio(actual, expected):
    error = abs(actual.astype(float) - expected)
    return (error / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected)))).max(initial=0)


def _reference_check(model, data):
    before = {field.name: getattr(data, field.name).copy() for field in schema.FIELDS}
    result = loop.run(model, data)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(data, name), value)
        if name not in schema.BINDING.writes:
            np.testing.assert_array_equal(getattr(result, name), value)
    references = [_reference(model, data, env) for env in range(data.nenv)]
    worst = 0.
    for name in schema.BINDING.writes:
        actual = getattr(result, name)
        expected = np.stack([ref[name] for ref in references])
        assert actual.shape == expected.shape and actual.dtype == before[name].dtype
        if actual.dtype.kind != 'f':
            np.testing.assert_array_equal(actual, expected)
        else:
            ratio = _ratio(actual, expected)
            assert ratio <= 1, (name, ratio)
            worst = max(worst, ratio)
    prescribed = data.fixed | data.kinematic | ~result.active.any(axis=1)[:, None]
    for name in schema.STATE:
        np.testing.assert_array_equal(getattr(result, name)[prescribed], before[name][prescribed])
    for name in ('impulse', 'response'):
        assert not getattr(result, name)[result.no_response].any()
    for history in (result.position_history, result.velocity_history):
        assert not history.swapaxes(1, 2)[~result.active].any()
    return result


def test_ring(dtype):
    model, data = _reference_scene(dtype)
    result = _reference_check(model, data)
    assert result.active.all() and result.closure[:, 0].all()
    assert not np.array_equal(result.xquat, data.xquat)


def test_open_reclose(dtype):
    model, data = _reference_scene(dtype)
    closed = _reference_check(model, data)
    closed.enabled[::2, 1] = False
    opened = _reference_check(model, closed)
    assert not opened.active[::2].any() and opened.active[1::2].all()
    opened.enabled[:] = True
    opened.enabled[1::2, 0] = False
    assert _reference_check(model, opened).active[::2].all()


def test_moving_support(dtype):
    model, data = _reference_scene(dtype)
    data.kinematic[:, 1] = True
    data.fixed[::2, 0] = True
    data.velocity[::2, 0] = data.omega[::2, 0] = 0
    result = _reference_check(model, data)
    assert result.no_response[::2, 0].all()
    assert result.velocity_history[::2, -1, 0].any()


def test_redundant_and_bridge(dtype):
    model, data = _reference_scene(dtype, (*RING, (1, 0), (2, 3)), (*IDS, 33, 4))
    data.local_anchor[:, 3] = data.local_anchor[:, 0, ::-1]
    data.enabled[::2, 2] = False
    result = _reference_check(model, data)
    np.testing.assert_array_equal(result.active[0], [True, False, False, True, False])
    np.testing.assert_array_equal(result.velocity[:, 3], data.velocity[:, 3])


def test_mass_weighted_parallel_links(dtype):
    model = schema.LoopModel(2, ((0, 1), (1, 0)), (4, 9), 1, 1)
    data = schema.make_data(model, 1, dtype)
    data.enabled[:] = True
    data.inv_mass[:] = [1, 0.25]
    data.xpos[0, 1, 0] = 5
    data.velocity[0, 0, 2] = 5
    result = _reference_check(model, data)
    np.testing.assert_array_equal(result.xpos[0, :, 0], [4, 4])
    np.testing.assert_array_equal(result.velocity[0, :, 2], [1, 1])
    np.testing.assert_array_equal(result.impulse[0, :, 2], [4, 0])


def test_reversed_numbering(dtype):
    model, data = _reference_scene(dtype)
    data.kinematic[:, 0] = True
    original = _reference_check(model, data)
    reverse = schema.LoopModel(3, 2 - model.body_id[::-1, ::-1], model.joint_id[::-1], 2, 3)
    fields = {name: getattr(data, name)[:, ::-1] for name in schema.BINDING.reads}
    fields['local_anchor'] = fields['local_anchor'][:, :, ::-1]
    flipped = _reference_check(reverse, data.replace(**fields))
    for name in (*schema.STATE, 'response', 'impulse', 'position_history', 'velocity_history'):
        sign = -1 if name in ('impulse', 'position_history', 'velocity_history') else 1
        axis = 2 if name.endswith('_history') else 1
        expected = sign * np.flip(getattr(original, name), axis=axis).astype(float)
        assert _ratio(getattr(flipped, name), expected) <= 1, name


def test_overlapping_loops(dtype):
    model, data = _reference_scene(dtype, (*RING, (1, 3), (3, 2)), (*IDS, 2, 31))
    data.enabled[1:6, :] = ~np.eye(5, dtype=bool)
    data.enabled[6] = False
    result = _reference_check(model, data)
    assert result.closure[0].sum() == 2
    assert result.active[2].sum() == 4


@pytest.mark.parametrize('rounds', [(0, 0), (0, 2), (2, 0)])
def test_independent_layers(dtype, rounds):
    model, data = _reference_scene(dtype, count=1, rounds=rounds)
    result = _reference_check(model, data)
    if not rounds[0]:
        np.testing.assert_array_equal(result.xquat, data.xquat)
    if not rounds[1]:
        np.testing.assert_array_equal(result.velocity, data.velocity)
        assert not result.impulse.any()


def test_exchange(dtype):
    assert loop.BINDING is schema.BINDING
    assert set(loop.BINDING.reads + loop.BINDING.writes) == {spec.name for spec in schema.FIELDS}
    model, data = _reference_scene(dtype, count=129)
    data.enabled[1::2] = False
    data.fixed[::2] = True
    data.xpos[..., 1] = data.velocity[..., 2] = data.omega[..., 0] = -0.
    result = loop.run(model, data)
    np.testing.assert_array_equal(result.active, data.enabled)
    assert result.no_response.all()
    for name in schema.STATE:
        assert getattr(result, name).tobytes() == getattr(data, name).tobytes()
    with pytest.raises(ValueError, match='local_anchor'):
        loop.run(model, data.replace(local_anchor=data.local_anchor[:, :-1]))


@pytest.mark.parametrize('edges, ids', [(RING, (5, 5, 7)), (((0, 0),), (1,)), (((0, 3),), (2,))])
def test_bad_topology(edges, ids):
    with pytest.raises(ValueError):
        schema.LoopModel(3, edges, ids, 1, 1)


def test_called_by_name(dtype):
    """By name the operator takes its LoopModel and LoopData: the reference on cpu, build and launch on a device."""
    from neuron_sim import ops

    operator = ops.get('maximal_loop_step')
    assert operator.invocation == 'ports' and operator.devices == ('reference',) and operator.launchable
    model, data = _reference_scene(dtype)
    expected = loop.run(model, data)
    actual = ops.run('maximal_loop_step', model, data)
    for name in schema.BINDING.writes:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)
    with pytest.raises(ops.DeviceUnavailable, match='ops.build'):
        ops.run('maximal_loop_step', model, data, device='simulator')


@pytest.mark.simulator
def test_built_by_name(execute):
    from neuron_sim import ops

    model = schema.LoopModel(2, [[0, 1], [1, 0]], [9, 2], 1, 1)
    data = _scene(model, 3)
    kernel = ops.build('maximal_loop_step', model)
    _check(execute(kernel, data), numpy_ref.run(model, data), schema.BINDING.writes)
