"""Independent material hat functions and world impulse balances, then the kernel against the reference.

The kernel cases run one physical program on heterogeneous snapshots at both NKI execution levels.
"""

import inspect
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_batch_state import reference as cable_batch_state
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as cable_rigid_exchange
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as numpy_ref
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import static as ports
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange.static import BINDING


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    def rows(value, kind=dtype):
        return np.repeat(np.array(value, dtype=kind)[None], count, axis=0)

    state = cable_batch_state.empty(count, 2, 4, dtype)
    state.cable_id[:] = [19, 5]
    state.reverse[:, 1] = True
    state.node_id[:] = [[8, 3, 7, 4], [4, 7, 3, 8]]
    state.arc[:] = [[0, 1, 3, 6], [6, 3, 1, 0]]
    state.position[..., 0] = [[0, 1, 2, 3], [3, 2, 1, 0]]
    data = {name: getattr(state, name) for name in ports.BINDING.reads[:6]}
    data.update(connection_id=rows([10, 22, 31, 45], int), target_cable=rows([19, 19, 19, 5], int),
                target_node=rows([8, 4, -1, -1], int), coordinate=rows([99, -99, 2, 4]),
                body_id=rows([0, 0, 0, 1], int), anchor=rows([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 1, 0]]),
                rest_length=rows([1, 1, 1, 1]), stiffness=rows([2, 3, 1, 2]), damping=rows([.5, .1, .3, .2]),
                xpos=rows([[1, 3, 0], [0, 4, 1]]), xquat=rows([[0, 0, 0, 1], [1, 0, 0, 0]]),
                body_velocity=rows([[0, 0, 0], [0, 0, 0]]), omega=rows([[0, 0, 1], [0, 1, 0]]),
                dt=rows(.125), frame=rows(0, int), arc_frame=rows(0, int), committed=rows(-1, int),
                history_id=rows([-1] * 4, int), history_impulse=rows(np.zeros((4, 3))))
    return data


def _next(data, result):
    for name in ('committed', 'history_id', 'history_impulse'):
        data[name] = getattr(result, name)
    data['frame'] += 1
    data['arc_frame'] += 1


def test_binding(dtype):
    binding = ports.BINDING
    assert binding is cable_rigid_exchange.BINDING
    assert binding.segment == 'cable_rigid_exchange' and ports.STAGES == ()
    assert tuple(inspect.signature(cable_rigid_exchange.run).parameters) == binding.reads
    data = _case(dtype)
    before = {key: value.copy() for key, value in data.items()}
    result = cable_rigid_exchange.run(*(data[key] for key in binding.reads))
    assert result._fields == binding.writes
    for key, value in data.items():
        np.testing.assert_array_equal(value, before[key])
        assert not any(np.shares_memory(value, output) for output in result)
    assert all(field.dtype == dtype for field in result if field.dtype.kind == 'f')


def _reference(data):
    source = {key: value.astype(float) if value.dtype.kind == 'f' else value for key, value in data.items()}
    expected = {name: np.zeros_like(source['anchor']) for name in
                ('point', 'point_velocity', 'anchor_position', 'anchor_velocity', 'point_force')}
    expected['node_force'] = np.zeros_like(source['position'])
    expected['body_force'] = np.zeros_like(source['xpos'])
    expected['body_torque'] = np.zeros_like(source['xpos'])
    expected['tension'] = np.zeros_like(source['coordinate'])
    for index, cable in np.ndenumerate(source['target_cable']):
        env = index[0]
        slot = source['cable_id'][env].tolist().index(cable)
        grid = source['arc'][env, slot]
        order = np.argsort(grid)
        key = source['target_node'][index]
        if key == -1:
            weights = [np.interp(source['coordinate'][index], grid[order], basis[order]) for basis in np.eye(len(grid))]
        else:
            weights = source['node_id'][env, slot] == key
        point = weights @ source['position'][env, slot]
        speed = weights @ source['velocity'][env, slot]
        body = env, source['body_id'][index]
        rotation = np.diag([-1, -1, 1]) if body[1] == 0 else np.eye(3)
        arm = rotation @ source['anchor'][index]
        anchor = source['xpos'][body] + arm
        velocity = source['body_velocity'][body] - np.cross(arm, source['omega'][body])
        delta = anchor - point
        length = np.linalg.norm(delta)
        extension = length - source['rest_length'][index]
        rate = delta @ (velocity - speed) / length
        trial = source['stiffness'][index] * extension + source['damping'][index] * rate
        tension = max(0, trial) if extension > 0 else 0
        load = delta * (tension / length)
        expected['point'][index] = point
        expected['point_velocity'][index] = speed
        expected['anchor_position'][index] = anchor
        expected['anchor_velocity'][index] = velocity
        expected['tension'][index] = tension
        expected['point_force'][index] = load
        expected['node_force'][env, slot] += np.outer(weights, load)
        expected['body_force'][body] -= load
        expected['body_torque'][body] += np.cross(load, arm)
    step = source['dt'][:, None, None]
    expected['node_impulse'] = step[:, None] * expected['node_force']
    expected['body_impulse'] = step * expected['body_force']
    expected['angular_impulse'] = step * expected['body_torque']
    expected['history_impulse'] = step * expected['point_force']
    return expected


@pytest.mark.parametrize('count', [1, 7, 129])
def test_interpolation_and_balance(dtype, count):
    data = _case(dtype, count)
    random = np.random.default_rng(8305)
    for key in ('position', 'velocity', 'anchor', 'omega', 'body_velocity'):
        data[key] += random.uniform(-.3, .3, data[key].shape)
    data['dt'][:] = random.uniform(.01, .15, count)
    data['coordinate'][:, 2:] = random.uniform(.1, 5.9, (count, 2))
    data['rest_length'][::3, 1] = 8
    expected = _reference(data)
    result = cable_rigid_exchange.run(**data)
    assert result.active.all()
    np.testing.assert_array_equal(result.cable_slot, np.tile([0, 0, 0, 1], (count, 1)))
    np.testing.assert_array_equal(result.history_id, data['connection_id'])
    np.testing.assert_array_equal(result.point_force[::3, 1], 0)
    limit = 16 * np.finfo(dtype).eps
    ratios = {}
    for name, target in expected.items():
        actual = getattr(result, name)
        assert actual.dtype == dtype
        ratios[name] = np.max(abs(actual.astype(float) - target) / (limit * (abs(target) + 1)))
        assert ratios[name] <= 1, (name, ratios[name])
    nodes = result.node_impulse.astype(float)
    bodies = result.body_impulse.astype(float)
    linear = nodes.sum(axis=(1, 2)) + bodies.sum(axis=1)
    angular = np.cross(data['position'], nodes).sum(axis=(1, 2))
    angular += (np.cross(data['xpos'], bodies) + result.angular_impulse).sum(axis=1)
    for name, residual, parts in (
        ('linear', linear, (expected['node_impulse'].reshape(count, -1, 3), expected['body_impulse'])),
        ('angular', angular, (np.cross(data['position'], expected['node_impulse']).reshape(count, -1, 3),
                              np.cross(data['xpos'], expected['body_impulse']), expected['angular_impulse'])),
    ):
        scale = sum(abs(part).sum(axis=1) for part in parts)
        ratios[name] = np.max(abs(residual) / (limit * (scale + 1)))
        assert ratios[name] <= 1, (name, ratios[name])


def test_reel_and_exit(dtype):
    data = _case(dtype)
    initial = cable_rigid_exchange.run(**data)
    np.testing.assert_array_equal(initial.left, [[0, 3, 1, 1]])
    np.testing.assert_array_equal(initial.right, [[0, 3, 2, 0]])
    assert initial.fraction[0, 2] == .5
    _next(data, initial)
    data['arc'][0, 0] = [-3, -1, 0, 4]
    data['arc'][0, 1] = [3, 2, 1, 0]
    data['node_id'][0, 0, 3] = 100
    moved = cable_rigid_exchange.run(**data)
    np.testing.assert_array_equal(moved.active, [[True, False, True, False]])
    np.testing.assert_array_equal(moved.material, [[-3, 0, 2, 0]])
    np.testing.assert_array_equal(moved.left, [[0, -1, 2, -1]])
    np.testing.assert_array_equal(moved.right, [[0, -1, 3, -1]])
    np.testing.assert_array_equal(moved.point[0, 2], [2.5, 0, 0])
    np.testing.assert_array_equal(moved.history_id, [[10, -1, 31, -1]])
    np.testing.assert_array_equal(moved.history_impulse[~moved.active], 0)
    np.testing.assert_array_equal(moved.history_impulse[0, 2],
                                  initial.history_impulse[0, 2] + moved.point_force[0, 2] / 8)
    np.testing.assert_array_equal(moved.node_force[0, 0, 1], 0)
    _next(data, moved)
    data['arc'][0, 1, 0] = 6
    data['node_id'][0, 0, 3] = 4
    returned = cable_rigid_exchange.run(**data)
    assert returned.active.all()
    np.testing.assert_array_equal(returned.history_impulse[~moved.active], returned.point_force[~moved.active] / 8)


def test_reorder_and_slack(dtype):
    data = _case(dtype, 7)
    first = cable_rigid_exchange.run(**data)
    _next(data, first)
    for key in ports.BINDING.reads[:15]:
        data[key] = data[key][:, ::-1].copy()
    data['rest_length'][:] = 10
    data['connection_id'][0, 0] = 99
    result = cable_rigid_exchange.run(**data)
    assert result.active.all()
    np.testing.assert_array_equal(result.point, first.point[:, ::-1])
    for name in ('tension', 'node_impulse', 'body_impulse', 'angular_impulse'):
        np.testing.assert_array_equal(getattr(result, name), 0)
    expected = first.history_impulse[:, ::-1].copy()
    expected[0, 0] = 0
    np.testing.assert_array_equal(result.history_impulse, expected)


def test_sparse_knots(dtype):
    data = _case(dtype)
    data['node_id'][0, 0, 1] = -1
    data['arc'][0, 0, 1] = np.nan
    data['position'][0, 0, 1] = np.nan
    data['target_node'][:] = -1
    data['coordinate'][:] = [0, 3, 6, 3]
    result = cable_rigid_exchange.run(**data)
    np.testing.assert_array_equal(result.left, [[0, 2, 2, 1]])
    np.testing.assert_array_equal(result.right, [[2, 3, 3, 0]])
    np.testing.assert_array_equal(result.fraction, [[0, 0, 1, 0]])
    np.testing.assert_array_equal(result.point[0, :, 0], [0, 2, 3, 2])
    np.testing.assert_array_equal(result.node_force[0, 0, 1], 0)


def test_unloading_and_disabled(dtype):
    data = _case(dtype)
    data['body_velocity'][0, 0, 1] = -20
    data['connection_id'][0, 1:] = -1
    data['body_id'][0, 1:] = -1
    data['rest_length'][0, 1:] = np.nan
    result = cable_rigid_exchange.run(**data)
    np.testing.assert_array_equal(result.active, [[True, False, False, False]])
    for name in ('point_force', 'body_force', 'body_torque', 'node_force', 'history_impulse'):
        np.testing.assert_array_equal(getattr(result, name), 0)


def test_empty_and_relocated_node(dtype):
    data = _case(dtype, 2)
    data['connection_id'][0] = -1
    data['node_id'][1, 0] = [3, 7, 8, 4]
    data['coordinate'][1, 2] = 3
    result = cable_rigid_exchange.run(**data)
    assert not result.active[0].any()
    np.testing.assert_array_equal(result.history_id[0], -1)
    for name in ('node_force', 'body_force', 'body_torque', 'history_impulse'):
        np.testing.assert_array_equal(getattr(result, name)[0], 0)
    np.testing.assert_array_equal(result.left[1, [0, 2]], [2, 2])
    np.testing.assert_array_equal(result.right[1, [0, 2]], [2, 3])
    np.testing.assert_array_equal(result.material[1, [0, 2]], [3, 3])
    np.testing.assert_array_equal(result.node_force[1, 0, 2], result.point_force[1, [0, 2]].sum(axis=0))


@pytest.mark.parametrize('fault', ['old', 'duplicate', 'interval', 'link', 'owner', 'node', 'history'])
def test_reject_invalid_commit(dtype, fault):
    data = _case(dtype, 129)
    first = cable_rigid_exchange.run(**data)
    _next(data, first)
    if fault == 'old':
        data['arc_frame'][-1] -= 1
    elif fault == 'duplicate':
        data['frame'][-1] = data['arc_frame'][-1] = 0
    elif fault == 'interval':
        data['arc'][-1, 1, 0] = 2
    elif fault == 'link':
        data['connection_id'][-1, 0] = 22
    elif fault == 'owner':
        data['body_id'][-1, 0] = 2
    elif fault == 'node':
        data['node_id'][-1, 0, 0] = 3
    else:
        data['history_id'][-1, 0] = 31
    with pytest.raises(ValueError):
        cable_rigid_exchange.run(**data)


CASES = ('initial', 'reel', 'exit', 'shared', 'knots', 'sparse', 'single', 'empty', 'renumber', 'history',
         'slack', 'unload', 'spin', 'disable', 'body', 'coincident', 'reverse', 'tail')


def _mixed():
    data = _case(np.float32, 129)
    rng = np.random.default_rng(183)
    data['coordinate'][17:128, 2:] = rng.uniform(-1, 7, (111, 2))
    data['velocity'][17:] = rng.uniform(-.3, .3, data['velocity'][17:].shape)
    data['arc'][1, 0] = [-3, -1, 0, 4]
    data['node_id'][2, 0, -1] = 100
    data['arc'][2, 1] = [3, 2, 1, 0]
    data['history_id'][2] = data['connection_id'][2]
    data['history_impulse'][2] = 3
    data['target_node'][3] = [8, 8, -1, -1]
    data['coordinate'][3, 2] = .25
    data['target_node'][4:7] = -1
    data['coordinate'][4] = [0, 3, 6, 3]
    data['node_id'][5, 0, 1] = -1
    for name in ('arc', 'velocity', 'position'):
        data[name][5, 0, 1] = np.nan
    data['coordinate'][5] = [0, 2, 3, 6]
    data['node_id'][6, 0] = [-1, 3, -1, -1]
    data['coordinate'][6] = [.5, 1, 2, 0]
    data['node_id'][7] = -1
    data['cable_id'][7] = -1
    large = 2**28
    data['cable_id'][8] = [large, large + 1]
    data['target_cable'][8] = [large, large + 1, large + 2, large]
    data['node_id'][8, 0] = [large, large + 1, large + 2, large + 3]
    data['target_node'][8, 0] = large + 1
    data['frame'][9] = data['arc_frame'][9] = large + 3
    data['connection_id'][9] = [large + 1, large, large + 2, large + 3]
    data['history_id'][9] = [large, large + 1, large + 4, large + 2]
    data['history_impulse'][9] = np.arange(12).reshape(4, 3)
    data['rest_length'][10] = 12
    data['history_id'][10] = data['connection_id'][10, ::-1]
    data['history_impulse'][10] = 2
    data['body_velocity'][11, 0, 1] = -30
    data['xquat'][12, 0] = [.5, .5, .5, .5]
    data['omega'][12, 0] = [.25, -.5, .75]
    data['anchor'][12, 0] = [.25, .75, -.5]
    data['connection_id'][13] = -1
    data['body_id'][13] = -1
    for name in ('anchor', 'coordinate', 'rest_length', 'stiffness', 'damping', 'history_impulse'):
        data[name][13] = np.nan
    data['body_id'][14] = [1, 0, 1, 0]
    data['xpos'][15, 0] = [1, 0, 0]
    for name in BINDING.reads[:15]:
        data[name][16] = data[name][16, ::-1].copy()
    data['connection_id'][-1, 1] = -1
    data['coordinate'][-1, 2:] = [5.25, .75]
    data['dt'][-1] = .03125
    return data


def _check(actual, expected, rows=slice(None)):
    worst = (0., '', 0, 0.)
    for name in BINDING.writes:
        value, reference = getattr(actual, name)[rows], getattr(expected, name)[rows]
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        if reference.dtype.kind != 'f':
            np.testing.assert_array_equal(value, reference, err_msg=name)
            continue
        error = abs(value.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float))))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, ratio[index], value[index], reference[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0]), float(error.max())))
        if name in ('fraction', 'material', 'point', 'point_velocity', 'anchor_position', 'anchor_velocity',
                    'tension', 'point_force', 'history_impulse'):
            np.testing.assert_array_equal(value[~expected.active[rows]], 0, err_msg=name)
        if name in ('tension', 'point_force'):
            np.testing.assert_array_equal(value[expected.tension[rows] == 0], 0, err_msg=name)


def _compiled(kernel, data, folder):
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device
    from tests.support import compiled

    from tests.support.chip_probe import resources

    compile_bir = compiled._compile_bir_to_neff

    def report(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_bir(graph, replace(options, neuronx_cc_args=flags), inputs)

    chunks = {name: [] for name in kernel.writes}
    for batch, inputs in enumerate(kernel.batches(data)):
        target = folder / str(batch)
        target.mkdir(parents=True)
        with patch.object(compiled, '_compile_bir_to_neff', report):
            neff, outputs = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(target),
                                                  simulate_compiled=True)
        stats = resources(target)
        assert Path(neff).stat().st_size and stats['sbuf_bytes_per_partition'] <= 212984
        for name, value in zip(kernel.writes, outputs, strict=True):
            host = getattr(data, name)
            assert value.dtype == (np.float32 if host.dtype.kind == 'f' else np.int32)
            assert value.shape[:2] == (128, kernel.G)
            chunks[name].append(value.reshape(128 * kernel.G, *host.shape[1:]).astype(host.dtype))
    return device.Exchange(*(np.concatenate(parts)[:data.nenv] for parts in chunks.values()))


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    import nki

    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device

    with pytest.MonkeyPatch.context() as settings:
        settings.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        settings.setenv('NEURON_LOGICAL_NC_CONFIG', '1')

        def launch(kernel, data):
            with patch.object(numpy_ref, 'run', side_effect=AssertionError('host fallback')):
                if request.param == 'trn2':
                    return _compiled(kernel, data, tmp_path_factory.mktemp('exchange'))
                with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                    result = device.unpack(kernel.simulate(data))
                    assert simulate.call_count == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
                    return result

        yield launch


@pytest.fixture(scope='module')
def mixed(execute):
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device

    data = _mixed()
    kernel = device.build(2, 4, 4, 2)
    assert device.BINDING is BINDING and kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
    actual = execute(kernel, device.pack(**data))
    return actual, numpy_ref.run(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_mixed(mixed, case):
    index = CASES.index(case)
    _check(*mixed, slice(index, None if case == 'tail' else index + 1))


@pytest.mark.simulator
def test_mixed_balance(mixed):
    actual, expected = mixed
    _check(actual, expected)
    nodes = actual.node_impulse.astype(float).sum(axis=(1, 2))
    bodies = actual.body_impulse.astype(float).sum(axis=1)
    scale = abs(expected.node_impulse.astype(float)).sum(axis=(1, 2))
    scale += abs(expected.body_impulse.astype(float)).sum(axis=1)
    assert (abs(nodes + bodies) <= 16 * np.finfo(np.float32).eps * (1 + scale)).all()


@pytest.mark.simulator
def test_frames(execute):
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device

    data = _case(np.float32, 7)
    reference = data.copy()
    for name in ('frame', 'arc_frame'):
        reference[name] = data[name].copy()
    kernel = device.build(2, 4, 4, 2)
    for frame in range(3):
        if frame == 1:
            data['arc'][:, 0] = [-3, -1, 0, 4]
            data['node_id'][:, 0, 3] = 100
            data['arc'][:, 1] = [3, 2, 1, 0]
        if frame == 2:
            data['node_id'][:, 0, 3] = 4
            data['arc'][:, 1, 0] = 6
            for name in BINDING.reads[6:15]:
                data[name] = data[name][:, ::-1].copy()
                reference[name] = data[name]
        expected = numpy_ref.run(**reference)
        actual = execute(kernel, device.pack(**data))
        _check(actual, expected)
        if frame == 1:
            np.testing.assert_array_equal(actual.left[0], [0, -1, 2, -1])
        if frame == 2:
            np.testing.assert_array_equal(actual.history_impulse[:, ::2], actual.point_force[:, ::2] / 8)
        _next(data, actual)
        _next(reference, expected)


@pytest.mark.simulator
def test_single(execute):
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device

    data = _case(np.float32)
    for name in BINDING.reads[:19] + BINDING.reads[-2:]:
        data[name] = data[name][:, :1]
    for name in BINDING.reads[2:6]:
        data[name] = data[name][:, :, :1]
    data['target_node'][:] = -1
    data['coordinate'][:] = 0
    _check(execute(device.build(1, 1, 1, 1), device.pack(**data)), numpy_ref.run(**data))


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['arc_frame', 'committed', 'interval', 'history_id', 'node_id', 'connection_id'])
def test_nki_reject(fault):
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device

    data = _case(np.float32, 129)
    if fault in ('arc_frame', 'committed'):
        data[fault][-1] += 1
    elif fault == 'interval':
        data['arc'][-1, 1, 0] = 2
    else:
        data[fault][-1, ..., :2] = 12
    for function in (numpy_ref.run, device.pack):
        with pytest.raises(ValueError):
            function(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['segment', 'arm', 'stale'])
def test_nki_mutation(fault, monkeypatch):
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as device

    data = _mixed()
    expected = numpy_ref.run(**data)
    if fault == 'arm':
        bind = device.coupling._bind

        def wrong_arm(cx, *args):
            return cx.binary('neg', bind(cx, *args))

        monkeypatch.setattr(device.coupling, '_bind', wrong_arm)
    else:
        locate = device._locate

        def wrong_address(cx, *args):
            if fault == 'stale':
                cx.issue('fill', cx.fields['node_id'].rows(3, 1), cx.fields['node_id'].rows(3, 1), 4)
            active, slot, left, right = locate(cx, *args)
            return active, slot, left, left if fault == 'segment' else right

        monkeypatch.setattr(device, '_locate', wrong_address)
    actual = device.run(**data)
    field = {'segment': 'point', 'arm': 'body_torque', 'stale': 'active'}[fault]
    with pytest.raises(AssertionError, match=field):
        _check(actual, expected)
