"""Exercise the same directed queries on the simulator and scheduled trn2 program."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.contact.core.contact_wrench_view.reference import contact_wrench_view
from tests.render.export.test_render_basis_exchange import compile_replay


def _case(name, envs, slots=4, queries=3):
    rng = np.random.default_rng(160)
    shape = (envs, slots)
    frame, _ = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))
    args = dict(local_force=rng.normal(size=(*shape, 6)).astype('f'), contact_frame=frame.astype('f'),
                contact_pos=rng.normal(size=(*shape, 3)).astype('f'),
                contact_geom=rng.integers(0, 5, size=(*shape, 2), dtype=np.int32),
                geom_bodyid=np.array([2, 1, 2, 0, 1], np.int32), valid=np.ones(shape, bool),
                body_pairs=rng.integers(0, 3, size=(envs, queries, 2), dtype=np.int32),
                reference=rng.normal(size=(envs, queries, 3)).astype('f'), dt=np.float32(.25))
    if name == 'no_slots':
        for field in ('local_force', 'contact_frame', 'contact_pos', 'contact_geom', 'valid'):
            args[field] = args[field][:, :0]
        return args
    if name == 'dynamic':
        args['valid'] = rng.random(shape) > .15
        args['dt'] = np.linspace(0, .13, envs, dtype='f')
        args['contact_geom'][:, 0] = [0, 1]
        args['body_pairs'][:, 0] = [2, 1]
        args['valid'][:, 0] = True
        return args
    args['body_pairs'][:] = [[2, 1], [1, 2], [1, 1]]
    args['contact_geom'][:] = [[0, 1], [4, 2], [0, 4], [1, 4]]
    if name in ('twist', 'swapped', 'couple'):
        args['valid'][:, 1:] = False
        args['reference'].fill(0)
        args['contact_pos'].fill(0)
        args['local_force'][:, 0] = [2, 3, 4, 5, 6, 7]
        args['contact_frame'][:, 0] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
        if name == 'swapped':
            args['contact_geom'][:, 0] = [1, 0]
            args['local_force'][:, 0] *= -1
        if name == 'couple':
            args['valid'][:, 1] = True
            args['contact_frame'][:, :2] = np.eye(3)
            args['local_force'][:, :2] = [4, 0, 0, 0, 0, 0]
            args['contact_pos'][:, :2] = [[0, 1, 0], [0, -1, 0]]
    elif name == 'filters':
        args['geom_pairs'] = np.tile([[2, -1], [-1, 0], [1, 4]], (envs, 1, 1)).astype(np.int32)
        args['local_force'][:, 2] = 0
    elif name == 'empty':
        args['valid'][:, 2:] = False
        args['contact_geom'][:, :2] = [[-1, 1], [0, -1]]
        for field in ('local_force', 'contact_frame', 'contact_pos'):
            args[field].fill(np.nan)
    elif name == 'shift':
        args['body_pairs'][:, 1] = [2, 1]
        args['reference'][:, 1] = args['reference'][:, 0] + [2, -1, .5]
        args['dt'] = np.linspace(0, .75, envs, dtype='f')
    return args


def _magnitude(args):
    totals = np.zeros((*args['reference'].shape, 2), np.float64)
    for slot in range(args['valid'].shape[1]):
        point = dict(args)
        for key in ('local_force', 'contact_frame', 'contact_pos', 'contact_geom', 'valid'):
            point[key] = args[key][:, slot:slot + 1]
        for key in ('local_force', 'contact_frame', 'contact_pos', 'reference'):
            point[key] = point[key].astype(float)
        result = contact_wrench_view(**point)
        totals[..., 0] += abs(result['force'])
        totals[..., 1] += abs(result['torque'])
    duration = np.asarray(args['dt'], float).reshape(-1, 1, 1)
    return dict(force=totals[..., 0], torque=totals[..., 1], linear_impulse=totals[..., 0] * abs(duration),
                angular_impulse=totals[..., 1] * abs(duration))


def _check(args, actual, name):
    expected = contact_wrench_view(**args)
    np.testing.assert_array_equal(actual['count'], expected['count'], strict=True)
    for field, magnitude in _magnitude(args).items():
        value = actual[field]
        assert value.dtype == np.float32 and value.shape == expected[field].shape
        np.testing.assert_array_equal(value[expected['count'] == 0].view(np.uint32), 0)
        error = abs(value.astype(float) - expected[field])
        ratio = error / (16 * np.finfo(np.float32).eps * (magnitude + 1))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (field, worst, value[worst], expected[field][worst])
    if name in ('twist', 'swapped'):
        np.testing.assert_array_equal(actual['torque'][0], [[7, 5, 6], [-7, -5, -6], [0, 0, 0]])
    if name == 'couple':
        np.testing.assert_array_equal(actual['force'], 0)
        np.testing.assert_array_equal(actual['angular_impulse'][0, 0], [0, 0, -2])
    if name == 'filters':
        np.testing.assert_array_equal(actual['count'][0], [1, 2, 0])


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    programs = {}

    def execute(model, data):
        from neuron_sim.contact.core.contact_wrench_view import kernel as device

        key = model.nslot, model.nquery, tuple(model.geom_bodyid)
        program = device.build(model)
        parts = []
        for batch in program.batches(data):
            if key not in programs:
                first, programs[key] = compile_replay(program, data, tmp_path_factory.mktemp('wrench'))
                parts.append(first)
            else:
                parts.append(programs[key](*batch))
        result = {}
        for name, tiles in zip(program.writes, zip(*parts, strict=True), strict=True):
            shape = getattr(data, name).shape
            result[name] = np.concatenate(tiles).reshape(-1, *shape[1:])[:data.nenv]
        return result

    return execute


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,envs', [('twist', 1), ('swapped', 1), ('couple', 1), ('filters', 7),
                                       ('empty', 7), ('no_slots', 1), ('shift', 7), ('dynamic', 7), ('dynamic', 129)])
def test_loads(level, name, envs, compiled):
    from neuron_sim.contact.core.contact_wrench_view import kernel as device
    from tests.support import kernel_contract_checks as _testing

    args = _case(name, envs, 9, 5) if envs == 129 else _case(name, envs)
    for array in args.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    model, data = device.bind(**args)
    program = device.build(model)
    if level == 'nki':
        with _testing.simulator_only():
            result = launcher.run_segment(model, data, program.segment, device='sim')
        assert launcher.last_run()['execution'] == 'simulator'
        actual = {field: getattr(result, field) for field in program.writes}
    else:
        actual = compiled(model, data)
    _check(args, actual, name)


@pytest.mark.simulator
def test_no_queries():
    from neuron_sim.contact.core.contact_wrench_view import kernel as device

    args = _case('dynamic', 7)
    for field in ('body_pairs', 'reference'):
        args[field] = args[field][:, :0]
    actual = device.contact_wrench_view(**args)
    for name, expected in contact_wrench_view(**args).items():
        np.testing.assert_array_equal(actual[name], expected, strict=True)


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, loads, positions, geoms):
    return dict(local_force=np.array([loads], dtype), contact_pos=np.array([positions], dtype),
                contact_frame=np.tile(np.eye(3, dtype=dtype), (1, len(loads), 1, 1)),
                contact_geom=np.array([geoms], np.int32), geom_bodyid=np.array([2, 1, 2, 0, 1], np.int32),
                valid=np.ones((1, len(loads)), bool), body_pairs=np.array([[[2, 1], [1, 2]]], np.int32),
                reference=np.zeros((1, 2, 3), dtype), dt=0.25)


def _check_pair(case, force, torque, count):
    result = contact_wrench_view(**case)
    np.testing.assert_array_equal(result['count'], [[count, count]])
    for name, impulse, expected in [('force', 'linear_impulse', force), ('torque', 'angular_impulse', torque)]:
        both = np.array([[expected, np.negative(expected)]], case['local_force'].dtype)
        np.testing.assert_array_equal(result[name], both, strict=True)
        np.testing.assert_array_equal(result[impulse], both * case['dt'], strict=True)


def test_pure_couple(dtype):
    case = _reference_case(dtype, [[4, 0, 0, 0, 0, 0]] * 2, [[0, 1, 0], [0, -1, 0]], [[0, 1], [4, 2]])
    _check_pair(case, [0, 0, 0], [0, 0, -8], 2)


@pytest.mark.parametrize('reverse', [False, True])
def test_twist_roll_and_direction(dtype, reverse):
    case = _reference_case(dtype, [[2, 3, 4, 5, 6, 7]], [[0, 0, 0]], [[0, 1]])
    case['contact_frame'][0, 0] = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    if reverse:
        case['contact_geom'][0, 0] = [1, 0]
        case['local_force'] *= -1
    _check_pair(case, [4, 2, 3], [7, 5, 6], 1)


def test_reference_shift(dtype):
    case = _reference_case(dtype, [[0, 2, 0, 1, 0, 3]], [[4, 0, 0]], [[0, 4]])
    case['reference'][0, 1] = [1, 0, 2]
    result = contact_wrench_view(**case)
    np.testing.assert_array_equal(result['torque'], [[[1, 0, 11], [-5, 0, -9]]])
    np.testing.assert_array_equal(result['angular_impulse'], [[[0.25, 0, 2.75], [-1.25, 0, -2.25]]])


def test_geom_filter_and_zero_load(dtype):
    case = _reference_case(dtype, np.zeros((4, 6)), np.zeros((4, 3)), [[0, 1], [4, 2], [0, 4], [1, 4]])
    case['local_force'][0, :, 0] = [2, 7, 0, 100]
    case['body_pairs'] = np.array([[[2, 1]] * 4 + [[1, 2], [1, 1]]])
    case['reference'] = np.zeros((1, 6, 3), dtype)
    case['geom_pairs'] = np.array([[[-1, -1], [0, -1], [-1, 4], [2, 1], [4, 2], [-1, -1]]])
    result = contact_wrench_view(**case)
    np.testing.assert_array_equal(result['count'], [[3, 2, 2, 0, 1, 0]])
    np.testing.assert_array_equal(result['force'][..., 0], [[-5, 2, -7, 0, 7, 0]])


def test_padding_and_inactive(dtype):
    case = _reference_case(dtype, np.full((2, 6), np.nan), np.full((2, 3), np.nan), [[-1, 0], [0, 1]])
    case['valid'][0, 1] = False
    _check_pair(case, [0, 0, 0], [0, 0, 0], 0)


def _pointwise(case):
    pairs = case['body_pairs']
    count = np.zeros(pairs.shape[:2], np.int32)
    total = np.zeros((*count.shape, 6))
    magnitude = np.zeros_like(total)
    identity = np.eye(3).ravel()
    for env, slot in zip(*np.nonzero(case['valid']), strict=True):
        first, second = case['geom_bodyid'][case['contact_geom'][env, slot]]
        local = case['local_force'][env, slot].astype(float)
        frame = case['contact_frame'][env, slot].astype(float).ravel()
        world = np.empty(6)
        mujoco.mju_mulMatTVec3(world[:3], frame, local[3:])
        mujoco.mju_mulMatTVec3(world[3:], frame, local[:3])
        position = case['contact_pos'][env, slot].astype(float)
        for query, (source, receiver) in enumerate(pairs[env]):
            if {first, second} != {source, receiver} or source == receiver:
                continue
            point = np.empty(6)
            origin = case['reference'][env, query].astype(float)
            mujoco.mju_transformSpatial(point, world, 1, origin, position, identity)
            total[env, query] += point if receiver == second else -point
            magnitude[env, query] += abs(point)
            count[env, query] += 1
    return total, magnitude, count


@pytest.mark.parametrize('nenv,nslot,nquery', [(1, 0, 3), (7, 5, 0), (7, 8, 5), (129, 17, 9)])
def test_world_sum(dtype, nenv, nslot, nquery, record_property):
    rng = np.random.default_rng(603)
    frames, _ = np.linalg.qr(rng.normal(size=(nenv, nslot, 3, 3)))
    case = dict(local_force=rng.normal(size=(nenv, nslot, 6)).astype(dtype),
                contact_frame=frames.astype(dtype), contact_pos=rng.normal(size=(nenv, nslot, 3)).astype(dtype),
                contact_geom=rng.integers(5, size=(nenv, nslot, 2), dtype=np.int32),
                geom_bodyid=np.array([2, 1, 2, 0, 1], np.int32), valid=rng.random((nenv, nslot)) > 0.2,
                body_pairs=rng.integers(3, size=(nenv, nquery, 2), dtype=np.int32),
                reference=rng.normal(size=(nenv, nquery, 3)).astype(dtype),
                dt=np.linspace(0, 0.13, nenv, dtype=dtype))
    for array in case.values():
        array.flags.writeable = False
    total, magnitude, count = _pointwise(case)
    result = contact_wrench_view(**case)
    np.testing.assert_array_equal(result['count'], count, strict=True)
    for name, indices in [('force', slice(3, 6)), ('torque', slice(3)),
                          ('linear_impulse', slice(3, 6)), ('angular_impulse', slice(3))]:
        scale = case['dt'].astype(float)[:, None, None] if 'impulse' in name else 1
        expected = total[..., indices] * scale
        actual = result[name]
        assert actual.dtype == dtype and actual.shape == expected.shape
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, expected)
        else:
            bound = 16 * np.finfo(np.float32).eps * (magnitude[..., indices] * scale + 1)
            ratio = np.max(abs(actual.astype(float) - expected) / bound, initial=0)
            record_property(f'{name}_max_error_ratio', float(ratio))
            assert ratio <= 1
