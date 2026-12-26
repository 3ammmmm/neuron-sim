"""Independent constraint-space checks for cable and triangle coupling.

Compare every field after real NKI launches, including a second step on the same build.
trn2 compilation and instruction simulation on both frames of each topology.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cable_pbd_binding.reference import Nodes, run
from neuron_sim.coupling.deformable.cable_pbd_binding import reference as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, count=1, rows=1):
    rng = np.random.default_rng(19019)

    def nodes(masses):
        shape = (count, len(masses), 3)
        vectors = rng.uniform(-0.5, 0.5, (3, *shape)).astype(dtype)
        return Nodes(vectors[0], vectors[1], np.tile(np.array(masses, dtype), (count, 1)),
                     vectors[2], np.ones(shape[:2], bool))

    return dict(cable=nodes([0.5, 1.5, 2]), pbd=nodes([1, 0.25, 2, 0.75]),
                bindings=np.array([[1, 0, 2, 0, 1], [2, 1, 3, 1, 2], [0, 2, 1, 3, 0]])[:rows],
                fraction=rng.uniform(0.1, 0.9, (count, rows)).astype(dtype),
                weights=np.tile(np.array([[.25, .125, .625], [.5, .25, .25], [0, .75, .25]], dtype)[:rows],
                                (count, 1, 1)),
                compliance=rng.uniform(.02, .2, (count, rows)).astype(dtype),
                constraint_valid=np.ones((count, rows), bool), dt=dtype(.5), iterations=3)


def _reference(cable, pbd, bindings, fraction, weights, compliance, constraint_valid, dt, iterations):
    """Solve for absolute multipliers from the free state, never updating nodes inside sweeps."""
    dt = float(dt)
    split = cable.position.shape[1]
    original, speed, mass, force, valid = [np.concatenate(pair, axis=1).astype(float)
                                          for pair in zip(cable, pbd, strict=True)]
    moving = (valid != 0) & (mass > 0)
    fixed = (valid != 0) & (mass == 0)
    predicted = np.zeros_like(original)
    predicted[fixed] = original[fixed]
    predicted[moving] = (original[moving] + dt * speed[moving]
                         + dt**2 * force[moving] * mass[moving, None])
    position = predicted.copy()
    reaction = np.zeros_like(position)
    multiplier = np.zeros_like(weights, dtype=float)
    blocked = np.ones_like(constraint_valid)
    segment = np.zeros_like(multiplier)
    triangle = np.zeros_like(multiplier)
    for env in range(len(original)):
        jacobian = np.zeros((len(bindings), mass.shape[1]))
        for row, (start, end, *vertices) in enumerate(bindings):
            face = split + np.array(vertices)
            if not constraint_valid[env, row] or not valid[env, [start, end, *face]].all():
                continue
            ratio = float(fraction[env, row])
            jacobian[row, start] = 1 - ratio
            jacobian[row, end] = ratio
            jacobian[row, face] = -weights[env, row]
        inverse = np.diag(np.where(moving[env], mass[env], 0))
        system = jacobian @ inverse @ jacobian.T
        blocked[env] = system.diagonal() == 0
        rhs = -jacobian @ predicted[env]
        for row in np.flatnonzero(~blocked[env]):
            system[row, row] += float(compliance[env, row]) / dt**2
        for _ in range(iterations):
            for row in np.flatnonzero(~blocked[env]):
                for axis in range(3):
                    others = sum(system[row, col] * multiplier[env, col, axis]
                                 for col in range(len(bindings)) if col != row)
                    multiplier[env, row, axis] = (rhs[row, axis] - others) / system[row, row]
        impulse = jacobian.T @ multiplier[env]
        position[env] += inverse @ impulse
        support = fixed[env]
        reaction[env, support] = -(force[env, support] + impulse[support] / dt**2)
        segment[env] = jacobian[:, :split] @ position[env, :split]
        triangle[env] = -jacobian[:, split:] @ position[env, split:]
    velocity = np.zeros_like(position)
    velocity[moving] = (position[moving] - original[moving]) / dt
    return predicted, position, velocity, reaction, segment, triangle, multiplier, blocked


def _check(actual, expected):
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert ratio.max(initial=0) <= 1


def _verify(case):
    expected = _reference(**case)
    result = run(**case)
    dtype = case['cable'].position.dtype
    for field, target in zip(zip(result.cable[:4], result.pbd[:4], strict=True), expected[:4], strict=True):
        assert all(value.dtype == dtype for value in field)
        _check(np.concatenate(field, axis=1), target)
    for value, target in zip((result.cable.anchor, result.pbd.anchor, result.multiplier), expected[4:7], strict=True):
        assert value.dtype == dtype
        _check(value, target)
    np.testing.assert_array_equal(result.no_response, expected[-1], strict=True)
    assert not result.multiplier[result.no_response].any()
    for name in ('cable', 'pbd'):
        nodes, side = case[name], getattr(result, name)
        fixed = nodes.valid & (nodes.inv_mass == 0)
        assert side.position[fixed].tobytes() == nodes.position[fixed].tobytes()
        assert not side.velocity[fixed | ~nodes.valid].any()
        assert not side.reaction[~fixed].any()
    return result


@pytest.mark.parametrize('fraction,bary', [(0, [1, 0, 0]), (.375, [.2, .3, .5]), (1, [0, .75, .25])])
@pytest.mark.parametrize('soft', [0, .0625])
def test_single_scalar(dtype, fraction, bary, soft):
    case = _case(dtype)
    case['fraction'][:] = fraction
    case['weights'][:] = bary
    case['compliance'][:] = soft
    case['iterations'] = 1
    result = _verify(case)
    def free(nodes, index):
        return (nodes.position[0, index].astype(float) + .5 * nodes.velocity[0, index].astype(float)
                + .25 * float(nodes.inv_mass[0, index]) * nodes.force[0, index].astype(float))

    start, end = (free(case['cable'], index) for index in (1, 0))
    vertices = [free(case['pbd'], index) for index in (2, 0, 1)]
    bary = case['weights'][0, 0].astype(float)
    response = 1.5 * (1 - fraction)**2 + .5 * fraction**2 + 2 * bary[0]**2 + bary[1]**2 + .25 * bary[2]**2
    for axis in range(3):
        target = sum(weight * point[axis] for weight, point in zip(bary, vertices, strict=True))
        gap = start[axis] + fraction * (end[axis] - start[axis]) - target
        _check(result.multiplier[0, 0, axis], -gap / (response + soft / .25))


@pytest.mark.parametrize('side', ['cable', 'pbd', 'both'])
def test_support(dtype, side):
    case = _case(dtype, rows=3)
    for name in ('cable', 'pbd'):
        if side in (name, 'both'):
            case[name].inv_mass[:] = 0
            case[name].position[0, 1, 0] = -0.0
    result = _verify(case)
    if side == 'both':
        assert result.no_response.all()
        for name in ('cable', 'pbd'):
            np.testing.assert_array_equal(getattr(result, name).reaction, -case[name].force)


def test_zero_weight_movable_nodes(dtype):
    case = _case(dtype)
    case['fraction'][:] = 1
    case['weights'][:] = [0, 1, 0]
    for name in ('cable', 'pbd'):
        case[name].inv_mass[:, 0] = 0
    result = _verify(case)
    assert result.no_response.all()
    for side in (result.cable, result.pbd):
        np.testing.assert_array_equal(side.position, side.predicted_position)


@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_shared_two_steps(dtype, iterations):
    case = _case(dtype, 7, 3)
    case['iterations'] = iterations
    case['cable'].inv_mass[:, 1] = 0
    case['pbd'].inv_mass[:, 1] = 0
    for _ in range(2):
        result = _verify(case)
        for name in ('cable', 'pbd'):
            side = getattr(result, name)
            case[name] = case[name]._replace(position=side.position, velocity=side.velocity)


def test_detach_reconnect(dtype):
    case = _case(dtype)
    for enabled in (True, False, True):
        case['constraint_valid'][:] = enabled
        result = _verify(case)
        assert result.multiplier.any() == enabled
        for name in ('cable', 'pbd'):
            side = getattr(result, name)
            if not enabled:
                np.testing.assert_array_equal(side.predicted_position, side.position)
                assert not side.anchor.any()
            case[name] = case[name]._replace(position=side.position, velocity=side.velocity)


def test_isolation(dtype):
    case = _case(dtype, 129, 3)
    case['constraint_valid'][::3, 1] = False
    case['pbd'].inv_mass[::2, 1] = 0
    case['cable'].inv_mass[::5, 1] = 0
    before = _verify(case)
    case['cable'].position[128, 0] += .25
    after = _verify(case)
    assert not np.array_equal(before.pbd.position[128], after.pbd.position[128])
    for old, new in zip((*before.cable, *before.pbd, *before[2:]), (*after.cable, *after.pbd, *after[2:]), strict=True):
        np.testing.assert_array_equal(old[:128], new[:128])


def test_padding(dtype):
    case = _case(dtype, 7, 3)
    case['pbd'].valid[0, 2] = False
    for field in case['pbd'][:-1]:
        field[0, 2] = np.nan
    case['constraint_valid'][1, :2] = False
    for name in ('weights', 'fraction', 'compliance'):
        case[name][:2, :2] = np.nan
    result = _verify(case)
    assert result.no_response[:2, :2].all()
    assert not result.pbd.position[0, 2].any()


def test_empty(dtype):
    result = _verify(_case(dtype, rows=0))
    assert result.multiplier.shape == (1, 0, 3)


def test_coincident_stationary(dtype):
    case = _case(dtype)
    case['dt'] = dtype(.125)
    case['fraction'][:] = .25
    for name in ('cable', 'pbd'):
        case[name].position[:] = [1, 2, 3]
        case[name].velocity[:] = 0
        case[name].force[:] = 0
    result = _verify(case)
    assert not result.no_response.any()
    assert not result.multiplier.any()
    for side in (result.cable, result.pbd):
        np.testing.assert_array_equal(side.position, side.predicted_position)
        assert not side.velocity.any()


@pytest.mark.parametrize('name,value', [('fraction', 1.1), ('fraction', -.1), ('weights', [.1, .2, .3]),
                                        ('weights', [1, -.5, .5]), ('compliance', -1), ('compliance', np.nan),
                                        ('bindings', [0, 3, 0, 1, 2]), ('bindings', [1, 0, 1, 1, 2])])
def test_bad_binding(dtype, name, value):
    case = _case(dtype)
    case[name][:] = value
    with pytest.raises(ValueError):
        run(**case)


CASES = [('single', 1, 1), ('shared', 7, 3), ('supports', 7, 2), ('immovable', 1, 2),
         ('padded', 7, 2), ('detached', 7, 2), ('zero_sweeps', 1, 0), ('empty', 7, 2), ('tail', 129, 3)]


def _inputs(mode, count):
    rng = np.random.default_rng(119 + count)

    def nodes(mass):
        vectors = rng.uniform(-.5, .5, (3, count, len(mass), 3)).astype(np.float32)
        return numpy_ref.Nodes(vectors[0], vectors[1], np.tile(np.array(mass, np.float32), (count, 1)),
                               vectors[2], np.ones((count, len(mass)), bool))

    cable, pbd = nodes([.25, 1., 2.]), nodes([1., .5, 1.5, .75])
    rows = np.array([[0, 1, 2, 0, 1], [1, 2, 1, 2, 3]], np.int32)
    if mode == 'single':
        rows = rows[:1]
    if mode == 'empty':
        rows = rows[:0]
    shape = count, len(rows)
    fraction = rng.uniform(.1, .9, shape).astype(np.float32)
    weights = rng.uniform(.1, 1., (*shape, 3)).astype(np.float32)
    weights /= weights.sum(axis=-1, keepdims=True)
    compliance = rng.uniform(.01, .15, shape).astype(np.float32)
    enabled = np.ones(shape, bool)
    if mode == 'single':
        fraction[:] = 0
        weights[:] = [0, 1, 0]
        compliance[:] = 0
    if mode in ('supports', 'tail'):
        cable.inv_mass[:, 1] = pbd.inv_mass[:, 2] = 0
        cable.position[0, 1, 2] = -0.
    if mode == 'immovable':
        cable.inv_mass[:] = pbd.inv_mass[:] = 0
    if mode in ('padded', 'tail'):
        for system, node, env in ((cable, 0, 1), (pbd, 3, 2)):
            system.valid[env, node] = False
            for field in system[:-1]:
                field[env, node] = np.nan
        fraction[1, 0] = np.nan
        weights[2, 1] = np.nan
    if mode == 'detached':
        enabled[:] = False
        compliance[:] = np.nan
    if mode == 'tail':
        enabled[-1, 0] = False
        cable.inv_mass[5] = pbd.inv_mass[5] = 0
    return rows, dict(cable=cable, pbd=pbd, fraction=fraction, weights=weights, compliance=compliance,
                      constraint_valid=enabled, dt=np.float32(.5))


def _advance(data, result):
    for name in ('cable', 'pbd'):
        nodes, state = data[name], getattr(result, name)
        mass = nodes.inv_mass.copy()
        mass[:, 0] = .625
        mass[:, 1] = .375
        data[name] = nodes._replace(position=state.position.copy(), velocity=state.velocity.copy(), inv_mass=mass)
    data['fraction'] = 1 - data['fraction']
    data['weights'] = np.roll(data['weights'], 1, axis=-1)
    data['constraint_valid'] = np.ones_like(data['constraint_valid'])
    data['compliance'] = np.full_like(data['compliance'], .03125)
    data['dt'] = np.float32(.375)


def _compare(data, actual, expected):
    np.testing.assert_array_equal(actual.no_response, expected.no_response, strict=True)
    blocked = expected.no_response
    np.testing.assert_array_equal(actual.multiplier[blocked].view(np.uint32), 0)
    errors = {}

    def compare(name, got, ref):
        assert got.dtype == ref.dtype == np.float32 and got.shape == ref.shape
        assert np.isfinite(got).all() and np.isfinite(ref).all(), name
        target = ref.astype(np.float64)
        ratio = np.abs(got - target) / ((1 + np.abs(target)) * (16 * np.finfo(np.float32).eps))
        errors[name] = float(ratio.max(initial=0))
        assert errors[name] <= 1, (name, errors[name], np.unravel_index(ratio.argmax(), ratio.shape))

    compare('multiplier', actual.multiplier, expected.multiplier)
    for name in ('cable', 'pbd'):
        got, ref, nodes = getattr(actual, name), getattr(expected, name), data[name]
        for field in ref._fields:
            compare(f'{name}.{field}', getattr(got, field), getattr(ref, field))
        fixed = (nodes.inv_mass == 0) & nodes.valid
        for field in ('predicted_position', 'position'):
            values = getattr(got, field)
            np.testing.assert_array_equal(values[fixed].view(np.uint32), nodes.position[fixed].view(np.uint32))
            np.testing.assert_array_equal(values[~nodes.valid], 0)
        np.testing.assert_array_equal(got.velocity[fixed | ~nodes.valid], 0)
        np.testing.assert_array_equal(got.reaction[~fixed], 0)
        np.testing.assert_array_equal(got.anchor[blocked].view(np.uint32), ref.anchor[blocked].view(np.uint32))


def exercise(case, make_launch):
    from neuron_sim.coupling.deformable.cable_pbd_binding import kernel
    from neuron_sim.runtime.conv import CAPACITY

    mode, count, iterations = case
    rows, data = _inputs(mode, count)
    program = kernel.build(rows, 3, 4, iterations)
    assert 0 < program.sbuf_peak <= CAPACITY and program.instructions['Vector'] > 0
    launch = make_launch(program)
    frames = []
    reference = data.copy()
    for step in range(2):
        if step:
            _advance(data, frames[0][0])
            _advance(reference, frames[0][1])
        expected = numpy_ref.run(**reference, bindings=rows, iterations=iterations)
        calls = []

        def checked(*args, calls=calls):
            outputs = launch(*args)
            assert len(outputs) == 8
            for index, tile in enumerate(outputs):
                assert tile.shape == (128, 1, 7 if index < 4 else max(1, len(rows)), 1 if index == 7 else 3)
                assert tile.dtype == (np.int32 if index == 7 else np.float32)
            assert np.isin(outputs[-1], (0, 1)).all()
            calls.append(True)
            return outputs

        actual = kernel.execute(program, **data, launch=checked)
        assert len(calls) == (count + 127) // 128
        frames.append((actual, expected, data.copy()))
    return frames


@pytest.fixture(scope='module', params=CASES, ids=[case[0] for case in CASES])
def frames(request):
    return exercise(request.param, lambda program: program.simulate_batch)


@pytest.mark.simulator
@pytest.mark.parametrize('step', [0, 1])
def test_projection(frames, step):
    actual, expected, data = frames[step]
    _compare(data, actual, expected)


@pytest.fixture(scope='module', params=CASES, ids=[case[0] for case in CASES])
def compiled_frames(request, tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        patch.setenv('NKI_LNC1_SHARED_HBM', '0')
        compile_trn2 = compiled.namespace()['compile_trn2']

        def make_launch(program):
            def launch(*args):
                folder = tmp_path_factory.mktemp(request.param[0])
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert neff and Path(neff).stat().st_size > 0
                stats = (folder / 'sg00' / 'instruction_stats.txt').read_text()
                assert 'TENSOR_TENSOR' in stats and 'RECIPROCAL' in stats
                return outputs

            return launch

        return exercise(request.param, make_launch)


@pytest.mark.compiled
@pytest.mark.parametrize('step', [0, 1])
def test_compiled_projection(compiled_frames, step):
    actual, expected, data = compiled_frames[step]
    _compare(data, actual, expected)
