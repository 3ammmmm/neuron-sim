"""Compare physical NKI and compiler-simulated frames with independent reference rollouts.

Independent two-surface interpolation and constraint-space checks.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cloth_pbd_binding import reference as numpy_ref
from neuron_sim.coupling.deformable.cloth_pbd_binding.reference import Surface, advance
from tests.support import compiled

CASES = [
    ('interior', 1, 1), ('rigid', 7, 1), ('edge', 7, 2), ('vertex', 1, 1),
    ('fixed', 7, 2), ('disabled', 7, 1), ('padding', 7, 1), ('empty', 7, 1),
    ('drift', 7, 0), ('reversed', 7, 3), ('shared', 1, 2), ('shared', 7, 2), ('shared', 129, 2),
]


def _scene(kind, count, iterations):
    rng = np.random.default_rng(118 + count)

    def mesh(size):
        position = rng.uniform(-.5, .5, (count, size, 3)).astype(np.float32)
        speed = rng.uniform(-.3, .3, position.shape).astype(np.float32)
        mass = rng.uniform(.5, 2., (count, size)).astype(np.float32)
        return numpy_ref.Surface(position, speed, mass, np.ones(mass.shape, bool))

    cloth, pbd = mesh(5), mesh(8)
    cloth.inv_mass[:, 1] = pbd.inv_mass[:, 6] = 0
    pairs = np.array([[[0, 1, 3], [6, 2, 7]], [[3, 4, 1], [1, 6, 2]], [[1, 2, 3], [2, 4, 5]]])
    if kind in ('interior', 'rigid', 'edge', 'vertex'):
        pairs = np.array([[[2, 0, 1], [3, 2, 0]]])
        cloth, pbd = (numpy_ref.Surface(*(array[:, :size] for array in surface))
                      for size, surface in ((3, cloth), (4, pbd)))
    elif kind == 'empty':
        pairs = pairs[:0]
    elif kind == 'reversed':
        pairs = pairs[::-1]
    shape = count, len(pairs)
    weights = rng.dirichlet([2, 3, 1], (*shape, 2)).astype(np.float32)
    gap = rng.uniform(-.2, .2, (*shape, 3)).astype(np.float32)
    compliance = rng.uniform(.125, .5, shape).astype(np.float32)
    enabled = np.ones(shape, bool)
    if kind == 'rigid':
        compliance.fill(0)
    elif kind == 'edge':
        weights[:] = [[0, .75, .25], [.625, .375, 0]]
    elif kind == 'vertex':
        weights[:] = [[1, 0, 0], [0, 0, 1]]
    elif kind == 'fixed':
        cloth.inv_mass.fill(0)
        pbd.inv_mass.fill(0)
        cloth.inv_mass[1::2, 0] = 1
        weights[1::2, 0, 0] = [0, .25, .75]
        compliance[::2] = 0
    elif kind == 'disabled':
        enabled.fill(False)
        weights.fill(np.nan)
        gap.fill(np.nan)
        compliance.fill(np.nan)
    elif kind == 'padding':
        pbd.valid[::2, 7] = False
        cloth.valid[1::2, 4] = False
        for surface in (cloth, pbd):
            for field in surface[:3]:
                field[~surface.valid] = np.nan
        weights[::2, 0] = np.nan
        gap[1::2, 1] = np.nan
    elif kind == 'shared':
        enabled[::3, 2] = False
        pbd.valid[1::4, 7] = False
        weights[:, 1, 0] = [.25, 0, .75]
        weights[:, 2, 1] = [0, 1, 0]
    return dict(timestep=.375 if kind == 'interior' else .5, cloth=cloth, pbd=pbd, bindings=pairs,
                weights=weights, rest_gap=gap, compliance=compliance, constraint_valid=enabled, iterations=iterations)


def _next(case, result):
    updated = dict(case, constraint_valid=case['constraint_valid'].copy(), rest_gap=case['rest_gap'] + .125)
    updated['constraint_valid'][:, 2] ^= True
    for name, old, new in (('cloth', 1, 3), ('pbd', 6, 2)):
        surface, step = case[name], getattr(result, name)
        mass = surface.inv_mass.copy()
        mass[:, old], mass[:, new] = 1.25, 0
        updated[name] = numpy_ref.Surface(step.position, step.velocity, mass, surface.valid)
    return updated


def _compile(case, folder):
    from neuron_sim.coupling.deformable.cloth_pbd_binding import kernel

    tools = compiled.namespace()
    cloth, pbd = case['cloth'], case['pbd']
    count, rows = case['compliance'].shape
    model = kernel.Model(case['timestep'], cloth.position.shape[1], pbd.position.shape[1],
                         case['bindings'], case['iterations'])
    program = kernel.build(model)
    inputs = (*cloth, *pbd, case['weights'], case['rest_gap'], case['compliance'], case['constraint_valid'])
    data = SimpleNamespace(nenv=count, **dict(zip(program.reads, inputs, strict=True)))
    batches = []
    for index, args in enumerate(program.batches(data)):
        path = folder / str(index)
        path.mkdir(parents=True)
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        stats = tools['instruction_counts'](path)
        assert stats and len(outputs) == (10 if rows else 6)
        for slot, tile in enumerate(outputs):
            assert tile.dtype == (np.int32 if slot == 9 else np.float32)
            assert tile.shape[:2] == (128, 1)
        batches.append(outputs)
    assert len(batches) == (count + 127) // 128
    arrays = [np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True)]
    if not rows:
        arrays.extend([np.empty_like(case[key]) for key in ('weights', 'weights', 'rest_gap', 'constraint_valid')])
    for slot in (6, 7):
        arrays[slot] = arrays[slot].reshape(count, rows, 2, 3)
    bits = arrays[9].reshape(count, rows)
    assert np.isin(bits, [0, 1]).all()
    return numpy_ref.ClothPbdBinding(numpy_ref.SurfaceStep(*arrays[:3]), numpy_ref.SurfaceStep(*arrays[3:6]),
                                     *arrays[6:9], bits.astype(bool))


def _reaction_scale(case, reference, side):
    name = ('cloth', 'pbd')[side]
    scale = np.zeros_like(getattr(reference, name).reaction, dtype=np.float64)
    for row, pair in enumerate(case['bindings']):
        active = ~reference.no_response[:, row]
        for corner, node in enumerate(pair[side]):
            weight = case['weights'][active, row, side, corner, None]
            force = weight * reference.multiplier[active, row] / case['timestep'] ** 2
            scale[active, node] += abs(force)
    return max(1, case['iterations']) * (1 + scale)


def _check(case, actual, reference, frame, reference_case):
    from neuron_sim.coupling.deformable.cloth_pbd_binding import kernel

    np.testing.assert_array_equal(actual.no_response, reference.no_response, strict=True)
    local = numpy_ref.advance(**case) if frame else reference
    disabled = local.no_response
    for key in ('multiplier', 'point_position', 'point_velocity'):
        assert getattr(actual, key)[disabled].tobytes() == getattr(local, key)[disabled].tobytes()
    for name in ('cloth', 'pbd'):
        surface, step = case[name], getattr(actual, name)
        fixed = surface.valid & (surface.inv_mass == 0)
        assert step.position[fixed].tobytes() == surface.position[fixed].tobytes()
        assert not step.position[~surface.valid].any()
        assert not step.velocity[fixed | ~surface.valid].any()
        assert not step.reaction[~fixed].any()
        free = disabled.all(axis=1) | (case['iterations'] == 0)
        for got, want in zip(step, getattr(local, name), strict=True):
            assert got[free].tobytes() == want[free].tobytes()
    got = (*actual.cloth, *actual.pbd, *actual[2:-1])
    want = (*reference.cloth, *reference.pbd, *reference[2:-1])
    for name, value, expected in zip(kernel.BINDING.writes[:-1], got, want, strict=True):
        assert value.dtype == expected.dtype == np.float32 and value.shape == expected.shape
        assert np.isfinite(value).all() and np.isfinite(expected).all()
        target = expected.astype(np.float64)
        error = abs(value - target)
        scale = 1 + abs(target)
        if name.endswith('_reaction'):
            scale = _reaction_scale(reference_case, reference, int(name.startswith('pbd')))
        ratio = error / (16 * np.finfo(np.float32).eps * scale)
        worst = np.unravel_index(ratio.argmax(), ratio.shape) if ratio.size else ()
        summary = (f'{name} frame={frame + 1} max_abs={error.max(initial=0):.9g} '
                   f'ratio={ratio.max(initial=0):.9g} at={tuple(map(int, worst))}')
        assert ratio.max(initial=0) <= 1, summary


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('kind', 'count', 'iterations'), CASES)
def test_binding(level, kind, count, iterations, tmp_path):
    from neuron_sim.coupling.deformable.cloth_pbd_binding import kernel
    from tests.support.kernel_contract_checks import simulator_only

    case = reference = _scene(kind, count, iterations)
    for frame in range(2 if kind == 'shared' else 1):
        expected = numpy_ref.advance(**reference)
        if level == 'level1':
            with simulator_only():
                actual = kernel.advance(**case)
        else:
            actual = _compile(case, tmp_path / str(frame))
        _check(case, actual, expected, frame, reference)
        if kind == 'shared' and frame == 0:
            case, reference = _next(case, actual), _next(reference, expected)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def scene(dtype, count=1):
    rng = np.random.default_rng(137)

    def mesh(size):
        position = rng.uniform(-0.5, 0.5, (count, size, 3)).astype(dtype)
        velocity = rng.uniform(-0.25, 0.25, position.shape).astype(dtype)
        inv_mass = rng.uniform(0.5, 2, (count, size)).astype(dtype)
        return Surface(position, velocity, inv_mass, np.ones_like(inv_mass, bool))

    cloth, pbd = mesh(4), mesh(7)
    cloth.inv_mass[:, 1] = 0
    pbd.inv_mass[:, 5] = 0
    bindings = np.array([[[0, 1, 2], [5, 2, 6]], [[2, 1, 3], [0, 5, 2]], [[3, 1, 2], [1, 3, 4]]])
    weights = rng.dirichlet([2, 2, 2], (count, 3, 2)).astype(dtype)
    weights[:, 1, 0] = [0.25, 0.75, 0]
    weights[:, 2, 1] = [0, 0, 1]
    gap = rng.uniform(-0.2, 0.2, (count, 3, 3)).astype(dtype)
    compliance = rng.uniform(0.125, 0.5, (count, 3)).astype(dtype)
    enabled = np.ones((count, 3), bool)
    enabled[1::3, 0] = False
    pbd.valid[2::4, 4] = False
    return dict(timestep=0.5, cloth=cloth, pbd=pbd, bindings=bindings, weights=weights,
                rest_gap=gap, compliance=compliance, constraint_valid=enabled)


def dense_step(case, iterations):
    dt = case['timestep']
    cloth, pbd = case['cloth'], case['pbd']
    count, rows = case['compliance'].shape
    start = cloth.position.shape[1]
    position, velocity, mass_inv, valid = [np.concatenate(pair, axis=1) for pair in zip(cloth, pbd, strict=True)]
    final = np.zeros(position.shape)
    speed = np.zeros_like(final)
    reaction = np.zeros_like(final)
    points = np.zeros(case['weights'].shape)
    rates = np.zeros_like(points)
    multiplier = np.zeros(case['rest_gap'].shape)
    no_response = np.ones((count, rows), bool)
    for env in range(count):
        interp = np.zeros((2, rows, position.shape[1]))
        for row, (left, right) in enumerate(case['bindings']):
            nodes = np.r_[left, start + right]
            if case['constraint_valid'][env, row] and valid[env, nodes].all():
                interp[0, row, left], interp[1, row, start + right] = case['weights'][env, row]
        jac = interp[1] - interp[0]
        moving = valid[env] & (mass_inv[env] > 0)
        fixed = valid[env] & ~moving
        inverse = np.diag(np.where(moving, mass_inv[env], 0).astype(float))
        free = np.where(valid[env, :, None], position[env], 0).astype(float)
        free[moving] += dt * velocity[env, moving].astype(float)
        system = jac @ inverse @ jac.T
        responsive = np.diag(system) > 0
        no_response[env] = ~responsive
        matrix = system[np.ix_(responsive, responsive)] + np.diag(case['compliance'][env, responsive] / dt**2)
        rhs = case['rest_gap'][env, responsive] - jac[responsive] @ free
        for _ in range(iterations):
            residual = rhs - np.triu(matrix, 1) @ multiplier[env, responsive]
            multiplier[env, responsive] = np.linalg.solve(np.tril(matrix), residual)
        impulse = jac.T @ multiplier[env]
        final[env] = free + inverse @ impulse
        speed[env, moving] = (final[env, moving] - position[env, moving]) / dt
        reaction[env, fixed] = -impulse[fixed] / dt**2
        points[env] = (interp @ final[env]).transpose(1, 0, 2)
        rates[env] = (interp @ speed[env]).transpose(1, 0, 2)
    return final, speed, reaction, points, rates, multiplier, no_response


def compare(result, reference, dtype):
    fields = [np.concatenate(pair, axis=1) for pair in zip(result.cloth, result.pbd, strict=True)]
    ratios = []
    for actual, expected in zip((*fields, *result[2:-1]), reference[:-1], strict=True):
        assert actual.dtype == dtype
        ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
        assert np.all(ratio <= 1), ratio.max()
        ratios.append(ratio.max(initial=0))
    np.testing.assert_array_equal(result.no_response, reference[-1], strict=True)
    return ratios


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 3])
def test_two_frames(dtype, count, iterations):
    case = scene(dtype, count)
    reference = case.copy()
    for _ in range(2):
        expected = dense_step(reference, iterations)
        actual = advance(**case, iterations=iterations)
        compare(actual, expected, dtype)
        start = case['cloth'].position.shape[1]
        for name, slots in [('cloth', slice(start)), ('pbd', slice(start, None))]:
            state, step = case[name], getattr(actual, name)
            fixed = state.valid & (state.inv_mass == 0)
            assert step.position[fixed].tobytes() == state.position[fixed].tobytes()
            assert not step.velocity[fixed].any() and not step.reaction[~fixed].any()
            assert not step.position[~state.valid].any() and not step.velocity[~state.valid].any()
            case[name] = state._replace(position=step.position, velocity=step.velocity)
            reference[name] = state._replace(position=expected[0][:, slots], velocity=expected[1][:, slots])


@pytest.mark.parametrize('compliance', [0, 0.25])
@pytest.mark.parametrize('vertex', [False, True])
def test_single_connection(dtype, compliance, vertex):
    case = scene(dtype)
    case['constraint_valid'][:, 1:] = False
    case['compliance'][0, 0] = compliance
    case['rest_gap'][0, 0] = [0.25, -0.5, 1]
    cloth, pbd = case['cloth'], case['pbd']
    cloth.position[:] = 0
    pbd.position[:] = [1, 2, -1]
    cloth.velocity[:] = [0.5, 0, -1]
    pbd.velocity[:] = [-1, 1, 0]
    cloth.inv_mass[:] = 1
    pbd.inv_mass[:] = 2
    if vertex:
        case['weights'][0, 0] = [[0, 1, 0], [0, 0, 1]]
        response = 3
    else:
        case['weights'][0, 0] = [[0.25, 0.5, 0.25], [0.5, 0.125, 0.375]]
        response = 3 / 8 + 2 * 26 / 64
    change = np.array([0, -3, 1.5]) / (response + 4 * compliance)
    actual = advance(**case)
    for side, (state, step, factor) in enumerate([(cloth, actual.cloth, -1), (pbd, actual.pbd, 2)]):
        predicted = state.position + 0.5 * state.velocity
        expected = predicted.astype(float)
        indices = case['bindings'][0, side]
        expected[0, indices] += factor * case['weights'][0, 0, side, :, None] * change
        assert np.any(step.position != predicted)
        assert np.all(abs(step.position - expected) <= 16 * np.finfo(dtype).eps * (1 + abs(expected)))
    compare(actual, dense_step(case, 1), dtype)


@pytest.mark.parametrize('support', ['cloth', 'pbd'])
def test_shared_support(dtype, support):
    case = scene(dtype)
    for name in ('cloth', 'pbd'):
        case[name].position[:] = 0
        case[name].velocity[:] = 0
        case[name].inv_mass[:] = 1
    fixed = 1 if support == 'cloth' else 5
    case[support].inv_mass[:, fixed] = 0
    case['constraint_valid'][:, 2] = False
    case['weights'][0, :2] = [[[1, 0, 0], [1, 0, 0]], [[0, 0, 1], [0, 1, 0]]]
    if support == 'cloth':
        case['weights'][0, :2, 0] = [0, 1, 0]
        case['weights'][0, 1, 1] = [1, 0, 0]
    case['rest_gap'][0, :2] = [[1, 2, -1], [-2, 0, 1]]
    case['compliance'][:] = 0.25
    actual = advance(**case)
    force = np.array([-2, 4, 0], dtype=dtype)
    expected = np.zeros_like(case[support].position)
    expected[0, fixed] = force if support == 'cloth' else -force
    np.testing.assert_array_equal(getattr(actual, support).reaction, expected, strict=True)
    compare(actual, dense_step(case, 1), dtype)


@pytest.mark.parametrize('mode', ['empty', 'disabled', 'padded', 'fixed', 'rest'])
def test_no_correction(dtype, mode):
    case = scene(dtype)
    if mode == 'empty':
        case['bindings'] = case['bindings'][:0]
        for field in ('weights', 'compliance', 'rest_gap', 'constraint_valid'):
            case[field] = case[field][:, :0]
    elif mode == 'fixed':
        for name in ('cloth', 'pbd'):
            case[name].inv_mass[:] = 0
    elif mode == 'rest':
        for name in ('cloth', 'pbd'):
            case[name].velocity[:] = 0
            case[name].position[:] = 0
        case['pbd'].position[:] = [1, 2, 3]
        case['weights'][:] = [0.25, 0.5, 0.25]
        case['rest_gap'][:] = [1, 2, 3]
    else:
        if mode == 'disabled':
            case['constraint_valid'][:] = False
        else:
            case['cloth'].valid[:, 1] = False
            case['cloth'].position[:, 1] = np.nan
            case['cloth'].inv_mass[:, 1] = np.nan
        for field in ('weights', 'compliance', 'rest_gap'):
            case[field][:] = np.nan
    actual = advance(**case, iterations=2)
    assert not actual.multiplier.any()
    assert not actual.cloth.reaction.any() and not actual.pbd.reaction.any()
    if mode != 'rest':
        assert actual.no_response.all()
    if mode in ('disabled', 'padded'):
        assert not actual.point_position.any() and not actual.point_velocity.any()
    for name in ('cloth', 'pbd'):
        state = case[name]
        moving = state.valid & (state.inv_mass > 0)
        expected = np.where(state.valid[..., None], state.position, 0)
        expected[moving] += 0.5 * state.velocity[moving]
        assert getattr(actual, name).position.tobytes() == expected.tobytes()
        recovered = np.zeros_like(expected)
        recovered[moving] = 2 * (expected[moving] - state.position[moving])
        assert getattr(actual, name).velocity.tobytes() == recovered.tobytes()
    compare(actual, dense_step(case, 2), dtype)


@pytest.mark.parametrize(('field', 'index', 'value'), [
    ('weights', (0, 0, 0, 1), -1), ('weights', (0, 1, 1), [0, 0, 0]),
    ('bindings', (0, 0, 1), 0), ('bindings', (0, 1, 2), 7),
    ('compliance', (0, 0), -1), ('rest_gap', (0, 0, 1), np.inf),
])
def test_invalid_binding(dtype, field, index, value):
    case = scene(dtype)
    case[field][index] = value
    with pytest.raises(ValueError):
        advance(**case)
