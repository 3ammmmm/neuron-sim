"""Analytic triangles and a scalar, affine-interpolation cloth reference.

Check both NKI execution paths against the reference, including the active directions.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_strain_limit.reference import cloth_strain_limit
from neuron_sim.cloth.core.cloth_strain_limit import reference as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _same(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _triangle(dtype):
    uv = np.array([[[0, 0], [1, 0], [0, 1]]], dtype=dtype)
    position = np.array([[[-0., 0, 0], [2, 0, 0], [0, 0.5, 0]]], dtype=dtype)
    velocity = np.array([[[0.5, -0., 1], [0, 1, 2], [3, 2, 1]]], dtype=dtype)
    return uv, position, velocity, np.array([[0, 1, 2]])


@pytest.mark.parametrize(('lower', 'upper', 'warp', 'weft'), [
    ((0, 0), (1.25, 3), -0.75, 0),
    ((0, 0.75), (2, 1), 0, 0.25),
    ((0.5, 0.75), (1.25, 1.5), -0.75, 0.25),
    ((1, 1), (1, 1), -1, 0.5),
    ((0, 0.5), (2, 2), 0, 0),
])
def test_fixed_origin(dtype, lower, upper, warp, weft):
    uv, position, velocity, faces = _triangle(dtype)
    state = cloth_strain_limit(uv, position, velocity, faces, [0, 2, 0.5], lower, upper, 0.25, 3)
    delta = np.array([[[0, 0, 0], [warp, 0, 0], [0, weft, 0]]], dtype=dtype)
    force = np.zeros_like(position)
    force[0, 1, 0] = 8 * warp
    force[0, 2, 1] = 32 * weft
    force[0, 0] -= force[0, 1] + force[0, 2]
    reaction = np.zeros_like(position)
    reaction[0, 0] -= force[0, 0]
    for actual, start, change in [(state.position, position, delta), (state.velocity, velocity, 4 * delta)]:
        _same(actual, np.where(change != 0, start + change, start))
    _same(state.node_force, force)
    _same(state.reaction, reaction)


@pytest.mark.parametrize('rotate', [False, True])
def test_unequal_mass(dtype, rotate):
    uv, position, velocity, faces = _triangle(dtype)
    if rotate:
        uv = uv[..., ::-1].copy()
        uv[..., 0] *= -1
    state = cloth_strain_limit(uv, position, velocity, faces, [1, 3, 2], 0, [1, 1.5], 0.5, 1)
    shift = 0.125 if rotate else 0.25
    delta = np.array([[[shift, 0, 0], [-3 * shift, 0, 0], [0, 0, 0]]], dtype=dtype)
    _same(state.position, position + delta)
    _same(state.velocity, np.where(delta != 0, velocity + 2 * delta, velocity))
    np.testing.assert_array_equal(state.node_force, [[[4 * shift, 0, 0], [-4 * shift, 0, 0], [0, 0, 0]]])
    _same(state.reaction, np.zeros_like(position))


@pytest.mark.parametrize('case', ['shear', 'inside', 'fixed', 'zero rounds', 'empty', 'zero edge',
                                  'collinear', 'thin', 'collapsed'])
def test_no_response(dtype, case):
    uv, position, velocity, faces = _triangle(dtype)
    if case == 'shear':
        position[0, 1:] = [[1, 0, 0], [0.6, 0.8, 0]]
    elif case == 'inside':
        position[0, 1:] = [[1.125, 0, 0], [0, 0.875, 0]]
    elif case == 'empty':
        uv, faces = uv[:0], faces[:0]
    elif case == 'zero edge':
        uv[0, 1] = 0
    elif case in ('collinear', 'thin'):
        uv[0, 2] = [1, 0 if case == 'collinear' else np.finfo(dtype).eps]
    elif case == 'collapsed':
        position[:] = position[:, :1]
    with np.errstate(all='raise'):
        state = cloth_strain_limit(uv, position, velocity, faces, int(case != 'fixed'),
                                   0.75, 1.25, 0.25, 0 if case == 'zero rounds' else 3)
    _same(state.position, position)
    _same(state.velocity, velocity)
    _same(state.node_force, np.zeros_like(position))
    _same(state.reaction, np.zeros_like(position))


@pytest.mark.parametrize('weft_length', [0, 2])
def test_fixed_edge(dtype, weft_length):
    uv, position, velocity, faces = _triangle(dtype)
    position[0, 2, 1] = weft_length
    state = cloth_strain_limit(uv, position, velocity, faces, [0, 1, 0], 0.75, 1.25, 0.5, 2)
    expected = position.copy()
    expected[0, 1, 0] = 1.25
    _same(state.position, expected)
    _same(state.velocity[:, ::2], velocity[:, ::2])
    np.testing.assert_array_equal(state.reaction, [[[-3, 0, 0], [0, 0, 0], [0, 0, 0]]])


def _iterate(uv, predicted, velocity, faces, masses, lower, upper, dt, rounds):
    position = predicted.astype(np.float64)
    force = np.zeros_like(position)
    magnitude = np.zeros_like(position)
    coefficients = []
    for triangle in uv:
        affine = np.column_stack((triangle, np.ones(3)))
        coefficients.append(None if np.linalg.matrix_rank(affine) < 3 else np.linalg.inv(affine)[:2])
    for env, nodes in enumerate(position):
        for _ in range(rounds):
            change = np.zeros_like(nodes)
            for face, indices in enumerate(faces):
                if coefficients[face] is None:
                    continue
                for axis, row in enumerate(coefficients[face]):
                    tangent = sum(weight * nodes[node] for node, weight in zip(indices, row, strict=True))
                    stretch = np.linalg.norm(tangent)
                    target = min(max(stretch, lower[env, face, axis]), upper[env, face, axis])
                    if not stretch or target == stretch:
                        continue
                    grads = np.outer(row, tangent / stretch)
                    denom = sum(masses[env, node] * grad.dot(grad)
                                for node, grad in zip(indices, grads, strict=True))
                    if not denom:
                        continue
                    for node, grad in zip(indices, grads, strict=True):
                        impulse = (target - stretch) * grad / denom
                        change[node] += masses[env, node] * impulse
                        force[env, node] += impulse / dt**2
                        magnitude[env, node] += abs(impulse) / dt**2
            nodes += change
    speed = velocity + (position - predicted) / dt
    reaction = np.where(masses[..., None] == 0, -force, 0)
    return (position, speed, force, reaction), magnitude


@pytest.mark.parametrize('envs', [1, 7, 129])
@pytest.mark.parametrize('rounds', [1, 4])
def test_shared(dtype, envs, rounds):
    rng = np.random.default_rng(1508)
    faces = np.array([[0, 1, 2], [2, 3, 1], [2, 4, 3], [0, 2, 4]])
    uv = np.array([[[0, 0], [1, 0], [0, 1]], [[2, 1], [2.75, 2], [3.75, 1.25]],
                   [[1, 0], [0.4, 0.8], [1.8, 0.6]], [[0, 0], [1, 1], [2, 2]]], dtype=dtype)
    base = [[0, 0, 0], [1.5, 0, 0.125], [0, 0.625, 0], [1.25, 1, -0.25], [0.5, 1.5, 0.25]]
    predicted = (base + rng.uniform(-0.08, 0.08, (envs, 5, 3))).astype(dtype)
    velocity = rng.uniform(-0.5, 0.5, predicted.shape).astype(dtype)
    masses = rng.uniform(0.5, 2, (envs, 5)).astype(dtype)
    masses[::2, :2] = 0
    masses[1::3, 2] = 0
    lower = rng.uniform([0.7, 0.8], [0.8, 0.95], (envs, 4, 2)).astype(dtype)
    upper = rng.uniform([1.05, 1.2], [1.2, 1.4], lower.shape).astype(dtype)
    args = uv, predicted, velocity, faces, masses, lower, upper, 0.5, rounds
    expected, magnitude = _iterate(*args)
    saved = predicted.copy(), velocity.copy()
    state = cloth_strain_limit(*args)
    for actual, original in zip((predicted, velocity), saved, strict=True):
        _same(actual, original)
    _same(state.position[masses == 0], predicted[masses == 0])
    _same(state.velocity[masses == 0], velocity[masses == 0])
    _same(state.reaction[masses > 0], np.zeros_like(predicted[masses > 0]))
    for name, actual, ref in zip(state._fields, state, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == predicted.shape
        scale = rounds * (1 + magnitude) if name in ('node_force', 'reaction') else 1 + abs(ref)
        ratio = np.max(abs(actual - ref) / (16 * np.finfo(dtype).eps * scale))
        assert ratio <= 1


@pytest.mark.parametrize(('lower', 'upper'), [(-1, 1), (1, [0.5, 2]), (0, np.inf), (np.nan, 1)])
def test_invalid_limits(dtype, lower, upper):
    with pytest.raises(ValueError, match='stretch limits'):
        cloth_strain_limit(*_triangle(dtype), 1, lower, upper, 0.25, 1)


TOL = 16 * np.finfo(np.float32).eps
CASES = ['warp', 'weft', 'both', 'rotated', 'inside', 'fixed', 'fixed-edge', 'collapsed', 'zero-column',
         'collinear', 'zero-edge', 'thin', 'zero-rounds', 'boundary', 'shared-1', 'shared-3', 'shared-129']


def _case(case):
    if case.startswith('shared'):
        count = 129 if case == 'shared-129' else 7
        rounds = 1 if case == 'shared-1' else 3
        rng = np.random.default_rng(115)
        faces = np.array([[0, 1, 2], [2, 3, 1], [2, 4, 3], [0, 2, 4]])
        uv = np.array([[[0, 0], [1, 0], [0, 1]], [[2, 1], [2.75, 2], [3.75, 1.25]],
                       [[1, 0], [0.4, 0.8], [1.8, 0.6]], [[0, 0], [1, 1], [2, 2]]], np.float32)
        base = [[0, 0, 0], [1.5, 0, 0.125], [0, 0.625, 0], [1.25, 1, -0.25], [0.5, 1.5, 0.25]]
        position = (base + rng.uniform(-0.08, 0.08, (count, 5, 3))).astype(np.float32)
        velocity = rng.uniform(-0.5, 0.5, position.shape).astype(np.float32)
        mass = rng.uniform(0.5, 2, (count, 5)).astype(np.float32)
        mass[::2, :2] = 0
        mass[1::3, 2] = 0
        lower = rng.uniform([0.7, 0.8], [0.8, 0.95], (count, 4, 2)).astype(np.float32)
        upper = rng.uniform([1.05, 1.2], [1.2, 1.4], lower.shape).astype(np.float32)
        return uv, position, velocity, faces, mass, lower, upper, 0.5, rounds
    uv, position, velocity, faces = _triangle(np.float32)
    mass = [0, 2, 0.5]
    lower, upper = [0.625, 0.75], [1.25, 1.5]
    if case == 'warp':
        lower[1] = 0.25
    elif case == 'weft':
        upper[0] = 3
    elif case == 'rotated':
        uv = uv[..., ::-1].copy()
        mass = [1, 3, 2]
    elif case == 'inside':
        position[0, 1:] = [[1, 0, 0], [0.6, 0.8, 0]]
    elif case == 'fixed':
        mass = 0
    elif case == 'fixed-edge':
        mass = [0, 1, 0]
    elif case == 'collapsed':
        position[:] = position[:, :1]
    elif case == 'zero-column':
        position[0, 1] = 0
    elif case == 'collinear':
        uv[0, 2] = [2, 0]
    elif case == 'zero-edge':
        uv[0, 1] = 0
    elif case == 'thin':
        uv[0, 2] = [1, np.finfo(np.float32).eps]
    elif case == 'boundary':
        position = np.repeat(position, 128, axis=0)
        velocity = np.repeat(velocity, 128, axis=0)
        position[0, 1, 0] = upper[0]
        position[1, 2, 1] = lower[1]
        position[2::2, 1, 0] = 1
        position[2::3, 2, 1] = 1
    return uv, position, velocity, faces, mass, lower, upper, 0.25, 0 if case == 'zero-rounds' else 2


def _reference(args):
    uv, position, velocity, faces, mass, lower, upper, dt, rounds = args
    mass = np.broadcast_to(np.asarray(mass, np.float32), position.shape[:2])
    weights = numpy_ref._material_weights(uv)
    mobile = (mass[:, faces, None] * weights**2).sum(axis=2) > 0
    hit = np.zeros_like(mobile)
    magnitude = np.zeros_like(position, np.float64)
    near = np.zeros_like(mobile)
    for _ in range(rounds):
        points = position[:, faces]
        tangent = weights[:, 1:].swapaxes(-1, -2) @ (points[:, :, 1:] - points[:, :, :1])
        length = np.sqrt((tangent**2).sum(axis=-1))
        eligible = mobile & (length > 0)
        for bound in (lower, upper):
            limit = np.asarray(bound, np.float32)
            near |= ~hit & eligible & (abs(length - limit) < TOL * (1 + abs(limit)))
        hit |= eligible & ((length < lower) | (length > upper))
        for index, face in enumerate(faces):
            single = numpy_ref.cloth_strain_limit(uv[index:index + 1], position, velocity, face[None], mass,
                                                  np.broadcast_to(lower, hit.shape)[:, index:index + 1],
                                                  np.broadcast_to(upper, hit.shape)[:, index:index + 1], dt, 1)
            magnitude += abs(single.node_force)
        position = numpy_ref.cloth_strain_limit(uv, position, velocity, faces, mass, lower, upper, dt, 1).position
    return numpy_ref.cloth_strain_limit(*args), hit, near, magnitude


def _check(args, fields, mask):
    expected, hit, near, magnitude = _reference(args)
    assert mask.shape == hit.shape and ((mask == 0) | (mask == 1)).all()
    assert near.sum() <= 0.01 * near.size
    np.testing.assert_array_equal(mask[~near], hit[~near])
    fixed = np.broadcast_to(args[4], args[1].shape[:2]) == 0
    for index, (actual, ref) in enumerate(zip(fields, expected, strict=True)):
        assert actual.shape == ref.shape and actual.dtype == np.float32 and np.isfinite(actual).all()
        scale = 1 + abs(ref) if index < 2 else max(1, args[-1]) * (1 + magnitude)
        ratio = np.max(abs(actual.astype(np.float64) - ref) / (TOL * scale))
        assert ratio <= 1
        exact = fixed if index < 2 else magnitude == 0
        if index == 3:
            exact |= ~fixed[..., None]
        exact = exact.copy()
        exact[~hit.any(axis=(1, 2))] = True
        assert actual[exact].tobytes() == ref[exact].tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.cloth.core.cloth_strain_limit import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = _case(case)
    with simulator_only():
        state, hit = kernel.cloth_strain_limit(*args, return_hit=True)
    _check(args, state, hit)
    if case == 'both':
        np.testing.assert_array_equal(state.reaction, [[[-6, 8, 0], [0, 0, 0], [0, 0, 0]]])


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiler(case, tmp_path):
    from neuron_sim.cloth.core.cloth_strain_limit import kernel

    args = _case(case)
    uv, position, velocity, faces, mass, lower, upper, dt, rounds = args
    program = kernel.build(uv, faces, position.shape[1], dt, rounds)
    limits = (len(position), len(faces), 2)
    data = SimpleNamespace(nenv=len(position), predicted_position=position, predicted_velocity=velocity,
                           inv_mass=np.broadcast_to(mass, position.shape[:2]), lower=np.broadcast_to(lower, limits),
                           upper=np.broadcast_to(upper, limits))
    compile_trn2 = compiled.compile_trn2
    batches = []
    for index, inputs in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    *fields, mask = [np.concatenate(parts)[:len(position), 0] for parts in zip(*batches, strict=True)]
    _check(args, fields, mask)


@pytest.mark.simulator
def test_nki_inline():
    from neuron_sim.cloth.core.cloth_strain_limit import kernel
    from neuron_sim.runtime.conv import Context

    cx = Context(2)
    inputs = [cx.temp(3, 3), cx.temp(3, 3), cx.temp(3, 1), cx.temp(1, 2), cx.temp(1, 2), cx.temp(1, 6)]
    live = cx.live
    outputs = kernel.emit(cx, *inputs, np.array([[0, 1, 2]]), np.float32(0.25), 2)
    for tile in outputs:
        cx.release(tile)
    assert cx.live == live and cx.instructions['DMA'] == 0
    assert not cx.free.intersection(tile.slot for tile in inputs)


@pytest.mark.simulator
def test_nki_empty():
    from neuron_sim.cloth.core.cloth_strain_limit import kernel
    from tests.support.kernel_contract_checks import simulator_only

    uv, position, velocity, faces = _triangle(np.float32)
    with simulator_only():
        state, hit = kernel.cloth_strain_limit(uv[:0], position, velocity, faces[:0], 1, 0, 1, 0.5, 3, return_hit=True)
    assert hit.shape == (1, 0, 2)
    assert state.position.tobytes() == position.tobytes() and state.velocity.tobytes() == velocity.tobytes()
    assert not state.node_force.any() and not state.reaction.any()
