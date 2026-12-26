"""Projected-ray directional derivatives and virtual power of cloth hinges.

Two execution levels for signed hinge response and nodal virtual work.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_bend_damping.reference import cloth_bend_damping
from neuron_sim.cloth.core.cloth_bend_damping.reference import cloth_bend_damping as numpy_ref
from tests.support import compiled

HINGE = np.array([[0, 1, 2, 3]])
FLAT = [[0, 0, 0], [2, 0, 0], [0.5, 1, 0], [1.5, -1, 0]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _angle(points):
    start, end, left, right = np.moveaxis(points, -2, 0)
    axis = end - start
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    ray = left - start
    ray -= axis * np.sum(ray * axis, axis=-1, keepdims=True)
    target = start - right
    return np.arctan2(np.sum(target * np.cross(axis, ray), axis=-1), np.sum(target * ray, axis=-1))


def _derivative(points, direction):
    step = np.finfo(np.float64).eps ** 0.2

    def span(distance):
        delta = _angle(points + distance * direction) - _angle(points - distance * direction)
        return np.arctan2(np.sin(delta), np.cos(delta))

    return (8 * span(step) - span(2 * step)) / (12 * step)


def _check(name, actual, expected, dtype, scale=None):
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    tolerance = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 64 * np.finfo(np.float64).eps ** 0.8
    ratio = np.abs(actual.astype(np.float64) - expected) / (tolerance * (scale + 1))
    assert np.all(ratio <= 1), (name, ratio.max())


def _verify(position, velocity, hinges, damping, active, fixed):
    dtype = position.dtype
    result = cloth_bend_damping(position, velocity, hinges, damping, active, fixed)
    assert all(field.dtype == dtype for field in result[:-1])
    np.testing.assert_array_equal(result.valid, active, strict=True)
    points = position[:, hinges].astype(np.float64)
    speeds = velocity[:, hinges].astype(np.float64)
    rate = np.where(active, _derivative(points, speeds), 0)
    moment = -damping.astype(np.float64) * rate
    basis = np.eye(12).reshape(12, 1, 1, 4, 3)
    gradient = np.moveaxis(_derivative(points, basis), 0, -1).reshape(points.shape)
    force = moment[..., None, None] * gradient
    power = -np.sum(force * speeds, axis=(2, 3))
    assembled = np.zeros(position.shape)
    magnitude = np.zeros_like(assembled)
    for row, nodes in enumerate(hinges):
        for slot, node in enumerate(nodes):
            assembled[:, node] += force[:, row, slot]
            magnitude[:, node] += np.abs(force[:, row, slot])
    reaction = np.where(fixed[..., None], -assembled, 0)
    for name, expected in [('angle_rate', rate), ('moment', moment), ('force', force), ('dissipation', power),
                           ('node_force', assembled), ('reaction', reaction)]:
        actual = getattr(result, name)
        summed = name in ('node_force', 'reaction')
        _check(name, actual, expected, dtype, magnitude if summed else None)
        if not summed:
            np.testing.assert_array_equal(actual[~active], 0)
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    assert np.all(result.dissipation >= 0)
    applied = result.force.astype(np.float64)
    absolute_work = np.abs(force * speeds)
    _check('corner power', -np.sum(applied * speeds, axis=(2, 3)), power, dtype, absolute_work.sum(axis=(2, 3)))
    work = result.node_force.astype(np.float64) * velocity
    _check('node power', -work.sum(axis=(1, 2)), power.sum(axis=1), dtype, absolute_work.sum(axis=(1, 2, 3)))
    for terms, reference in [(applied, force), (np.cross(points, applied), np.cross(points, force))]:
        _check('balance', terms.sum(axis=2), np.zeros((*rate.shape, 3)), dtype, np.abs(reference).sum(axis=2))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    rng = np.random.default_rng(2103)
    mesh = np.array([[0, 0, 0], [2, 0.3, -0.1], [0.4, 1.6, 0.7], [1.3, -1.5, 0.6],
                     [-1.5, 0.2, -0.4], [2.3, 1.9, -0.3], [4, 0, 0]])
    hinges = np.array([[0, 1, 2, 3], [2, 0, 1, 4], [1, 2, 0, 5]])
    position = (mesh + rng.uniform(-0.2, 0.2, (count, *mesh.shape))).astype(dtype)
    velocity = rng.uniform(-0.8, 0.8, position.shape).astype(dtype)
    damping = rng.uniform(0.1, 1.7, (count, len(hinges))).astype(dtype)
    active = (np.arange(count)[:, None] + np.arange(3)) % 5 != 4
    fixed = (np.arange(count)[:, None] + np.arange(len(mesh))) % 3 == 0
    _verify(position, velocity, hinges, damping, active, fixed)


@pytest.mark.parametrize('tip', [(1.5, -1, 0), (1.5, 0, -1), (1.5, 0, 1), (1.5, 1, 0)])
def test_signed_fold(dtype, tip):
    position = np.array([FLAT, FLAT], dtype=dtype)
    position[:, 3] = tip
    velocity = np.zeros_like(position)
    velocity[:, 3] = np.cross(np.array([[2, 0, 0], [-2, 0, 0]]), tip)
    result = cloth_bend_damping(position, velocity, HINGE, 1.5)
    np.testing.assert_array_equal(result.angle_rate, [[2], [-2]])
    np.testing.assert_array_equal(result.moment, [[-3], [3]])
    np.testing.assert_array_equal(result.dissipation, [[6], [6]])
    np.testing.assert_array_equal(result.force[0], -result.force[1])
    _verify(position, velocity, HINGE, np.array(1.5, dtype), np.ones((2, 1), bool), np.zeros((2, 4), bool))


@pytest.mark.parametrize('spin', [(0, 0, 0), (2, -1, 3)])
def test_rigid_motion(dtype, spin):
    position = np.array([FLAT, FLAT], dtype=dtype)
    position[1, 3] = [1.5, 0, -1]
    velocity = np.cross(np.array(spin, dtype), position) + np.array([3, -2, 1], dtype)
    result = cloth_bend_damping(position, velocity, HINGE, 2, fixed=True)
    assert result.valid.all()
    for field in result[:-1]:
        assert field.tobytes() == np.zeros_like(field).tobytes()


def test_invalid_rows(dtype):
    position = np.array([FLAT] * 6, dtype=dtype)
    position[0, 1] = position[0, 0]
    position[1, 2] = [1, 0, 0]
    position[2, 3] = [3, 0, 0]
    position[3, 2] = [1, np.finfo(dtype).eps / 2, 0]
    position[4] = np.nan
    velocity = np.full_like(position, np.nan)
    velocity[5] = 0
    velocity[5, 3, 2] = 1
    active = np.arange(6)[:, None] != 4
    damping = np.where(np.arange(6)[:, None] == 5, 0, np.nan)
    with np.errstate(all='raise'):
        result = cloth_bend_damping(position, velocity, HINGE, damping, active, True)
    np.testing.assert_array_equal(result.valid, np.arange(6)[:, None] == 5)
    np.testing.assert_array_equal(result.angle_rate[:, 0], [0, 0, 0, 0, 0, -1])
    for field in result[1:-1]:
        assert field.tobytes() == np.zeros_like(field).tobytes()


def test_empty(dtype):
    position = np.array([FLAT], dtype=dtype)
    result = cloth_bend_damping(position, position, HINGE[:0])
    assert result.force.shape == (1, 0, 4, 3)
    assert result.valid.shape == (1, 0)
    np.testing.assert_array_equal(result.node_force, np.zeros_like(position))


@pytest.mark.parametrize('bad', [-1, np.nan, np.inf])
def test_bad_damping(bad):
    position = np.array([FLAT], dtype=float)
    with pytest.raises(ValueError, match='damping'):
        cloth_bend_damping(position, position, HINGE, bad)


CASES = ('forward', 'reverse', 'cut', 'corotation', 'translation', 'collapsed', 'disabled', 'undamped',
         'support', 'shared', 'permuted', 'frames')


def _frames(case):
    if case in ('shared', 'permuted', 'frames'):
        rng = np.random.default_rng(121)
        mesh = np.array([[0, 0, 0], [2, .3, -.1], [.4, 1.6, .7], [1.3, -1.5, .6],
                         [-1.5, .2, -.4], [2.3, 1.9, -.3], [4, 0, 0]])
        hinges = np.array([[0, 1, 2, 3], [2, 0, 1, 4], [1, 2, 0, 5]])
        if case == 'permuted':
            hinges = hinges[::-1, [1, 0, 3, 2]]
        count = 129 if case == 'frames' else 7
        for frame in range(2 if case == 'frames' else 1):
            position = (mesh + rng.uniform(-.2, .2, (count, *mesh.shape))).astype(np.float32)
            velocity = rng.uniform(-.8, .8, position.shape).astype(np.float32)
            damping = rng.uniform(.1, 1.7, (count, len(hinges))).astype(np.float32)
            active = (np.arange(count)[:, None] + np.arange(3) + frame) % 5 != 4
            fixed = (np.arange(count)[:, None] + np.arange(len(mesh)) + frame) % 3 == 0
            yield position, velocity, hinges, damping, active, fixed
        return

    count = 7 if case in ('collapsed', 'disabled', 'corotation') else 1
    position = np.array([FLAT] * count, np.float32)
    velocity = np.zeros_like(position)
    velocity[:, 3, 2] = 2 if case == 'reverse' else -2
    damping = np.full((count, 1), 1.5, np.float32)
    active = np.ones((count, 1), bool)
    fixed = np.zeros((count, 4), bool)
    if case == 'cut':
        position[:, 3, 1] = 1
    elif case in ('corotation', 'translation'):
        position[1::2, 3] = [1.5, 0, -1]
        spin = [2, -1, 3] if case == 'corotation' else [0, 0, 0]
        velocity[:] = np.cross(spin, position) + [3, -2, 1]
        fixed[:] = True
    elif case == 'collapsed':
        position[0, 1] = position[0, 0]
        position[1, 2] = [1, 0, 0]
        position[2, 3] = [3, 0, 0]
        position[3, 2] = [1, np.finfo(np.float32).eps / 2, 0]
        position[4, 2] = [1, np.finfo(np.float32).eps, 0]
        velocity[:5] = np.nan
        damping[:5] = np.nan
    elif case == 'disabled':
        active[::2] = False
        position[::2] = velocity[::2] = damping[::2] = np.nan
    elif case == 'undamped':
        damping[:] = 0
    elif case == 'support':
        fixed[:, [0, 3]] = True
        velocity[:, 0] = [.25, -.5, 1]
    yield position, velocity, HINGE, damping, active, fixed


def _compiled(program, inputs, folder):
    from neuron_sim.cloth.core.cloth_bend_damping import kernel

    position, velocity, hinges, damping, active, fixed = inputs
    data = SimpleNamespace(nenv=len(position), position=position, velocity=velocity, damping=damping,
                           active=active, fixed=fixed)
    compile_trn2 = compiled.namespace()['compile_trn2']
    batches = []
    for number, args in enumerate(program.batches(data)):
        path = folder / str(number)
        path.mkdir(parents=True)
        neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    fields = [np.concatenate(parts)[:len(position)] for parts in zip(*batches, strict=True)]
    rate, moment, force, nodes, reaction, power, valid = fields
    assert np.isin(valid, [0., 1.]).all()
    shape = (len(position), len(hinges))
    return kernel.ClothBendDamping(rate.reshape(shape), moment.reshape(shape), force.reshape(*shape, 4, 3),
                                   nodes.reshape(position.shape), reaction.reshape(position.shape),
                                   power.reshape(shape), valid.reshape(shape).astype(bool))


def _compare(actual, inputs):
    position, velocity, hinges, _, _, fixed = inputs
    expected = numpy_ref(*inputs)
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    magnitude = np.zeros_like(position, dtype=np.float64)
    np.add.at(magnitude, (slice(None), hinges), np.abs(expected.force))
    ratios = {}

    def check(name, got, want, scale):
        bound = 16 * np.finfo(np.float32).eps * (scale.astype(np.float64) + 1)
        ratio = np.abs(got.astype(np.float64) - want) / bound
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios[name])

    for name in expected._fields[:-1]:
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype
        summed = name in ('node_force', 'reaction')
        check(name, got, want, magnitude if summed else np.abs(want))
        if not summed:
            quiet = ~expected.valid if name == 'angle_rate' else expected.moment == 0
            assert got[quiet].tobytes() == np.zeros_like(want[quiet]).tobytes()
    np.testing.assert_array_equal(actual.reaction[fixed], -actual.node_force[fixed])
    np.testing.assert_array_equal(actual.reaction[~fixed], 0)
    for field in (actual.node_force, actual.reaction):
        quiet_nodes = field[(magnitude == 0).all(axis=2)]
        assert quiet_nodes.tobytes() == np.zeros_like(quiet_nodes).tobytes()
    assert np.all(actual.dissipation >= 0)
    speeds = np.where(expected.valid[..., None, None], velocity[:, hinges], 0).astype(np.float64)
    work = np.abs(expected.force * speeds)
    check('corner power', -(actual.force * speeds).sum(axis=(2, 3)), expected.dissipation, work.sum(axis=(2, 3)))
    node_work = actual.node_force.astype(np.float64) * np.where(np.isfinite(velocity), velocity, 0)
    check('node power', -node_work.sum(axis=(1, 2)), expected.dissipation.astype(np.float64).sum(axis=1),
          work.sum(axis=(1, 2, 3)))
    return ratios


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_response(case, level, tmp_path):
    from neuron_sim.cloth.core.cloth_bend_damping import kernel
    from tests.support.kernel_contract_checks import simulator_only

    program = None
    previous = None
    for frame, inputs in enumerate(_frames(case)):
        if level == 'nki':
            with simulator_only():
                result = kernel.cloth_bend_damping(*inputs)
        else:
            if program is None:
                program = kernel.build(hinges=inputs[2], vertices=inputs[0].shape[1])
            result = _compiled(program, inputs, tmp_path / str(frame))
        _compare(result, inputs)
        if case in ('forward', 'reverse', 'cut'):
            sign = 1 if case == 'forward' else -1
            np.testing.assert_array_equal(result.angle_rate, 2 * sign)
            np.testing.assert_array_equal(result.moment, -3 * sign)
            np.testing.assert_array_equal(result.dissipation, 6)
        if case in ('translation', 'corotation'):
            for field in result[:-1]:
                assert field.tobytes() == np.zeros_like(field).tobytes()
        if case == 'frames':
            assert not np.array_equal(result.node_force[0], result.node_force[128])
            if previous is not None:
                assert not np.array_equal(previous, result.angle_rate[128])
            previous = result.angle_rate[128].copy()


@pytest.mark.simulator
def test_nki_broadcast():
    from neuron_sim.cloth.core.cloth_bend_damping import kernel
    from tests.support.kernel_contract_checks import simulator_only

    position, velocity, hinges, damping, active, fixed = next(_frames('frames'))
    with simulator_only():
        result = kernel.cloth_bend_damping(position, velocity, hinges, damping[0], active[:, :1], fixed[0], G=2)
    _compare(result, (position, velocity, hinges, damping[0], active[:, :1], np.broadcast_to(fixed[0], fixed.shape)))


@pytest.mark.simulator
def test_empty_and_invalid_inputs():
    from neuron_sim.cloth.core.cloth_bend_damping import kernel

    position = np.array([FLAT], np.float32)
    empty = kernel.cloth_bend_damping(position, position, HINGE[:0])
    assert empty.force.shape == (1, 0, 4, 3)
    np.testing.assert_array_equal(empty.node_force, 0)
    with pytest.raises(TypeError, match='float32'):
        kernel.cloth_bend_damping(position, position.astype(np.float64), HINGE)
    with pytest.raises(IndexError, match='vertex'):
        kernel.cloth_bend_damping(position, position, HINGE + 1)
    with pytest.raises(ValueError, match='damping'):
        kernel.cloth_bend_damping(position, position, HINGE, -1.)
