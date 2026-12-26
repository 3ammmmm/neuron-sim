"""Dense incidence and scalar dynamics for cloth node loads, then the kernel against the reference.

Kernel part: two-frame checks shared by the simulator and trn2 compiler-side runs. Compiled part: both frames
use the trn2 compiler's simulated NEFF outputs.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step
from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, nenv=1):
    rng = np.random.default_rng(605)
    shape = (nenv, 6, 3)

    def vectors(size):
        return rng.integers(-12, 13, size=size).astype(dtype) / 4

    return dict(
        triangles=np.array([[4, 1, 3], [1, 4, 0], [0, 4, 2]], dtype=np.int32),
        hinges=np.array([[4, 1, 3, 0], [4, 0, 1, 2]], dtype=np.int32),
        triangle_force=vectors((nenv, 3, 3, 3)), bending_force=vectors((nenv, 2, 4, 3)),
        external_force=vectors(shape), position=vectors(shape), velocity=vectors(shape),
        mass=np.array([1, 2, 4, 1, 0.5, 2], dtype=dtype),
        damping=np.array([0, 0.5, 1, 0.25, 0.5, 1], dtype=dtype), dt=0.125,
        fixed=rng.integers(2, size=shape[:2]).astype(bool),
        target_position=vectors(shape), target_velocity=vectors(shape),
    )


def _assemble(nnode, nodes, loads):
    incidence = np.arange(nnode)[:, None] == nodes.ravel()
    return incidence.astype(np.float64) @ loads.reshape(len(loads), nodes.size, 3)


def _reference(triangles, triangle_force, hinges, bending_force, external_force, mass,
               position, velocity, fixed, target_position, dt, damping=0, target_velocity=0):
    nenv, nnode, _ = position.shape
    total = _assemble(nnode, triangles, triangle_force) + _assemble(nnode, hinges, bending_force)
    reaction = np.zeros_like(total)
    speed = velocity.astype(np.float64)
    moved = position.astype(np.float64)
    mass, fixed, dt, damping = [np.broadcast_to(value, (nenv, nnode)) for value in (mass, fixed, dt, damping)]
    target_position = np.broadcast_to(target_position, position.shape)
    target_velocity = np.broadcast_to(target_velocity, position.shape)
    for env, node, axis in np.ndindex(position.shape):
        index = (env, node, axis)
        pair = (env, node)
        total[index] += external_force[index] - damping[pair] * speed[index]
        if fixed[pair]:
            reaction[index] = -total[index]
            speed[index] = target_velocity[index]
            moved[index] = target_position[index]
        else:
            speed[index] += dt[pair] * total[index] / mass[pair]
            moved[index] += dt[pair] * speed[index]
    return total, reaction, speed, moved


def _check(case):
    expected = _reference(**case)
    original = {key: value.copy() for key, value in case.items() if isinstance(value, np.ndarray)}
    result = cloth_node_step(**case)
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, target.astype(case['position'].dtype), strict=True)
    for key, value in original.items():
        np.testing.assert_array_equal(case[key], value)
    return result


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_fan(dtype, nenv):
    case = _case(dtype, nenv)
    case['dt'] = np.arange(nenv, dtype=dtype)[:, None] % 4 / 16 + 0.0625
    _check(case)


def test_float32_roundoff(record_property):
    case = _case(np.float32, 129)
    for key in ('triangle_force', 'bending_force', 'external_force', 'velocity', 'position', 'damping'):
        case[key] /= 3
    case['dt'] = np.float32(0.07)
    case['mass'] += np.float32(0.3)
    fixed = case['fixed']
    case['mass'] = np.where(fixed, 0, case['mass'])
    total, reaction, velocity, position = _reference(**case)
    actual = cloth_node_step(**case)
    nnode = fixed.shape[1]
    magnitude = (
        _assemble(nnode, case['triangles'], abs(case['triangle_force']))
        + _assemble(nnode, case['hinges'], abs(case['bending_force']))
        + abs(case['external_force'])
        + abs(case['damping'][:, None] * case['velocity'].astype(np.float64))
    )
    for name, value, expected, scale in (
        ('force', actual.total_force, total, magnitude),
        ('reaction', actual.reaction[fixed], reaction[fixed], magnitude[fixed]),
        ('velocity', actual.velocity[~fixed], velocity[~fixed], abs(velocity[~fixed])),
        ('position', actual.position[~fixed], position[~fixed], abs(position[~fixed])),
    ):
        assert value.dtype == np.float32
        bound = 16 * np.finfo(np.float32).eps * (scale + 1)
        ratio = np.max(abs(value - expected) / bound)
        record_property(name, float(ratio))
        assert ratio <= 1, name
    for value, target in ((actual.position, case['target_position']), (actual.velocity, case['target_velocity'])):
        np.testing.assert_array_equal(value[fixed].view(np.uint32), target[fixed].view(np.uint32))
    np.testing.assert_array_equal(actual.reaction[~fixed].view(np.uint32), 0)


@pytest.mark.parametrize('faces,bends', [(False, True), (True, False), (False, False)])
def test_empty_topology(dtype, faces, bends):
    case = _case(dtype)
    if not faces:
        case.update(triangles=case['triangles'][:0], triangle_force=case['triangle_force'][:, :0])
    if not bends:
        case.update(hinges=case['hinges'][:0], bending_force=case['bending_force'][:, :0])
    _check(case)


def test_mixed_cancellation(dtype):
    case = _case(dtype)
    for key in ('triangle_force', 'bending_force', 'external_force', 'velocity'):
        case[key].fill(0)
    case['triangle_force'][0, 0, 0] = [1, 2, 3]
    case['triangle_force'][0, 2, 1] = [2, -4, 5]
    case['bending_force'][0, 1, 0] = [-5, 3, -1]
    case['external_force'][0, 4] = [2, -1, -7]
    result = _check(case)
    np.testing.assert_array_equal(result.total_force, 0)
    np.testing.assert_array_equal(result.reaction, 0)


@pytest.mark.parametrize('dt', [0, 0.25])
def test_moving_support(dtype, dt):
    case = _case(dtype)
    case.update(fixed=True, mass=0, dt=dt)
    del case['target_velocity']
    with np.errstate(divide='raise', invalid='raise'):
        result = _check(case)
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.position, case['target_position'])
    np.testing.assert_array_equal(result.reaction, -result.total_force)


def test_prescribed_motion_two_steps(dtype):
    case = _case(dtype, 7)
    case['fixed'][:, 4] = True
    case['mass'][4] = 0
    first = _check(case)
    case.update(position=first.position, velocity=first.velocity)
    case['target_position'][:, 4] += [1, -2, 3]
    case['target_velocity'][:, 4] = [-1, 0, 2]
    second = _check(case)
    np.testing.assert_array_equal(second.position[:, 4], first.position[:, 4] + [1, -2, 3])
    np.testing.assert_array_equal(second.velocity[:, 4], case['target_velocity'][:, 4])


@pytest.mark.parametrize('removed', ['triangle_force', 'bending_force', 'external_force', 'damping'])
def test_release_and_repin(dtype, removed):
    case = _case(dtype, 7)
    first = _check(case)
    case.update(position=first.position, velocity=first.velocity, fixed=~case['fixed'])
    case['target_position'] += 2
    case['target_velocity'] *= -1
    case[removed].fill(0)
    _check(case)


def test_isolated_external_force(dtype):
    case = _case(dtype)
    case.update(fixed=False, mass=2, dt=0.5)
    del case['damping']
    case['velocity'].fill(0)
    case['external_force'][0, 5] = [4, -8, 12]
    result = _check(case)
    np.testing.assert_array_equal(result.velocity[0, 5], [1, -2, 3])
    np.testing.assert_array_equal(result.position[0, 5], case['position'][0, 5] + [0.5, -1, 1.5])
    case.update(position=result.position, velocity=result.velocity)
    second = _check(case)
    np.testing.assert_array_equal(second.velocity[0, 5], [2, -4, 6])


def test_small_velocity_increment(dtype):
    case = _case(dtype)
    case.update(fixed=False, mass=1, dt=1, damping=0)
    case['velocity'][0, 5] = 1
    case['external_force'][0, 5] = np.finfo(dtype).eps
    case['position'][0, 5] = -1
    result = _check(case)
    np.testing.assert_array_equal(result.position[0, 5], np.finfo(dtype).eps)


@pytest.mark.parametrize('field,index', [('triangles', -1), ('hinges', 6)])
def test_invalid_corner(dtype, field, index):
    case = _case(dtype)
    case[field][-1, -1] = index
    with pytest.raises(IndexError):
        cloth_node_step(**case)


def test_reference_zero_free_mass(dtype):
    case = _case(dtype)
    case.update(fixed=False, mass=0)
    with pytest.raises(ValueError, match='mass'):
        cloth_node_step(**case)


SCENES = ('fan', 'strip', 'faces', 'hinges', 'isolated', 'paused', 'cancel', 'nonfinite')


def frame(scene, nenv):
    case = _case(np.float32, nenv)
    if scene == 'strip':
        case['triangles'] = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4]])
        case['hinges'] = np.array([[1, 2, 0, 3], [2, 3, 1, 4]])
        for name in ('position', 'velocity', 'external_force', 'fixed', 'target_position', 'target_velocity'):
            case[name] = case[name][:, :5]
        for name in ('mass', 'damping'):
            case[name] = case[name][:5]
    if scene in ('faces', 'isolated'):
        case['hinges'] = case['hinges'][:0]
        case['bending_force'] = case['bending_force'][:, :0]
    if scene in ('hinges', 'isolated'):
        case['triangles'] = case['triangles'][:0]
        case['triangle_force'] = case['triangle_force'][:, :0]
    fixed = case['fixed']
    fixed[:, :3] = [False, True, False]
    fixed[:, 4] = True
    for key in ('mass', 'damping', 'dt'):
        case[key] = np.broadcast_to(np.float32(case[key]), fixed.shape).copy()
    if scene in ('fan', 'strip'):
        rng = np.random.default_rng(105)
        for name in ('triangle_force', 'bending_force', 'external_force', 'velocity', 'position'):
            case[name] = rng.standard_normal(case[name].shape, dtype=np.float32)
        for name, upper in (('mass', 4.), ('damping', .8), ('dt', .2)):
            case[name] = rng.uniform(.07, upper, fixed.shape).astype(np.float32)
    if scene == 'paused':
        case['dt'].fill(0)
    if scene == 'cancel':
        for name in ('triangle_force', 'bending_force', 'external_force', 'velocity'):
            case[name].fill(0)
        case['triangle_force'][:, 0, 0] = [1, 2, 3]
        case['triangle_force'][:, 2, 1] = [2, -4, 5]
        case['bending_force'][:, 1, 0] = [-5, 3, -1]
        case['external_force'][:, 4] = [2, -1, -7]
    if scene == 'nonfinite':
        case['triangle_force'][-1, 0, 0] = [np.nan, np.inf, -np.inf]
        case['bending_force'][-1, 1, 1, 1] = np.nan
    case['mass'][:, 4] = 0
    case['target_velocity'][:, 4, 1] = -0.
    return case


def check(actual, expected, case, step):
    fixed = case['fixed']
    for result in (actual, expected):
        assert all(value.dtype == np.float32 for value in result)
    np.testing.assert_array_equal(np.isfinite(actual).all(axis=(0, 2, 3)), np.isfinite(expected).all(axis=(0, 2, 3)))
    scale = abs(case['external_force'].astype(np.float64)) + abs(case['velocity'] * case['damping'][..., None])
    for name, force in (('triangles', 'triangle_force'), ('hinges', 'bending_force')):
        np.add.at(scale, (slice(None), case[name]), abs(case[force]))
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape
        for flag in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(flag(got), flag(ref))
        if name in ('position', 'velocity'):
            mask = fixed | (case['dt'] == 0)
            np.testing.assert_array_equal(got[mask].view(np.uint32), ref[mask].view(np.uint32))
        if name == 'reaction':
            np.testing.assert_array_equal(got[~fixed].view(np.uint32), 0)
            np.testing.assert_array_equal(got[fixed], -actual.total_force[fixed])
            scale = np.where(fixed[..., None], scale, 0.)
        finite = np.isfinite(ref)
        error = np.zeros_like(ref, dtype=np.float64)
        error[finite] = abs(got[finite].astype(np.float64) - ref[finite])
        magnitude = step * (scale + 1) if name in ('total_force', 'reaction') else 1 + abs(ref.astype(np.float64))
        ratio = error / np.where(finite, magnitude, 1.) / (16 * np.finfo(np.float32).eps)
        env, node, axis = np.unravel_index(ratio.argmax(), ratio.shape)
        summary = (f'{name} step={step} env={env} node={node} axis={axis} '
                   f'ratio={ratio.max():.10g} max_abs={error.max():.10g}')
        assert ratio.max() <= 1, summary


def exercise(scene, case, run):
    reference = case.copy()
    for step in (1, 2):
        expected = numpy_ref(**reference)
        actual = run(case, step)
        check(actual, expected, reference, step)
        same_input = numpy_ref(**case) if step == 2 else expected
        np.testing.assert_array_equal(actual.reaction, same_input.reaction, strict=True)
        np.testing.assert_array_equal(actual.total_force, same_input.total_force, strict=True)
        unchanged = ~case['fixed'][..., None] & (same_input.total_force == 0)
        np.testing.assert_array_equal(actual.velocity[unchanged].view(np.uint32),
                                      same_input.velocity[unchanged].view(np.uint32))
        if step == 1:
            if scene == 'cancel':
                np.testing.assert_array_equal(actual.total_force, 0)
            case.update(position=actual.position, velocity=actual.velocity)
            case['fixed'][:, 1:3] = [False, True]
            case['target_position'][:, 4] += [1, -2, 3]
            case['target_velocity'][:, 4] = [-1, 0, 2]
            case['mass'][:, 0] *= 2
            case['triangle_force'].fill(0)
            case['bending_force'] *= -2
            case['external_force'] += [2, -1, 3]
            reference = dict(case, position=expected.position, velocity=expected.velocity)


@pytest.mark.simulator
@pytest.mark.parametrize('scene', SCENES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_two_frames(scene, nenv):
    from neuron_sim.cloth.core.cloth_node_step import kernel as cloth
    from tests.support.kernel_contract_checks import simulator_only

    def run(case, step):
        with simulator_only():
            return cloth.cloth_node_step(**case, G=2 if scene == 'strip' else 1)

    exercise(scene, frame(scene, nenv), run)


@pytest.mark.simulator
def test_default_support_velocity():
    from neuron_sim.cloth.core.cloth_node_step import kernel as cloth
    from tests.support.kernel_contract_checks import simulator_only

    case = _case(np.float32, 7)
    case.update(fixed=True, mass=0., dt=0.)
    del case['target_velocity']
    with simulator_only():
        result = cloth.cloth_node_step(**case)
    np.testing.assert_array_equal(result.velocity.view(np.uint32), 0)
    np.testing.assert_array_equal(result.position, case['target_position'])
    np.testing.assert_array_equal(result.reaction, -result.total_force)


@pytest.mark.simulator
@pytest.mark.parametrize('key', ['triangles', 'hinges'])
def test_bad_index(key):
    from neuron_sim.cloth.core.cloth_node_step import kernel as cloth

    case = _case(np.float32)
    case[key][0, -1] = 6
    with pytest.raises(IndexError):
        cloth.cloth_node_step(**case)


@pytest.mark.simulator
def test_kernel_zero_free_mass():
    from neuron_sim.cloth.core.cloth_node_step import kernel as cloth

    case = frame('fan', 1)
    case['mass'][0, 0] = 0
    with pytest.raises(ValueError, match='positive mass'):
        cloth.cloth_node_step(**case)


@pytest.mark.compiled
@pytest.mark.parametrize('scene', SCENES)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_frames(scene, nenv, tmp_path):
    from neuron_sim.cloth.core.cloth_node_step import kernel as cloth
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support import compiled

    inputs = frame(scene, nenv)
    nodes = inputs['position'].shape[1]
    program = cloth.build((nodes, inputs['triangles'], inputs['hinges']), G=2 if scene == 'strip' else 1)
    assert 0 < program.sbuf_peak <= CAPACITY
    batch = 128 * program.G

    def run(case, step):
        chunks = []
        data = SimpleNamespace(nenv=nenv, **case)
        for start, args in zip(range(0, nenv, batch), program.batches(data), strict=True):
            rows = np.arange(start, start + batch)
            rows[rows >= nenv] = 0
            for name, arg in zip(program.input_names, args, strict=True):
                np.testing.assert_array_equal(arg, case[name][rows].astype(np.float32).reshape(arg.shape), strict=True)
            folder = tmp_path / f'{step}-{start}'
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            for tile in outputs:
                assert tile.shape == (128, program.G, nodes, 3)
            chunks.append(outputs)
        return cloth.ClothNodeStep(*(np.concatenate(parts).reshape(-1, nodes, 3)[:nenv]
                                     for parts in zip(*chunks, strict=True)))

    exercise(scene, inputs, run)
