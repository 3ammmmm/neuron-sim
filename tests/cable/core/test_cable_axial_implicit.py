"""Closed forms and a free-node, Cartesian backward Euler reference.

Exercise identical implicit axial frames in NKI and the trn2 compiler simulator.
"""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_axial_implicit.reference import run
from neuron_sim.cable.core.cable_axial_implicit.reference import run as reference
from tests.support import compiled

CASES = ('propagation', 'stiffness', 'slack', 'release', 'moving', 'collapsed', 'disabled', 'zero_dt',
         'continuous', 'tail', 'reordered', 'isolated', 'single')


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(name, actual, expected, scale=None, rounds=1):
    reference = np.asarray(expected, dtype=np.float64)
    assert actual.shape == reference.shape
    if scale is None:
        scale = abs(reference)
    bound = 16 * float(np.finfo(actual.dtype).eps) * rounds * (1 + scale)
    ratio = abs(actual.astype(np.float64) - reference) / bound
    worst = np.unravel_index(ratio.argmax(), ratio.shape)
    assert ratio[worst] <= 1, (name, worst, actual[worst], reference[worst], ratio[worst])


@pytest.mark.parametrize('weights', [[1, 0.5], [0, 2], [0.25, 0], [0, 0]])
def test_damping(dtype, weights):
    position = np.array([[[0, 0, 0], [2, 0, 0]]], dtype=dtype)
    velocity = np.array([[[-1, 2, 0], [3, 0, 1]]], dtype=dtype)
    result = run(position, velocity, weights, [[0, 1]], 1, 0, 8, 0, 0.25, iterations=1)
    tension = 32 / (1 + 2 * sum(weights))
    force = np.array([[[tension, 0, 0], [-tension, 0, 0]]])
    weight = np.array(weights)[:, None]
    updated = velocity + 0.25 * weight * force
    check('tension', result.tension, [[tension]])
    check('node_force', result.node_force, force)
    check('reaction', result.reaction, np.where(weight == 0, -force, 0))
    check('velocity', result.velocity, updated)
    check('position', result.position, position + np.where(weight == 0, 0, 0.25 * updated))
    np.testing.assert_array_equal(result.velocity[..., 1:], velocity[..., 1:])


def dense(position, velocity, weight, edges, rest, spring, damper, external, step, rounds, fixed, moving, unilateral):
    """Solve directly for free Cartesian velocities, without a segment mobility matrix."""
    supported = fixed | moving | (weight == 0)
    free = ~supported
    mass = np.repeat(1 / weight[free], 3)
    momentum = mass * velocity[free].ravel() + step * external[free].ravel()
    trial = position
    for _ in range(rounds):
        rows = np.zeros((len(edges), *position.shape))
        for index, (start, end) in enumerate(edges):
            delta = trial[end] - trial[start]
            length = np.linalg.norm(delta)
            if length and (not unilateral[index] or length >= rest[index]):
                rows[index, end] = delta / length
                rows[index, start] = -delta / length
        eligible = unilateral & rows.any(axis=(1, 2))
        for subset in product([True, False], repeat=int(eligible.sum())):
            enabled = rows.any(axis=(1, 2))
            enabled[eligible] = subset
            matrix = np.diag(mass)
            rhs = momentum.copy()
            for index, row in enumerate(rows):
                if not enabled[index]:
                    continue
                axis = row[free].ravel()
                offset = np.sum(row * position) - rest[index] + step * np.sum(row[moving] * velocity[moving])
                speed = np.sum(row[supported] * velocity[supported])
                matrix += step * (step * spring[index] + damper[index]) * np.outer(axis, axis)
                rhs -= step * (spring[index] * offset + damper[index] * speed) * axis
            updated = velocity.copy()
            updated[free] = np.linalg.solve(matrix, rhs).reshape(-1, 3)
            trial = position.copy()
            trial[free | moving] += step * updated[free | moving]
            elastic = spring * (np.sum(rows * trial, axis=(1, 2)) - rest)
            elastic[~rows.any(axis=(1, 2))] = 0
            viscous = damper * np.sum(rows * updated, axis=(1, 2))
            tension = elastic + viscous
            if np.all((tension[eligible] > 0) == enabled[eligible]):
                tension[~enabled] = 0
                break
        else:
            raise AssertionError('no consistent unilateral subset')
    loads = -tension[:, None, None] * rows
    total = external + loads.sum(axis=0)
    reaction = np.where(supported[:, None], -total, 0)
    return tension, total, reaction, trial, updated, abs(elastic) + abs(viscous), abs(external) + abs(loads).sum(axis=0)


@pytest.mark.parametrize('count,rounds', [(1, 1), (7, 2), (129, 1), (129, 4)])
def test_oblique_chain(dtype, count, rounds):
    rng = np.random.default_rng(3709)
    edges = np.array([[3, 2], [0, 1], [1, 2]])
    base = [[0, 0, 0], [1, 0.5, 0], [1.75, 1, 0.5], [2.25, 0.25, 1]]
    position = (base + rng.uniform(-0.125, 0.125, (count, 4, 3))).astype(dtype)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    external = rng.uniform(-2, 2, position.shape).astype(dtype)
    weight = rng.uniform(0.25, 2, (count, 4)).astype(dtype)
    weight[2::5, 0] = 0
    fixed = np.zeros_like(weight, dtype=bool)
    fixed[1::3, 0] = True
    fixed[1::4, 3] = True
    moving = np.zeros_like(fixed)
    moving[2::4, 3] = True
    unilateral = np.zeros((count, 3), dtype=bool)
    unilateral[2::3] = True
    rest = rng.uniform(0.6, 1.3, (count, 3)).astype(dtype)
    spring = rng.uniform(1, 6, rest.shape).astype(dtype)
    damper = rng.uniform(0.25, 3, rest.shape).astype(dtype)
    step = rng.uniform(0.05, 0.2, (count, 1)).astype(dtype)
    inputs = (position, velocity, weight, edges, rest, spring, damper, external, step)
    saved = [value.copy() for value in inputs]
    result = run(*inputs, rounds, unilateral, fixed, moving)
    for value, original in zip(inputs, saved, strict=True):
        np.testing.assert_array_equal(value, original)
    references = [dense(position[env].astype(float), velocity[env].astype(float), weight[env].astype(float), edges,
                        rest[env].astype(float), spring[env].astype(float), damper[env].astype(float),
                        external[env].astype(float), float(step[env, 0]), rounds, fixed[env], moving[env],
                        unilateral[env]) for env in range(count)]
    expected = [np.stack(field) for field in zip(*references, strict=True)]
    supported = (weight == 0) | fixed | moving
    scales = [expected[5], expected[6], np.where(supported[..., None], expected[6], 0)]
    for index, (name, actual) in enumerate(zip(result._fields, result, strict=True)):
        assert actual.dtype == dtype
        if index < 3:
            check(name, actual, expected[index], scales[index], rounds)
        else:
            check(name, actual, expected[index])
    np.testing.assert_array_equal(result.position[supported & ~moving], position[supported & ~moving])
    np.testing.assert_array_equal(result.velocity[supported], velocity[supported])
    np.testing.assert_array_equal(result.reaction, np.where(supported[..., None], -result.node_force, 0))
    np.testing.assert_array_equal(result.tension[expected[0] == 0], 0)
    assert np.all(result.tension[unilateral] >= 0)
    mass = np.divide(1., weight.astype(float), where=~supported, out=np.zeros(weight.shape))
    change = ((result.velocity.astype(float) - velocity) * mass[..., None]).sum(axis=1)
    impulse = step * (external.astype(float) + expected[2]).sum(axis=1)
    terms = mass[..., None] * (abs(expected[4]) + abs(velocity.astype(float)))
    check('momentum', change.astype(dtype), impulse, terms.sum(axis=1), rounds)


def test_three_segments(dtype):
    position = np.zeros((1, 4, 3), dtype=dtype)
    position[0, :, 0] = [0, 1, 2, 3]
    velocity = np.zeros_like(position)
    velocity[0, 3, 0] = 1
    result = run(position, velocity, 1, [[0, 1], [1, 2], [2, 3]], 1, 2, 1, 0, 0.5, iterations=1)
    check('velocity', result.velocity[0, :, 0], np.array([1, 2, 5, 13]) / 21)
    check('tension', result.tension[0], np.array([2, 6, 16]) / 21)
    assert result.velocity[0, 0, 0] > 0


def test_slack_taut_release(dtype):
    position = np.array([[[0, 0, 0], [0.75, 0, 0]]], dtype=dtype)
    velocity = np.array([[[0, 0, 0], [2, 0, 0]]], dtype=dtype)
    args = (1, [[0, 1]], 1, 4, 1, 0, 0.25)
    masks = dict(tension_only=True, fixed=[True, False])
    first = run(position, velocity, *args, iterations=1, **masks)
    np.testing.assert_array_equal(first.tension, 0)
    np.testing.assert_array_equal(first.position[0, 1], [1.25, 0, 0])
    taut = run(position, velocity, *args, iterations=2, **masks)
    check('tension', taut.tension, [[2]])
    check('position', taut.position[0, 1], [1.125, 0, 0])
    released = run(taut.position, -taut.velocity, *args, **masks)
    np.testing.assert_array_equal(released.tension, 0)
    np.testing.assert_array_equal(released.velocity, -taut.velocity)
    np.testing.assert_array_equal(released.reaction, 0)


def test_release_recouples_neighbor(dtype):
    position = np.array([[[0, 0, 0], [4, 0, 0], [8, 0, 0]]], dtype=dtype)
    velocity = np.array([[[0, 0, 0], [1, 0, 0], [-3, 0, 0]]], dtype=dtype)
    result = run(position, velocity, 1, [[0, 1], [1, 2]], 1, 0, 1, 0, 1, 1, tension_only=True)
    check('tension', result.tension, [[1 / 3, 0]])
    check('velocity', result.velocity[0, :, 0], [1 / 3, 2 / 3, -3])
    np.testing.assert_array_equal(result.node_force[0, 2], 0)


def test_prescribed_supports(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0]]], dtype=dtype)
    velocity = np.array([[[0, 0, 0], [1, 0, 0]]], dtype=dtype)
    result = run(position, velocity, 1, [[0, 1]], 1, 4, 3, [0, 2, 0], 0.25,
                 fixed=[True, False], moving=[False, True])
    np.testing.assert_array_equal(result.velocity, velocity)
    np.testing.assert_array_equal(result.position, position + 0.25 * velocity)
    np.testing.assert_array_equal(result.tension, [[8]])
    np.testing.assert_array_equal(result.reaction, [[[-8, -2, 0], [8, -2, 0]]])


def test_collapsed_reopens(dtype):
    position = np.zeros((1, 2, 3), dtype=dtype)
    velocity = np.array([[[0, 0, 0], [0, 2, 0]]], dtype=dtype)
    args = (position, velocity, [0, 1], [[0, 1]], 0.5, 2, 1, 0, 0.5)
    first = run(*args, iterations=1)
    np.testing.assert_array_equal(first.node_force, 0)
    np.testing.assert_array_equal(first.velocity, velocity)
    second = run(*args, iterations=2)
    check('tension', second.tension, [[1.5]])
    check('velocity', second.velocity[0, 1], [0, 1.25, 0])


def test_zero_step_and_inert_material(dtype):
    position = np.array([[[0, 0, 0], [2, 0, 0]]] * 2, dtype=dtype)
    velocity = np.ones_like(position)
    result = run(position, velocity, 1, [[0, 1]], 1, [[2], [0]], 0, 0, [[0], [0.5]])
    np.testing.assert_array_equal(result.tension, [[2], [0]])
    np.testing.assert_array_equal(result.position[0], position[0])
    np.testing.assert_array_equal(result.position[1], position[1] + 0.5)
    np.testing.assert_array_equal(result.velocity, velocity)


def _frame(case):
    count = 129 if case == 'tail' else (1 if case in ('release', 'continuous') else 7)
    rng = np.random.default_rng(137)
    position = np.array([[0, 0, 0], [1, .5, 0], [1.75, 1, .5], [2.25, .25, 1]], np.float32)
    position = position + rng.uniform(-.125, .125, (count, 4, 3)).astype(np.float32)
    velocity = rng.uniform(-1, 1, position.shape).astype(np.float32)
    weight = rng.uniform(.25, 2, position.shape[:2]).astype(np.float32)
    fixed = np.zeros_like(weight, bool)
    moving = fixed.copy()
    fixed[::2, 0] = True
    weight[1::3, 3] = 0
    moving[2::4, 3] = True
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    rest = rng.uniform(.6, 1.3, (count, 3)).astype(np.float32)
    spring = rng.uniform(1, 6, rest.shape).astype(np.float32)
    damping = rng.uniform(.25, 3, rest.shape).astype(np.float32)
    external = rng.uniform(-2, 2, position.shape).astype(np.float32)
    dt = rng.uniform(.05, .2, (count, 1)).astype(np.float32)
    unilateral = np.zeros_like(rest, bool)
    unilateral[2::3] = True
    rounds = 3
    if case in ('propagation', 'release', 'slack'):
        position.fill(0)
        position[:, :, 0] = np.arange(4)
        velocity.fill(0)
        external.fill(0)
        weight.fill(1)
        fixed.fill(False)
        moving.fill(False)
        rest.fill(1)
        spring.fill(2)
        damping.fill(1)
        unilateral.fill(False)
        dt.fill(.5)
        rounds = 1
        if case == 'propagation':
            velocity[1:, 3, 0] = np.arange(1, count)
        elif case == 'release':
            position *= 4
            velocity[:, :, 0] = [0, 1, -3, -3]
            spring.fill(0)
            damping[:, 2] = 0
            dt.fill(1)
            unilateral.fill(True)
        else:
            rest[:, 0] = 1.25
            velocity[1:, 1, 0] = 1
            spring[:, 1:] = damping[:, 1:] = 0
            unilateral.fill(True)
            rounds = 2
    elif case == 'stiffness':
        spring *= [0, .5, 4]
    elif case == 'moving':
        fixed[:, 0] = moving[:, 3] = True
    elif case == 'collapsed':
        position[:, 2] = position[:, 1]
        rounds = 1
    elif case == 'disabled':
        spring[:, 1] = damping[:, 1] = 0
    elif case == 'zero_dt':
        dt.fill(0)
    elif case == 'reordered':
        edges = edges[[1, 0, 2]].copy()
        edges[1] = edges[1, ::-1]
        rounds = 4
    elif case in ('isolated', 'single'):
        edges = edges[:int(case == 'single')]
        unilateral = unilateral[:, :len(edges)]
        rest, spring, damping = .8, 4., 1.
    return dict(position=position, velocity=velocity, inv_mass=weight, edges=edges, rest_length=rest,
                stiffness=spring, damping=damping, external_force=external, dt=dt, iterations=rounds,
                tension_only=unilateral, fixed=fixed, moving=moving)


def _compiled(frame, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.core.cable_axial_implicit import kernel as cable

    compile_trn2 = compiled.namespace()['compile_trn2']
    kernel, data = cable.prepare(**frame)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    chunks = []
    for batch, args in enumerate(kernel.batches(data)):
        work = folder / str(batch)
        work.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(work), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        artifact, = (work / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        # The allocator dump must parse and name an engine for every instruction.
        Counter(ins['engine'] for func in json.loads(artifact.read_text())['functions']
                for block in func['blocks'] for ins in block['instructions'])
        assert len(outputs) == len(kernel.output_names)
        if not len(frame['edges']):
            outputs = (np.empty((128, 1, 0, 1), np.float32), *outputs)
        for index, output in enumerate(outputs):
            shape = (len(frame['edges']), 1) if index == 0 else frame['position'].shape[1:]
            assert output.shape == (128, 1, *shape) and output.dtype == np.float32
        chunks.append((outputs[0][:, 0, :, 0], *(output[:, 0] for output in outputs[1:])))
    return cable.CableAxialImplicit(*(np.concatenate(parts)[:data.nenv] for parts in zip(*chunks, strict=True)))


def _scales(frame, expected):
    start, end = frame['edges'].T
    trial = frame['position']
    if frame['iterations'] > 1:
        trial = reference(**(frame | {'iterations': frame['iterations'] - 1})).position
    delta = trial[:, end] - trial[:, start]
    length = np.hypot.reduce(delta, axis=-1, keepdims=True)
    tangent = np.divide(delta, length, out=np.zeros_like(delta), where=length > 0)
    extension = ((expected.position[:, end] - expected.position[:, start]) * tangent).sum(-1) - frame['rest_length']
    rate = ((expected.velocity[:, end] - expected.velocity[:, start]) * tangent).sum(-1)
    tension = abs(frame['stiffness'] * extension) + abs(frame['damping'] * rate)
    force = abs(frame['external_force'].astype(float))
    for edge, pair in enumerate(frame['edges']):
        for node in pair:
            force[:, node] += abs(tangent[:, edge] * expected.tension[:, edge, None])
    return tension, force, force


def _check(frame, actual, expected, step):
    support = frame['fixed'] | frame['moving'] | (frame['inv_mass'] == 0)
    frozen = support & ~frame['moving'] | (frame['dt'] == 0)
    prescribed = support | (frame['dt'] == 0)
    for name, mask in (('position', frozen), ('velocity', prescribed)):
        np.testing.assert_array_equal(getattr(actual, name)[mask].view('u4'), frame[name][mask].view('u4'))
    inactive = expected.tension == 0
    np.testing.assert_array_equal(actual.tension[inactive].view('u4'), expected.tension[inactive].view('u4'))
    np.testing.assert_array_equal(actual.reaction[~support].view('u4'), 0)
    np.testing.assert_array_equal(actual.reaction, np.where(support[..., None], -actual.node_force, 0))
    assert (actual.tension[frame['tension_only']] >= 0).all()
    scales = _scales(frame, expected)
    for index, name in enumerate(expected._fields):
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        assert np.isfinite(value).all() and np.isfinite(target).all()
        if not target.size:
            continue
        scale = scales[index] if index < 3 else abs(target)
        rounds = frame['iterations'] * step if index < 3 else 1
        bound = 16 * float(np.finfo(np.float32).eps) * rounds * (1 + scale.astype(float))
        ratio = abs(value.astype(float) - target) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, value[worst], target[worst], ratio[worst])


def _exercise(case, launch):
    frame = _frame(case)
    baseline = frame.copy()
    for step in range(1, 4 if case == 'continuous' else 2):
        saved = {name: value.copy() for name, value in frame.items() if isinstance(value, np.ndarray)}
        expected = reference(**baseline)
        actual = launch(frame, step)
        for name, value in saved.items():
            np.testing.assert_array_equal(value, frame[name])
        _check(baseline, actual, expected, step)
        if case == 'propagation':
            np.testing.assert_array_equal(actual.tension[0], 0)
            np.testing.assert_allclose(actual.tension[1], np.array([2, 6, 16]) / 21,
                                       atol=16 * np.finfo(np.float32).eps, rtol=0)
            assert (actual.velocity[1:, 0, 0] > 0).all()
        elif case == 'release':
            assert actual.tension[0, 0] > 0 and actual.tension[0, 1] == 0
        elif case == 'slack':
            assert actual.tension[0, 0] == 0 and (actual.tension[1:, 0] > 0).all()
        elif case in ('collapsed', 'disabled'):
            np.testing.assert_array_equal(actual.tension[:, 1], 0)
        frame = frame | dict(position=actual.position, velocity=actual.velocity)
        baseline = baseline | dict(position=expected.position, velocity=expected.velocity)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case):
    from neuron_sim.cable.core.cable_axial_implicit import kernel as cable

    _exercise(case, lambda frame, step: cable.run(**frame))


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path):
    _exercise(case, lambda frame, step: _compiled(frame, tmp_path / str(step)))
