"""Closed-form and scalar checks for compliant distance substeps, then round prefixes and committed substeps
of the kernel compared on both NKI execution paths.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from tests.support import compiled
from tests.support import fixtures as testing


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _reference_case(dtype, nenv=1, edges=((0, 1),)):
    shape = (nenv, 4, 3)
    return dict(timestep=dtype(0.5), position=np.zeros(shape, dtype), velocity=np.zeros(shape, dtype),
                acceleration=np.zeros(shape, dtype), inv_mass=np.ones(shape[:2], dtype),
                valid=np.ones(shape[:2], bool), endpoints=np.array(edges, np.int32).reshape(-1, 2),
                rest_length=np.ones((nenv, len(edges)), dtype), compliance=np.zeros((nenv, len(edges)), dtype),
                constraint_valid=np.ones((nenv, len(edges)), bool), iterations=1, substeps=1)


def _scalar(timestep, position, velocity, acceleration, inv_mass, rest_length, compliance,
            endpoints, valid, constraint_valid, iterations, substeps):
    scalar = position.dtype.type
    step = scalar(timestep / scalar(substeps))
    predicted = np.zeros_like(position)
    final = np.zeros_like(position)
    recovered = np.zeros_like(position)
    multipliers = np.zeros_like(compliance)
    for env in range(len(position)):
        points = position[env].copy()
        speeds = velocity[env].copy()
        moving = [node for node in range(len(points)) if valid[env, node] and inv_mass[env, node] > 0]
        points[~valid[env]] = 0
        for _ in range(substeps):
            start = points.copy()
            for node in moving:
                for axis in range(3):
                    speeds[node, axis] += step * acceleration[env, node, axis]
                    points[node, axis] += step * speeds[node, axis]
            predicted[env] = points
            tension = [scalar(0)] * len(endpoints)
            for _ in range(iterations):
                for edge, (first, second) in enumerate(endpoints):
                    if not (constraint_valid[env, edge] and valid[env, first] and valid[env, second]):
                        continue
                    direction = [points[second, axis] - points[first, axis] for axis in range(3)]
                    distance = np.hypot(np.hypot(direction[0], direction[1]), direction[2])
                    total = inv_mass[env, first] + inv_mass[env, second]
                    if distance == 0 or total == 0:
                        continue
                    softness = compliance[env, edge] / (step * step)
                    stretch = distance - rest_length[env, edge]
                    pull = (stretch - softness * tension[edge]) / (total + softness)
                    tension[edge] += pull
                    for axis, component in enumerate(direction):
                        displacement = (component / distance) * pull
                        points[first, axis] += inv_mass[env, first] * displacement
                        points[second, axis] -= inv_mass[env, second] * displacement
            for node in moving:
                for axis in range(3):
                    speeds[node, axis] = (points[node, axis] - start[node, axis]) / step
        final[env] = points
        recovered[env, moving] = speeds[moving]
        multipliers[env] = [-value for value in tension]
    return predicted, final, recovered, multipliers


def _check(inputs):
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(all='raise'):
        expected = _scalar(**inputs)
        result = pbd_compliant_step(**inputs)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)
    return result


@pytest.mark.parametrize('dt', [0.125, 0.5, 1.0])
@pytest.mark.parametrize('weights,rest,softness', [((1, 3), 1, 0), ((1, 2), 1, 1), ((0, 1), 5, 1)])
@pytest.mark.parametrize('rounds', [1, 5])
def test_single_edge(dtype, dt, weights, rest, softness, rounds):
    inputs = _reference_case(dtype)
    inputs.update(timestep=dtype(dt), iterations=rounds)
    inputs['position'][0, 1, 0] = 3
    inputs['inv_mass'][0, :2] = weights
    inputs['rest_length'].fill(rest)
    inputs['compliance'].fill(softness * dt**2)
    result = pbd_compliant_step(**inputs)
    pull = (3 - rest) / (sum(weights) + softness)
    expected = inputs['position'].astype(np.float64)
    expected[0, :2, 0] += [weights[0] * pull, -weights[1] * pull]
    testing.assert_fields({'qpos': result.position, 'qvel': result.velocity},
                          {'qpos': expected, 'qvel': (expected - inputs['position']) / dt},
                          'integrate_euler', dtype=dtype)
    np.testing.assert_array_equal(result.predicted_position, inputs['position'], strict=True)
    np.testing.assert_array_equal(result.multiplier, np.array([[-pull]], dtype), strict=True)


def test_shared_node_immediate(dtype):
    inputs = _reference_case(dtype, edges=((0, 1), (1, 2)))
    inputs['position'][0, :, 0] = [0, 4, 6, 0]
    result = _check(inputs)
    np.testing.assert_array_equal(result.position[0, :, 0], [1.5, 3.75, 4.75, 0])
    np.testing.assert_array_equal(result.multiplier, [[-1.5, -1.25]])


def test_substep_reset(dtype):
    inputs = _reference_case(dtype)
    inputs.update(substeps=2, iterations=3)
    inputs['inv_mass'][0, 0] = 0
    inputs['position'][0, 1, 0] = 3
    inputs['compliance'].fill(0.0625)
    result = _check(inputs)
    np.testing.assert_array_equal(result.predicted_position[0, 1], [1, 0, 0])
    np.testing.assert_array_equal(result.position[0, 1], [1, 0, 0])
    np.testing.assert_array_equal(result.velocity[0, 1], [-4, 0, 0])
    np.testing.assert_array_equal(result.multiplier, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dt,steps,rounds', [(0.25, 1, 4), (0.75, 3, 2), (0.2, 4, 3), (1, 2, 0)])
def test_mixed_chain(dtype, nenv, dt, steps, rounds):
    inputs = _reference_case(dtype, nenv, ((0, 1), (1, 2), (2, 3)))
    inputs.update(timestep=dtype(dt), substeps=steps, iterations=rounds)
    rng = np.random.default_rng(12012)
    for key in ('position', 'velocity', 'acceleration'):
        inputs[key][:] = rng.uniform(-1, 1, inputs[key].shape)
    inputs['inv_mass'][:] = [0, 0.25, 2, 1]
    inputs['compliance'][:] = [0.125, 0, 0.03125]
    inputs['rest_length'][:] = rng.uniform(0.25, 1.25, (nenv, 3))
    inputs['compliance'][-1, 2] = 0.25
    _check(inputs)


def test_masked_and_degenerate(dtype):
    inputs = _reference_case(dtype, 7, ((0, 1), (2, 3), (3, 3)))
    inputs['position'][:, :, 0] = [0, 3, 5, 8]
    inputs['position'][0, 1] = 0
    inputs['position'][1, 1, 0] = np.finfo(dtype).eps
    inputs['inv_mass'][2, :2] = 0
    inputs['valid'][3, 1] = False
    inputs['position'][3, 1] = np.nan
    inputs['compliance'][3, 0] = np.nan
    inputs['constraint_valid'][4, 0] = False
    inputs['rest_length'][4, 0] = np.nan
    inputs['rest_length'][5, 0] = 0
    result = _check(inputs)
    np.testing.assert_array_equal(result.multiplier[[0, 2, 3, 4], 0], 0)
    np.testing.assert_array_equal(result.multiplier[:, 2], 0)
    assert result.multiplier[1, 0] > 0


def test_empty_free_motion(dtype):
    inputs = _reference_case(dtype, edges=())
    inputs.update(substeps=4, timestep=dtype(1))
    inputs['velocity'].fill(1)
    inputs['acceleration'].fill(2)
    result = _check(inputs)
    np.testing.assert_array_equal(result.position, 2.25)
    np.testing.assert_array_equal(result.velocity, 3)


@pytest.mark.parametrize('key,value', [('iterations', -1), ('iterations', True), ('substeps', 0),
                                       ('substeps', 1.5), ('timestep', np.inf), ('timestep', 0),
                                       ('compliance', -1), ('compliance', np.nan), ('rest_length', -1)])
def test_invalid_inputs(dtype, key, value):
    inputs = _reference_case(dtype)
    if isinstance(inputs[key], np.ndarray):
        inputs[key].fill(value)
    else:
        inputs[key] = value
    with pytest.raises(ValueError):
        pbd_compliant_step(**inputs)


def _kernel_case(name, nenv, iterations, substeps, timestep):
    rng = np.random.default_rng(112)
    pairs = np.array([[0, 1], [1, 2]], np.int32)
    if name == 'empty':
        pairs = pairs[:0]
    elif name in ('reset', 'degenerate', 'inactive', 'bad', 'single'):
        pairs = pairs[:1]
    elif name == 'reverse':
        pairs = pairs[::-1].copy()
    shape = (nenv, 3, 3)
    position, velocity, acceleration = (rng.uniform(-.5, .5, shape).astype('f') for _ in range(3))
    mass = np.full(shape[:2], 1., 'f')
    mass[:, 1] = .5
    valid = np.ones_like(mass, bool)
    rest = rng.uniform(.25, .75, (nenv, len(pairs))).astype('f')
    compliance = np.zeros_like(rest)
    enabled = np.ones_like(rest, bool)
    if len(pairs):
        compliance[:, 0] = rng.uniform(.01, .2, nenv)
    if name == 'switch':
        mass[::2, 0] = 0
        mass[1::2, 2] = 0
        mass[-1] = (1, 0, 2)
    elif name in ('reset', 'single', 'hand'):
        position.fill(0)
        velocity.fill(0)
        acceleration.fill(0)
        position[:, :, 0] = [0, 4, 6]
        mass.fill(1)
        rest.fill(1)
        compliance.fill(0)
        if name != 'hand':
            position[:, 1, 0] = 3
            mass[:, 0] = 0
            compliance.fill(.0625)
    elif name == 'degenerate':
        velocity.fill(0)
        acceleration.fill(0)
        position[::2, 1] = position[::2, 0]
        mass[1::2, :2] = 0
    elif name == 'inactive':
        enabled[::2] = False
        valid[1::2, 1] = False
        mass[1::2, 1] = np.nan
        position[1::2, 1] = np.inf
        acceleration[1::2, 1] = np.nan
        compliance.fill(np.nan)
        rest.fill(np.inf)
    elif name == 'mixed':
        enabled[::2, 0] = False
        valid[1::2, 2] = False
        position[1::2, 2] = np.nan
        rest[::2, 0] = np.inf
        compliance[1::2, 1] = np.nan
    elif name == 'bad':
        position[1, 0, 1] = np.nan
        position[3, 2, 2] = np.inf
        velocity[5, 2, 0] = -np.inf
        position[6, 0] = position[6, 1]
        position[6, 0, 0] = np.inf
        velocity[6] = acceleration[6] = 0
    return dict(timestep=np.float32(timestep), position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=mass, rest_length=rest, compliance=compliance, endpoints=pairs, valid=valid,
                constraint_valid=enabled, iterations=iterations, substeps=substeps)


def _compiled(inputs, tmp_path):
    from neuron_sim.pbd.core.pbd_compliant_step import kernel as device

    compile_trn2 = compiled.namespace()['compile_trn2']
    nenv, particles = inputs['valid'].shape
    pairs = inputs['endpoints']
    kernel = device.build(pairs, particles, inputs['iterations'], inputs['substeps'])
    data = SimpleNamespace(nenv=nenv, **inputs)
    data.timestep = np.full(nenv, inputs['timestep'], np.float32)
    if not len(pairs):
        data.rest_length = data.compliance = np.zeros((nenv, 1), np.float32)
        data.constraint_valid = np.zeros((nenv, 1), bool)
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert neff and Path(neff).stat().st_size > 0
        assert len(outputs) == 4
        for tile, tail in zip(outputs, [(particles, 3)] * 3 + [(max(1, len(pairs)), 1)], strict=True):
            assert tile.shape == (128, 1, *tail) and tile.dtype == np.float32
        batches.append(outputs)
    assert len(batches) == (nenv + 127) // 128
    result = [np.concatenate(parts)[:nenv, 0] for parts in zip(*batches, strict=True)]
    return device.CompliantStep(*result[:3], result[3][:, :len(pairs), 0])


def _compare(actual, expected, inputs, name):
    fixed = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    for field in expected._fields:
        got, target = getattr(actual, field), getattr(expected, field)
        assert got.shape == target.shape and got.dtype == target.dtype == np.float32
        if not target.size:
            continue
        stationary = target == 0 if field == 'multiplier' else fixed
        if name in ('inactive', 'degenerate', 'empty', 'zero'):
            np.testing.assert_array_equal(got, target, strict=True)
        np.testing.assert_array_equal(got[stationary], target[stationary], strict=True)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], target[~finite])
        reference = target[finite].astype(np.float64)
        ratio = np.zeros(target.shape, np.float64)
        ratio[finite] = np.abs(got[finite] - reference) / (np.abs(reference) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        message = f'{name} rounds={inputs["iterations"]} {field} ratio={ratio.max():.12g} index={index}'
        assert ratio.max() <= 16 * np.finfo(np.float32).eps, message


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,nenv,iterations,substeps,timestep', [
    ('prefix', 7, 1, 1, .5), ('prefix', 7, 2, 1, .5), ('prefix', 7, 3, 1, .5),
    ('reverse', 7, 2, 1, .5), ('hand', 1, 1, 1, .25), ('single', 1, 3, 1, .125),
    ('reset', 1, 2, 2, .5), ('commit', 7, 2, 3, 1.5), ('switch', 129, 2, 2, 1.),
    ('mixed', 129, 2, 2, .75), ('prefix', 7, 2, 1, .125),
    ('step', 7, 2, 1, .2), ('degenerate', 7, 2, 1, .25), ('inactive', 7, 2, 1, .5),
    ('bad', 7, 1, 1, .5), ('empty', 7, 2, 2, 1.), ('zero', 7, 0, 2, .5),
])
def test_step(level, name, nenv, iterations, substeps, timestep, tmp_path, monkeypatch):
    from neuron_sim.pbd.core.pbd_compliant_step import kernel as device

    inputs = _kernel_case(name, nenv, iterations, substeps, timestep)
    snapshots = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
    with np.errstate(invalid='ignore'):
        expected = pbd_compliant_step(**inputs)
        if level == 'level1':
            actual = device.pbd_compliant_step(**inputs)
        else:
            monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            actual = _compiled(inputs, tmp_path)
    for key, snapshot in snapshots.items():
        np.testing.assert_array_equal(inputs[key], snapshot, strict=True)
    _compare(actual, expected, inputs, name)
    if name == 'hand':
        np.testing.assert_array_equal(actual.position[0, :, 0], [1.5, 3.75, 4.75])
        np.testing.assert_array_equal(actual.multiplier[0], [-1.5, -1.25])
