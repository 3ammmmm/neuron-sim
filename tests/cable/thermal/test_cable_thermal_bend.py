"""Section fibre solutions and independent couple-to-force balance checks.

Independent material histories through both NKI execution paths.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.thermal.cable_thermal_bend import reference as numpy_ref
from neuron_sim.cable.thermal.cable_thermal_bend.reference import run
from tests.support import compiled

REFERENCE_EDGES = np.array([[0, 1], [1, 2]])
BEAM = np.array([[-2, 0, 0], [0, 0, 0], [4, 0, 0]])
FRAME = np.eye(3)[1:]
CASES = ('uniform', 'reversal', 'rotation', 'anisotropic', 'cooling', 'inactive', 'batch129')
KERNEL_EDGES = np.array([[2, 3], [0, 1], [1, 2]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = (16 if dtype == np.float32 else 128) * float(np.finfo(dtype).eps) * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, ratio


@pytest.mark.parametrize('rise', [-40, 0, 60])
def test_uniform_temperature(dtype, rise):
    result = run(BEAM[None].astype(dtype), REFERENCE_EDGES, FRAME, [2, 5], 3, 0.001, [0, 0, 0], rise, fixed=True)
    check(result.thermal_strain, np.full((1, 3), float(dtype(0.001)) * rise), dtype)
    for field in result[1:-1]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('rotated', [False, True])
def test_beam_section_rotation(dtype, sign, rotated):
    frame = [[0, 0, 3], [0, -2, 0]] if rotated else FRAME
    result = run(BEAM[None].astype(dtype), REFERENCE_EDGES, frame, [2, 5], 3, 0.125,
                 sign * np.array([17, 4, -2]), 20, fixed=[True, False, True])
    gradient = np.array([-2, -4] if rotated else [4, -2]) * sign
    check(result.gradient, np.tile(gradient, (1, 3, 1)), dtype)
    check(result.reference_curvature, np.tile(-gradient / 8, (1, 3, 1)), dtype)
    principal = np.array([-0.5, -2.5] if rotated else [1, -1.25]) * sign
    check(result.moment, [[[0, 0], principal, [0, 0]]], dtype)
    check(result.energy, [[0, 1.5 * (1.375 if rotated else 0.8125), 0]], dtype)
    load = np.array([0, 2.5, -0.5] if rotated else [0, 1, -1.25]) * sign
    torque = np.array([0, -load[2], load[1]])
    check(result.node_force, [[-load / 2, 0.75 * load, -load / 4]], dtype)
    check(result.node_moment, [[torque, np.zeros(3), -torque]], dtype)
    check(result.reaction_moment, [[-torque, np.zeros(3), torque]], dtype)
    np.testing.assert_array_equal(result.frame_moment, 0)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, False]])


@pytest.mark.parametrize('alpha, slope', [(0.1, -6), (0.125, -4.8)])
def test_free_natural_curve(dtype, alpha, slope):
    position = np.array([[[-4, 3, 0], [0, 0, 0], [4, 3, 0]]], dtype=dtype)
    result = run(position, REFERENCE_EDGES, FRAME, [3, 8], 2, alpha, [0, slope, 0], fixed=True)
    check(result.curvature, [[[0, 0], [0.6, 0], [0, 0]]], dtype)
    natural = -float(dtype(alpha)) * float(dtype(slope))
    check(result.reference_curvature[:, 1], [[natural, 0]], dtype)
    moment = 3 * (0.6 - natural)
    check(result.moment[:, 1], [[moment, 0]], dtype)
    load = np.array([0.096, 0.128, 0]) * moment
    check(result.node_force, [[-load, [0, 0.256 * moment, 0], load * [1, -1, 1]]], dtype)
    if alpha == 0.125:
        np.testing.assert_array_equal(result.curvature[:, 1], result.reference_curvature[:, 1])
        for field in result[6:-1]:
            np.testing.assert_array_equal(field, 0)


def test_cooling_history(dtype):
    previous = None
    last = 0
    for level in (8, 8, 5, 2, 0, -1, 0):
        result = run(BEAM[None].astype(dtype), REFERENCE_EDGES, FRAME, [2, 4], 2, 1 / 32,
                     [0, level, -2 * level], level * 4, [0.25, -0.125], previous)
        reference = [0.25 - level / 32, -0.125 + level / 16]
        change = [(last - level) / 32, (level - last) / 16]
        check(result.reference_curvature, np.tile(reference, (1, 3, 1)), dtype)
        check(result.reference_change, np.tile(change, (1, 3, 1)), dtype)
        check(result.moment[:, 1], [[-2 * reference[0], -4 * reference[1]]], dtype)
        if previous is not None:
            np.testing.assert_array_equal(previous, np.tile([0.25 - last / 32, -0.125 + last / 16], (1, 3, 1)))
        previous = result.reference_curvature
        last = level


@pytest.mark.parametrize('fault', ['fold', 'short', 'axes'])
def test_inactive_section(dtype, fault):
    position = BEAM[None].astype(dtype)
    frame = FRAME.copy()
    if fault == 'axes':
        frame[1] = -frame[0]
    else:
        position[:, 2] = position[:, 0 if fault == 'fold' else 1]
    result = run(position, REFERENCE_EDGES, frame, 4, 1, 0.25, [0, 2, 1], fixed=True)
    assert not result.hinge_valid.any()
    np.testing.assert_array_equal(result.reference_curvature[..., 0], -0.5)
    for field in result[5:-1]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_chain(dtype, nenv):
    rng = np.random.default_rng(49049)
    rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 3, 3)))
    position = (np.array([[0, 0, 0], [1, 0.5, 0], [2, 0, 0], [3, 0.5, 0]]) @ rotation).astype(dtype)
    angle = rng.uniform(-np.pi, np.pi, (nenv, 4, 1))
    cosine, sine = np.cos(angle), np.sin(angle)
    first, second = rotation[:, 1:2], rotation[:, 2:3]
    frame = np.stack((cosine * first + sine * second, cosine * second - sine * first), axis=2).astype(dtype)
    gradient = rng.uniform(-3, 3, position.shape).astype(dtype)
    stiffness = rng.uniform(0.1, 1.5, (nenv, 4, 2)).astype(dtype)
    length = rng.uniform(1, 2, (nenv, 4)).astype(dtype)
    alpha = rng.uniform(0.01, 0.1, length.shape).astype(dtype)
    cold = rng.uniform(-0.2, 0.2, stiffness.shape).astype(dtype)
    fixed = rng.random(length.shape) < 0.5
    result = run(position, [[2, 3], [0, 1], [1, 2]], frame, stiffness, length, alpha, gradient,
                 rest_curvature=cold, fixed=fixed)
    np.testing.assert_array_equal(result.hinge_valid, np.tile([False, True, True, False], (nenv, 1)))
    expected = {name: np.zeros_like(value, dtype=float) for name, value in result._asdict().items()
                if name != 'hinge_valid'}
    force_scale = np.zeros_like(position, dtype=float)
    torque_scale = np.zeros_like(force_scale)
    for env in range(nenv):
        points = position[env].astype(float)
        for node in range(4):
            slot = env, node
            axes = frame[slot].astype(float)
            axes /= np.linalg.norm(axes, axis=1)[:, None]
            slope = axes @ gradient[slot].astype(float)
            thermal = -float(alpha[slot]) * slope
            natural = cold[slot].astype(float) + thermal
            expected['gradient'][slot] = slope
            expected['thermal_curvature'][slot] = expected['reference_change'][slot] = thermal
            expected['reference_curvature'][slot] = natural
            if node in (0, 3):
                continue
            arms = points[[node - 1, node + 1]] - points[node]
            directions = arms / np.linalg.norm(arms, axis=1)[:, None]
            span = float(length[slot])
            curvature = (axes @ directions.T).sum(axis=1) / span
            moment = stiffness[slot].astype(float) * (curvature - natural)
            expected['curvature'][slot] = curvature
            expected['moment'][slot] = moment
            expected['energy'][slot] = span * moment.dot(curvature - natural) / 2
            for side, target in enumerate((node - 1, node + 1)):
                couple = np.cross(moment @ axes, directions[side])
                arm = arms[side]
                force = np.cross(couple, arm) / arm.dot(arm)
                expected['frame_moment'][slot] -= couple
                for index, sign in ((target, 1), (node, -1)):
                    expected['node_force'][env, index] += sign * force
                    expected['node_moment'][env, index] += sign * couple
                    force_scale[env, index] += abs(force)
                    torque_scale[env, index] += abs(couple)
    expected['reaction_moment'][fixed] = -expected['node_moment'][fixed]
    scales = dict(node_force=force_scale, node_moment=torque_scale, reaction_moment=torque_scale * fixed[..., None])
    for name, value in expected.items():
        check(getattr(result, name), value, dtype, scales.get(name))
    np.testing.assert_array_equal(result.reaction_moment[~fixed], 0)
    zero = np.zeros((nenv, 3))
    check(result.node_force.sum(axis=1), zero, dtype, abs(expected['node_force']).sum(axis=1))
    check(result.node_moment.sum(axis=1), zero, dtype, abs(expected['node_moment']).sum(axis=1))
    torque = np.cross(position, result.node_force) + result.frame_moment
    scale = abs(np.cross(position.astype(float), expected['node_force'])) + abs(expected['frame_moment'])
    check(torque.sum(axis=1), zero, dtype, scale.sum(axis=1))


def _frames(case):
    nenv = 129 if case == 'batch129' else 7 if case in ('inactive', 'anisotropic') else 1
    position = np.zeros((nenv, 4, 3), np.float32)
    position[..., 0] = [0, 1, 2, 3]
    frame = np.broadcast_to(np.eye(3, dtype=np.float32)[1:], (nenv, 4, 2, 3)).copy()
    settings = dict(position=position, frame=frame, stiffness=[2, 5], reference_length=2,
                    expansion=0.125, fixed=[True, False, True, True])
    if case in ('batch129', 'anisotropic'):
        rng = np.random.default_rng(149049)
        rotation, _ = np.linalg.qr(rng.normal(size=(nenv, 3, 3)))
        position[..., 1] = [0, 0.5, 0, 0.5]
        position[:] = position @ rotation
        angle = rng.uniform(-np.pi, np.pi, (nenv, 4, 1))
        first, second = rotation[:, 1:2], rotation[:, 2:3]
        frame[:, :, 0] = np.cos(angle) * first + np.sin(angle) * second
        frame[:, :, 1] = np.cos(angle) * second - np.sin(angle) * first
        settings.update(stiffness=rng.uniform(0.1, 1.5, (nenv, 4, 2)).astype('f'),
                        reference_length=rng.uniform(1, 2, (nenv, 4)).astype('f'),
                        expansion=rng.uniform(0.01, 0.1, (nenv, 4)).astype('f'),
                        rest_curvature=rng.uniform(-0.2, 0.2, (nenv, 4, 2)).astype('f'),
                        fixed=rng.random((nenv, 4)) < 0.5,
                        temperature_gradient=rng.uniform(-3, 3, position.shape).astype('f'),
                        temperature_change=rng.uniform(-20, 40, (nenv, 4)).astype('f'))
        yield settings
        return
    if case == 'inactive':
        position[0, 2] = position[0, 1]
        position[1, 2] = position[1, 0]
        frame[2, 1, 1] = -frame[2, 1, 0]
        frame[3, 2, 0] = 0
    if case == 'cooling':
        settings.update(rest_curvature=[0.25, -0.125], expansion=1 / 32)
    levels = {'uniform': (0,), 'reversal': (4, -4), 'rotation': (4, 4), 'cooling': (8, 5, 0)}
    for step, level in enumerate(levels.get(case, (4,))):
        if case == 'rotation' and step:
            frame[:] = [[0, 0, 3], [0, -2, 0]]
        yield dict(settings, temperature_gradient=[0, level, -level / 2],
                   temperature_change=60 if case == 'uniform' else 4 * level)


def _compare(actual, expected, fixed):
    assert actual._fields == expected._fields
    for name, value, target in zip(actual._fields, actual, expected, strict=True):
        assert value.dtype == target.dtype and value.shape == target.shape
        if name == 'hinge_valid':
            np.testing.assert_array_equal(value, target)
            continue
        assert np.isfinite(value).all() and np.isfinite(target).all()
        reference = target.astype(np.float64)
        bound = 16 * float(np.finfo(np.float32).eps) * (np.abs(reference) + 1)
        ratio = np.max(np.abs(value - reference) / bound)
        assert ratio <= 1, (name, ratio)
    for field in (actual.curvature, actual.moment, actual.energy, actual.frame_moment):
        np.testing.assert_array_equal(field[~expected.hinge_valid], 0)
    np.testing.assert_array_equal(actual.reaction_moment[~np.broadcast_to(fixed, expected.energy.shape)], 0)


def _history(case, execute):
    previous = expected_previous = None
    for inputs in _frames(case):
        expected = numpy_ref.run(edges=KERNEL_EDGES, previous_reference=expected_previous, **inputs)
        actual = execute(previous_reference=previous, **inputs)
        _compare(actual, expected, inputs['fixed'])
        if case == 'uniform':
            for field in actual[1:-1]:
                np.testing.assert_array_equal(field, 0)
        previous, expected_previous = actual.reference_curvature, expected.reference_curvature


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_nki(case, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.thermal.cable_thermal_bend import kernel as bend

    simulate = _conv.Kernel.simulate_batch
    launches = []

    def observed(kernel, *args):
        launches.append(kernel.segment)
        return simulate(kernel, *args)

    def execute(**inputs):
        launches.clear()
        with monkeypatch.context() as guard:
            guard.setattr(_conv.Kernel, 'simulate_batch', observed)
            guard.setattr(numpy_ref, 'run', lambda **kwargs: pytest.fail('unexpected reference fallback'))
            result = bend.run(edges=KERNEL_EDGES, **inputs)
        assert launches == ['cable_thermal_bend'] * ((len(inputs['position']) + 127) // 128)
        return result

    _history(case, execute)


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_trn2(case, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cable.thermal.cable_thermal_bend import kernel as bend

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()
    kernel = bend.build(4, KERNEL_EDGES)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    launches = count()

    def execute(**inputs):
        data = bend.prepare(**inputs)
        batches = []
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert compiler.instruction_counts(folder)['TENSOR_TENSOR'] > 0
            assert outputs[-1].dtype == np.int32 and np.isin(outputs[-1], [0, 1]).all()
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        results = []
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            host = getattr(data, name)
            values = np.concatenate(parts)[:data.nenv].reshape(host.shape)
            results.append(values.astype(bool) if name == 'hinge_valid' else values)
        return bend.CableThermalBend(*results)

    _history(case, execute)
