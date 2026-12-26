"""Hand loads and scalar chain replay for a coupled cable step, then the float32 kernel against the reference.

The kernel cases cover closed loads and two real commits on both NKI execution paths.
"""

import math
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_full_step import reference as numpy_ref
from neuron_sim.cable.core.cable_full_step.reference import run
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check_step(dtype, result, tension_terms, force_terms, supported, position, velocity):
    reaction_terms = np.where(supported[..., None, None], -force_terms, 0)
    terms = (tension_terms, force_terms, reaction_terms)
    expected = (*(parts.sum(axis=-1) for parts in terms), position, velocity)
    np.testing.assert_array_equal(result.reaction, np.where(supported[..., None], -result.node_force, 0))
    if dtype == np.float64:
        for actual, reference in zip(result[:3], expected[:3], strict=True):
            assert_fields({'qfrc_spring': actual}, {'qfrc_spring': reference}, 'passive', dtype=dtype)
        assert_fields({'qpos': result.position, 'qvel': result.velocity},
                      {'qpos': position, 'qvel': velocity}, 'step', dtype=dtype)
        return

    for index, (name, actual, reference) in enumerate(zip(result._fields, result, expected, strict=True)):
        assert actual.dtype == dtype and actual.shape == reference.shape, name
        assert np.isfinite(actual).all() and np.isfinite(reference).all(), name
        scale = np.abs(terms[index]).sum(axis=-1) if index < len(terms) else np.abs(reference)
        bound = 16 * float(np.finfo(np.float32).eps) * (scale + 1)
        ratio = np.abs(actual.astype(np.float64) - reference) / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, ratio[worst], actual[worst], reference[worst],
                                   terms[index][worst] if index < len(terms) else None)


@pytest.mark.parametrize('case', ['combined', 'free', 'fixed_middle', 'zero_mass_inverse', 'zero_dt',
                                  'edge_off', 'hinge_off', 'invalid_start', 'rest_corner', 'collapsed_rest'])
def test_reference_corner(dtype, case):
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 1, 0]]], dtype=dtype)
    velocity = np.array([[[0, 0, 0], [1, 0, 2], [1, -1, 0]]], dtype=dtype)
    rest = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=dtype)
    if case == 'rest_corner':
        rest = position[0]
    if case == 'collapsed_rest':
        rest[1] = rest[0]
    fixed = np.array([case != 'free', case == 'fixed_middle', False])
    inv_mass = np.array([1, 0 if case == 'zero_mass_inverse' else 0.5, 2], dtype=dtype)
    valid = np.array([case != 'invalid_start', True, True])
    step = 0 if case == 'zero_dt' else 0.125
    result = run(position, velocity, inv_mass, np.array([[0, 1], [1, 2]]), [1, 1.5], [2, 4], [1, 2],
                 rest, 2, [0, 1, -2], step, [case != 'edge_off', True], valid, fixed, case != 'hinge_off')
    first = 0 if case in ('edge_off', 'invalid_start') else 3
    bend = int(first != 0 and case not in ('hinge_off', 'rest_corner', 'collapsed_rest'))
    tension_terms = np.array([[[2, 1] if first else [0, 0], [-2, -2]]], dtype=float)
    force_terms = np.zeros((1, 3, 3, 4))
    force_terms[:, 0, 0, :2] = tension_terms[:, 0]
    force_terms[:, 1, 0, :2] = -tension_terms[:, 0]
    force_terms[:, 1, 1, :2] = tension_terms[:, 1]
    force_terms[:, 2, 1, :2] = -tension_terms[:, 1]
    force_terms[..., 2] = [[0, -bend, 0], [-2 * bend, bend, 0], [2 * bend, 0, 0]]
    force_terms[:, valid, :, 3] = [0, 1, -2]
    force = force_terms.sum(axis=-1)
    supported = valid & (fixed | (inv_mass == 0))
    dt = np.where(supported | ~valid, 0, step)[:, None]
    updated = velocity + dt * inv_mass[:, None] * force
    check_step(dtype, result, tension_terms, force_terms, supported, position + dt * updated, updated)
    inactive = dt[:, 0] == 0
    np.testing.assert_array_equal(result.position[:, inactive], position[:, inactive])
    np.testing.assert_array_equal(result.velocity[:, inactive], velocity[:, inactive])
    np.testing.assert_array_equal(result.tension, [[first, -4]])
    if not bend:
        np.testing.assert_array_equal(result.node_force, force)


def segment(points, start, end):
    length = math.dist(points[start], points[end])
    return length, [(points[end][axis] - points[start][axis]) / length for axis in range(3)]


def replay(position, velocity, inv_mass, edges, rest_length, stiffness, damping, rest_position,
           bending_stiffness, external_force, dt, fixed):
    coords = position.astype(np.float64)
    speeds = velocity.astype(np.float64)
    rest = rest_position.astype(np.float64)
    supported = fixed | (inv_mass == 0)
    tension_terms = np.zeros((len(coords), len(edges), 2))
    hinge_count = coords.shape[1] - 2
    force_terms = np.zeros((*coords.shape, 1 + 2 * len(edges) + hinge_count))
    force_terms[..., 0] = external_force
    for env, points in enumerate(coords):
        for edge, (start, end) in enumerate(edges):
            length, tangent = segment(points, start, end)
            rate = sum((speeds[env, end, axis] - speeds[env, start, axis]) * tangent[axis] for axis in range(3))
            stretch = length - float(rest_length[edge])
            tension_terms[env, edge] = float(stiffness[edge]) * stretch, float(damping[edge]) * rate
            for slot, load in enumerate(tension_terms[env, edge], start=1 + 2 * edge):
                for axis in range(3):
                    force_terms[env, start, axis, slot] = load * tangent[axis]
                    force_terms[env, end, axis, slot] = -load * tangent[axis]

        for middle in range(1, len(points) - 1):
            left, right = middle - 1, middle + 1
            length_in, incoming = segment(points, left, middle)
            length_out, outgoing = segment(points, middle, right)
            cosine = sum(incoming[axis] * outgoing[axis] for axis in range(3))
            curvature = math.sqrt(2 - 2 * cosine)
            reference = math.dist(segment(rest, left, middle)[1], segment(rest, middle, right)[1])
            scale = float(bending_stiffness[middle]) * (1 - reference / curvature)
            for axis in range(3):
                before = -scale * (outgoing[axis] - cosine * incoming[axis]) / length_in
                after = scale * (incoming[axis] - cosine * outgoing[axis]) / length_out
                slot = 2 * len(edges) + middle
                force_terms[env, left, axis, slot] = before
                force_terms[env, right, axis, slot] = after
                force_terms[env, middle, axis, slot] = -(before + after)

        step = float(dt[env, 0])
        for node in range(len(points)):
            if supported[env, node]:
                continue
            for axis in range(3):
                force = sum(force_terms[env, node, axis])
                speeds[env, node, axis] += step * float(inv_mass[node]) * force
                points[node, axis] += step * speeds[env, node, axis]
    return tension_terms, force_terms, supported, coords, speeds


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('anchored', [False, True])
def test_chain_two_steps(dtype, nenv, anchored):
    rng = np.random.default_rng(9009)
    rest = np.array([[0, 0, 0], [1, 0, 0], [2, 0.5, 0], [3, 0, 0.5], [4, 0, 0]], dtype=dtype)
    base = [[0, 0, 0], [1.5, 0, 0], [2, 1, 0], [2.5, 1, 1], [4, 0, 1]]
    position = (base + rng.uniform(-0.1, 0.1, (nenv, 5, 3))).astype(dtype)
    velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
    inv_mass = np.array([1, 0.5, 2, 0.25, 1.5], dtype=dtype)
    edges = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
    length = np.array([1.3, 0.8, 1.2, 1], dtype=dtype)
    stiffness = np.array([1, 2, 0.5, 3], dtype=dtype)
    damping = np.array([0.5, 0.3, 0.2, 0.1], dtype=dtype)
    bend = np.array([0, 0.8, 1.5, 0.4, 0], dtype=dtype)
    external = rng.uniform(-1, 1, position.shape).astype(dtype)
    dt = rng.uniform(0.05, 0.15, (nenv, 1)).astype(dtype)
    fixed = np.zeros(position.shape[:2], dtype=bool)
    fixed[:, 0] = anchored
    fixed[1::2, -1] = True
    velocity[fixed] = 0
    for frame in range(2):
        if frame:
            external.fill(0)
        args = (position, velocity, inv_mass, edges, length, stiffness, damping, rest, bend, external, dt)
        expected = replay(*args, fixed)
        snapshots = [value.copy() for value in (*args, fixed)]
        result = run(*args, fixed=fixed)
        for value, original in zip((*args, fixed), snapshots, strict=True):
            np.testing.assert_array_equal(value, original, strict=True)
        check_step(dtype, result, *expected)
        np.testing.assert_array_equal(result.position[fixed], position[fixed])
        np.testing.assert_array_equal(result.velocity[fixed], velocity[fixed])
        position, velocity = result.position, result.velocity


def test_collapsed_edge_reopens(dtype):
    position = np.array([[[0, 0, 0], [0, 0, 0], [0, 1, 0]]], dtype=dtype)
    velocity = np.zeros_like(position)
    velocity[0, 0, 0] = -2
    rest = [[-1, 0, 0], [0, 0, 0], [1, 0, 0]]
    args = (1, np.array([[0, 1], [1, 2]]), 1, 2, 1, rest, 1, 0, 0.5)
    first = run(position, velocity, *args)
    np.testing.assert_array_equal(first.tension, 0)
    np.testing.assert_array_equal(first.node_force, 0)
    np.testing.assert_array_equal(first.reaction, 0)
    np.testing.assert_array_equal(first.velocity, velocity)
    np.testing.assert_array_equal(first.position, position + 0.5 * velocity)
    second = run(first.position, first.velocity, *args)
    force_terms = np.zeros((*position.shape, 2))
    force_terms[..., 0] = [[2, 0, 0], [-2, 0, 0], [0, 0, 0]]
    force_terms[..., 1] = [[0, -1, 0], [-1, 1, 0], [1, 0, 0]]
    updated = velocity + 0.5 * force_terms.sum(axis=-1)
    np.testing.assert_array_equal(second.tension, [[2, 0]])
    check_step(dtype, second, np.array([[[0., 2.], [0., 0.]]]), force_terms, np.zeros((1, 3), bool),
               position + 0.5 * (velocity + updated), updated)


def test_mixed_constraints(dtype):
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0]], dtype=dtype), (3, 1, 1))
    velocity = np.ones_like(position)
    valid = np.array([[True, False, True], [True, True, True], [True, True, True]])
    fixed = np.array([[False, True, False], [True, False, False], [False, False, True]])
    inv_mass = np.array([[1, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=dtype)
    result = run(position, velocity, inv_mass, np.array([[1, 2], [0, 1]]), 1, 2, 1, position, 4,
                 [0, 0, 1], 0.25, [[True, True], [False, True], [True, False]], valid, fixed)
    force = np.array([[[0, 0, 1], [0, 0, 0], [0, 0, 1]],
                      [[2, 0, 1], [-2, 0, 1], [0, 0, 1]],
                      [[0, 0, 1], [0, 2, 1], [0, -2, 1]]], dtype=dtype)
    supported = np.array([[False, False, False], [True, True, False], [True, False, True]])
    step = (valid & ~supported)[..., None] * dtype(0.25)
    updated = velocity + step * force
    np.testing.assert_array_equal(result.tension, [[0, 0], [0, 2], [2, 0]])
    np.testing.assert_array_equal(result.node_force, force, strict=True)
    np.testing.assert_array_equal(result.reaction, np.where(supported[..., None], -force, 0), strict=True)
    np.testing.assert_array_equal(result.velocity, updated, strict=True)
    np.testing.assert_array_equal(result.position, position + step * updated, strict=True)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    import nki

    launches = count()
    if request.param == 'level2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support import compiled

    def run(kernel, data):
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('device called the reference')):
            if request.param == 'level1':
                with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                    result = kernel.simulate(data)
                assert simulate.call_count == (data.nenv - 1) // (128 * kernel.G) + 1
                assert all(call.args == (kernel.function,) for call in simulate.call_args_list)
                return result
            parts = {name: [] for name in kernel.output_names}
            for args in kernel.batches(data):
                folder = tmp_path / str(next(launches))
                folder.mkdir()
                neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                      simulate_compiled=True)
                assert Path(neff).stat().st_size > 0 and compiled.instruction_counts(folder)
                for name, output in zip(kernel.output_names, outputs, strict=True):
                    shape = getattr(data, name).shape[1:]
                    assert output.shape == (128, kernel.G, shape[0], 3 if len(shape) == 2 else 1)
                    assert output.dtype == np.float32
                    parts[name].append(output.reshape(128 * kernel.G, *shape))
            for name in set(kernel.writes) - parts.keys():
                assert getattr(data, name).size == 0
            return data.replace(**{name: np.concatenate(rows)[:data.nenv] for name, rows in parts.items()})

    return run


def compare(result, expected, label):
    from neuron_sim.cable.core.cable_full_step import kernel as cable

    for name in cable.BINDING.writes:
        actual, reference = getattr(result, name), getattr(expected, name)
        assert actual.shape == reference.shape and actual.dtype == reference.dtype == np.float32
        for kind in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(kind(actual), kind(reference), err_msg=name)
        finite = np.isfinite(reference)
        if not finite.any():
            continue
        ratio = np.zeros(reference.shape, np.float64)
        target = reference[finite].astype(np.float64)
        ratio[finite] = np.abs(actual[finite] - target) / (1 + np.abs(target)) / (16 * np.finfo(np.float32).eps)
        worst = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        assert ratio[worst] <= 1, (label, name, worst, ratio[worst], actual[worst], reference[worst])


def check(data, edges, result, label):
    expected = numpy_ref.run(data.position, data.velocity, data.inv_mass, edges, data.rest_length, data.stiffness,
                             data.damping, data.rest_position, data.bending_stiffness, data.external_force, data.dt,
                             data.edge_enabled, data.node_valid, data.fixed, data.hinge_enabled)
    compare(result, expected, label)
    supported = data.node_valid & (data.fixed | (data.inv_mass == 0))
    inactive = ~data.node_valid | supported | (data.dt == 0)
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(getattr(result, name)[inactive], getattr(data, name)[inactive])
    np.testing.assert_array_equal(result.reaction, np.where(supported[..., None], -result.node_force, 0))
    np.testing.assert_array_equal(result.node_force[~data.node_valid], 0)
    start, end = edges.T
    enabled = data.edge_enabled & data.node_valid[:, start] & data.node_valid[:, end]
    enabled &= np.hypot.reduce(data.position[:, end] - data.position[:, start], axis=-1) > 0
    np.testing.assert_array_equal(result.tension[~enabled], 0)
    return expected


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['combined', 'free', 'pin_middle', 'zero_mass', 'zero_dt', 'edge_off',
                                  'hinge_off', 'invalid', 'rest_corner', 'collapsed_rest', 'no_spring',
                                  'no_damping', 'no_bending', 'no_internal'])
def test_kernel_corner(execute, case):
    from neuron_sim.cable.core.cable_full_step import kernel as cable

    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 1, 0]]], np.float32)
    velocity = np.array([[[0, 0, 0], [1, 0, 2], [1, -1, 0]]], np.float32)
    edges = np.array([[0, 1], [1, 2]])
    rest = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32)
    if case == 'rest_corner':
        rest = position[0]
    elif case == 'collapsed_rest':
        rest[1] = rest[0]
    spring = int(case not in ('no_spring', 'no_internal'))
    damping = int(case not in ('no_damping', 'no_internal'))
    bending = int(case not in ('no_bending', 'no_internal'))
    data = cable.pack(position, velocity, [1, 0 if case == 'zero_mass' else 0.5, 2], edges, [1, 1.5],
                      [2 * spring, 4 * spring], [damping, 2 * damping], rest, 2 * bending, [0, 1, -2],
                      0 if case == 'zero_dt' else 0.125, [case != 'edge_off', True], [case != 'invalid', True, True],
                      [case != 'free', case == 'pin_middle', False], case != 'hinge_off')
    result = execute(cable.build(edges, 3), data)
    check(data, edges, result, case)
    connected = case not in ('edge_off', 'invalid')
    first = (2 * spring + damping) * connected
    last = -2 * (spring + damping)
    bend = bending * connected * (case not in ('hinge_off', 'rest_corner', 'collapsed_rest'))
    force = np.array([[[first, -bend, 0], [-first - 2 * bend, last + bend, 0], [2 * bend, -last, 0]]], np.float32)
    force += data.external_force * data.node_valid[..., None]
    support = data.node_valid & (data.fixed | (data.inv_mass == 0))
    step = np.where(support | ~data.node_valid, 0, data.dt)[..., None]
    updated = velocity + step * force * data.inv_mass[..., None]
    closed = cable.CableFullStep(np.array([[first, last]], np.float32), force, np.where(support[..., None], -force, 0),
                                 position + step * updated, updated)
    compare(result, closed, 'closed')
    np.testing.assert_array_equal(result.tension, closed.tension)
    if not bend:
        np.testing.assert_array_equal(result.node_force, force)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,group', [(1, 1), (7, 2), (129, 1)])
def test_chain(execute, nenv, group):
    from neuron_sim.cable.core.cable_full_step import kernel as cable

    edges = np.array([[3, 1], [4, 0], [2, 3], [0, 2]])
    rng = np.random.default_rng(109)
    rest = np.array([[1, 0, 0], [4, 1, 0], [2, 0, 0], [3, 1, 0], [0, 0, 0]], np.float32)
    position = rest + rng.uniform(-0.3, 0.3, (nenv, 5, 3)).astype(np.float32)
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(np.float32)
    load = rng.uniform(-1, 1, position.shape).astype(np.float32)
    valid = np.ones((nenv, 5), bool)
    valid[1::5, 2] = False
    fixed = np.zeros_like(valid)
    fixed[:, 4] = True
    fixed[2::4, 3] = True
    enabled = np.ones((nenv, 4), bool)
    enabled[3::7, 1] = False
    hinges = np.ones_like(valid)
    hinges[4::6, 0] = False
    data = cable.pack(position, velocity, [1, 0, 0.75, 1.5, 1], edges, [1, 1, 1.25, 0.9],
                      [1, 2, 1.5, 0.5], 0.4, rest, [0.5, 1, 0.75, 1, 1], load, 0.03125, enabled, valid, fixed, hinges)
    kernel = cable.build(edges, 5, G=group)
    first = execute(kernel, data)
    reference = check(data, edges, first, 'frame1')
    assert np.any(first.position != position) and np.any(first.velocity != velocity)
    second_input = first.replace(external_force=np.zeros_like(load))
    second = execute(kernel, second_input)
    check(second_input, edges, second, 'frame2')
    continuous = numpy_ref.run(reference.position, reference.velocity, data.inv_mass, edges, data.rest_length,
                               data.stiffness, data.damping, rest, data.bending_stiffness, 0, data.dt, enabled, valid,
                               fixed, hinges)
    compare(second, continuous, 'continuous')


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['empty', 'reopen', 'nonfinite'])
def test_boundaries(execute, case):
    from neuron_sim.cable.core.cable_full_step import kernel as cable

    edges = np.empty((0, 2), np.int32) if case == 'empty' else np.array([[0, 1], [1, 2]])
    position = np.zeros((7, 3, 3), np.float32)
    position[:, 2, 1] = 1
    velocity = np.zeros_like(position)
    velocity[:, 1, 0] = 1
    valid = np.ones((7, 3), bool)
    load = np.zeros_like(position)
    if case == 'nonfinite':
        position[:, 1, 0] = [np.nan, np.inf, -np.inf, 1, 2, 1, 1]
        velocity[3, 1] = [np.nan, np.inf, -np.inf]
        load[4:6, 2] = [np.inf, -np.inf, np.nan]
        valid[3, 1] = valid[4, 2] = False
    data = cable.pack(position, velocity, [1, 1, 0], edges, 1, 2, 0.5, [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
                      1, load, 0.125, node_valid=valid, fixed=[True, False, False])
    kernel = cable.build(edges, 3)
    with np.errstate(invalid='ignore'):
        first = execute(kernel, data)
        check(data, edges, first, case)
    if case == 'reopen':
        np.testing.assert_array_equal(first.node_force, 0)
        second = execute(kernel, first)
        check(first, edges, second, 'reopened')
        np.testing.assert_array_equal(second.tension[:, 0], -1.25)
    if case == 'empty':
        np.testing.assert_array_equal(first.node_force, 0)
        np.testing.assert_array_equal(first.position, position + 0.125 * velocity)
