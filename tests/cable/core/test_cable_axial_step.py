"""Closed-form and independent scalar replay checks for cable axial dynamics, then the float32 kernel.

The kernel cases cover closed forms and float32 cable trajectories on real NKI batches.
The compiled cases run the trn2 compiler's instruction-level simulation on every batch.
"""

import math
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cable.core.cable_axial_step import reference as numpy_ref
from neuron_sim.cable.core.cable_axial_step.reference import run
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.mark.parametrize(('length', 'speed', 'side', 'expected'), [
    pytest.param(1, 0, 0, 0, id='relaxed'),
    pytest.param(2, 0, 0, 4, id='stretch'),
    pytest.param(0.5, 0, 0, -2, id='compression'),
    pytest.param(1, 0, 5, 0, id='transverse'),
    pytest.param(1, -2, 3, -4, id='closing'),
    pytest.param(2, 1, 3, 6, id='combined'),
    pytest.param(2, -2, 0, 0, id='cancellation'),
    pytest.param(0, 3, 4, 0, id='coincident'),
])
def test_single_edge(dtype, length, speed, side, expected):
    position = np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)
    velocity = np.array([[[1, 1, 0], [1 + speed, 1 + side, 0]]], dtype=dtype)
    next_velocity = velocity + np.array([[[expected / 4, 0, 0], [-expected / 8, 0, 0]]], dtype=dtype)
    next_position = position + next_velocity / 4
    result = run(position, velocity, [1, 0.5], np.array([[0, 1]]), 1, 4, 2, 0, 0.25)
    np.testing.assert_array_equal(result.tension, np.array([[expected]], dtype=dtype), strict=True)
    np.testing.assert_array_equal(result.node_force, [[[expected, 0, 0], [-expected, 0, 0]]])
    np.testing.assert_array_equal(result.node_force.sum(axis=1), 0)
    np.testing.assert_array_equal(result.velocity, next_velocity, strict=True)
    np.testing.assert_array_equal(result.position, next_position, strict=True)


@pytest.mark.parametrize('constraint', ['fixed', 'zero_mass_inverse', 'zero_dt', 'invalid', 'edge_off'])
def test_chain_participation(dtype, constraint):
    position = np.array([[[0, 0, 0], [2, 0, 0], [2, 3, 0]]], dtype=dtype)
    velocity = np.zeros_like(position)
    velocity[0, 1, 2] = 2
    enabled = constraint != 'invalid'
    first = enabled and constraint != 'edge_off'
    result = run(position, velocity, [1, int(constraint != 'zero_mass_inverse'), 1],
                 np.array([[0, 1], [2, 1]]), 1, [2, 3], 1, [0, 0, 4],
                 [0.5, 0 if constraint == 'zero_dt' else 0.5, 0.5],
                 [constraint != 'edge_off', True], [True, enabled, True], [False, constraint == 'fixed', False])
    np.testing.assert_array_equal(result.tension, [[2 * first, 6 * enabled]])
    loads = np.array([[[2 * first, 0, 4], [-2 * first, 6 * enabled, 4 * enabled], [0, -6 * enabled, 4]]], dtype=dtype)
    np.testing.assert_array_equal(result.node_force, loads, strict=True)
    step = np.array([0.5, 0.5 if constraint == 'edge_off' else 0, 0.5], dtype=dtype)[:, None]
    updated = velocity + step * loads
    np.testing.assert_array_equal(result.velocity, updated, strict=True)
    np.testing.assert_array_equal(result.position, position + step * updated, strict=True)


def replay(position, velocity, inv_mass, edges, rest_length, stiffness, damping, external_force, dt,
           edge_valid, node_valid, fixed):
    coords = position.astype(np.float64)
    speeds = velocity.astype(np.float64)
    loads = external_force.astype(np.float64)
    loads[~node_valid] = 0
    tensions = np.zeros(edge_valid.shape)
    for env in range(len(coords)):
        for edge, (start, end) in enumerate(edges):
            if not (edge_valid[env, edge] and node_valid[env, start] and node_valid[env, end]):
                continue
            offset = [coords[env, end, axis] - coords[env, start, axis] for axis in range(3)]
            length = math.sqrt(sum(component ** 2 for component in offset))
            if length == 0:
                continue
            rate = sum((speeds[env, end, axis] - speeds[env, start, axis]) * offset[axis] for axis in range(3)) / length
            tension = float(stiffness[edge]) * (length - float(rest_length[edge])) + float(damping[edge]) * rate
            tensions[env, edge] = tension
            for axis in range(3):
                component = offset[axis] * tension / length
                loads[env, start, axis] += component
                loads[env, end, axis] -= component
        for node in range(coords.shape[1]):
            if not node_valid[env, node] or fixed[env, node] or not inv_mass[node]:
                continue
            step = float(dt[env, 0])
            for axis in range(3):
                speeds[env, node, axis] += step * float(inv_mass[node]) * loads[env, node, axis]
                coords[env, node, axis] += step * speeds[env, node, axis]
    return tensions, loads, coords, speeds


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_branch_three_steps(dtype, nenv):
    rng = np.random.default_rng(7007)
    position = rng.uniform(-1, 1, (nenv, 6, 3)).astype(dtype)
    position[-1, 4] = position[-1, 1]
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(dtype)
    edges = np.array([[2, 1], [1, 4], [0, 1], [3, 2], [1, 3]])
    inv_mass = np.array([0, 0.5, 1, 2, 0.25, 1.5], dtype=dtype)
    rest = np.array([0.6, 1, 0.4, 0.8, 1.2], dtype=dtype)
    stiffness = np.array([0.3, 0.1, 0, 0.25, 0.2], dtype=dtype)
    damping = np.array([0.1, 0.2, 0.3, 0, 0.15], dtype=dtype)
    external = rng.uniform(-1, 1, position.shape).astype(dtype)
    dt = rng.uniform(0.02, 0.1, (nenv, 1)).astype(dtype)
    edge_valid = np.ones((nenv, len(edges)), dtype=bool)
    node_valid = np.ones(position.shape[:2], dtype=bool)
    node_valid[1::3, 2] = False
    fixed = np.zeros_like(node_valid)
    fixed[::2, 3] = True
    for frame in range(3):
        if frame == 1:
            external.fill(0)
            edge_valid[-1, 0] = False
        if frame == 2:
            edge_valid[-1, 0] = True
        args = (position, velocity, inv_mass, edges, rest, stiffness, damping, external, dt,
                edge_valid, node_valid, fixed)
        tension, loads, coords, speeds = replay(*args)
        snapshots = [value.copy() for value in args]
        result = run(*args)
        for value, original in zip(args, snapshots, strict=True):
            np.testing.assert_array_equal(value, original, strict=True)
        for actual, expected in ((result.tension, tension), (result.node_force, loads)):
            assert_fields({'qfrc_spring': actual}, {'qfrc_spring': expected}, 'passive', dtype=dtype)
        assert_fields({'qpos': result.position, 'qvel': result.velocity},
                      {'qpos': coords, 'qvel': speeds}, 'step', dtype=dtype)
        if frame:
            np.testing.assert_array_equal(result.node_force[:, 5], 0)
            np.testing.assert_array_equal(result.velocity[:, 5], velocity[:, 5])
        position, velocity = result.position, result.velocity


CASES = [(1, 0, 0), (2, 0, 4), (0.5, 0, -2), (1, -2, -4), (2, 1, 6), (2, -2, 0), (0, 3, 0), (-2, 1, 2)]
GRAPHS = {'chain': [[0, 1], [1, 2], [2, 3], [3, 4]], 'branch': [[2, 1], [1, 4], [0, 1], [3, 2], [1, 3]]}


def closed_form(length, speed, load, execute):
    from neuron_sim.cable.core.cable_axial_step import kernel as cable

    position = np.array([[[0, 0, 0], [length, 0, 0]]], np.float32)
    velocity = np.array([[[1, 1, 0], [1 + speed, 5, 0]]], np.float32)
    edges = np.array([[0, 1]])
    inputs = position, velocity, [1, 0.5], edges, 1, 4, 2, 0, 0.25
    result = execute(cable.build(edges, 2), cable.pack(*inputs))
    force = np.zeros_like(position)
    force[0, :, 0] = np.sign(length) * np.array([load, -load])
    updated = velocity + force * np.array([[0.25], [0.125]], np.float32)
    expected = (np.array([[load]], np.float32), force, position + updated / 4, updated,
                np.array([[length != 0]]), np.array([[True, True]]))
    for actual, target in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)
    for actual, target in zip(result[:4], numpy_ref.run(*inputs), strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


def check(result, expected, data, edges, step, *, actual_input=None):
    left, right = edges.T
    enabled = data.edge_enabled & data.node_valid[:, left] & data.node_valid[:, right]
    offset = np.where(enabled[..., None], data.position[:, right] - data.position[:, left], 0)
    length = np.hypot.reduce(offset, axis=-1)
    valid = enabled & (length > 0)
    active = data.node_valid & ~data.fixed & (data.inv_mass != 0) & (data.dt != 0)
    np.testing.assert_array_equal(result.edge_valid, valid, strict=True)
    np.testing.assert_array_equal(result.active, active, strict=True)
    np.testing.assert_array_equal(result.tension[~valid], 0)
    np.testing.assert_array_equal(result.node_force[~data.node_valid], 0)
    incident = np.zeros_like(active)
    for index, (start, end) in enumerate(edges):
        incident[:, start] |= valid[:, index]
        incident[:, end] |= valid[:, index]
    isolated = data.node_valid & ~incident
    np.testing.assert_array_equal(result.node_force[isolated], data.external_force[isolated], strict=True)
    source = data if actual_input is None else actual_input
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(getattr(result, name)[~active], getattr(source, name)[~active], strict=True)

    unit = np.divide(offset, length[..., None], out=np.zeros_like(offset), where=valid[..., None])
    relative = np.where(valid[..., None], data.velocity[:, right] - data.velocity[:, left], 0)
    spring = np.where(valid, data.stiffness * (length - data.rest_length), 0)
    damping = data.damping * np.sum(relative * unit, axis=-1)
    tension_scale = np.abs(spring.astype(np.float64)) + np.abs(damping.astype(np.float64))
    force_scale = np.abs(np.where(data.node_valid[..., None], data.external_force, 0).astype(np.float64))
    terms = np.abs(expected.tension[..., None] * unit)
    for index, (start, end) in enumerate(edges):
        force_scale[:, start] += terms[:, index]
        force_scale[:, end] += terms[:, index]
    scales = {'tension': tension_scale, 'node_force': force_scale}
    for name, target in expected._asdict().items():
        actual = getattr(result, name)
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        finite = np.isfinite(target)
        axes = tuple(range(1, target.ndim))
        np.testing.assert_array_equal(np.all(np.isfinite(actual), axis=axes), np.all(finite, axis=axes))
        np.testing.assert_array_equal(actual[~finite], target[~finite], strict=True)
        assert np.isfinite(actual[finite]).all()
        if not target.size:
            continue
        difference = np.zeros_like(target, np.float64)
        difference[finite] = np.abs(actual[finite].astype(np.float64) - target[finite])
        scale = scales.get(name, np.abs(target.astype(np.float64)))
        limit = 16 * np.finfo(np.float32).eps * (step if name in scales else 1) * (1 + scale[finite])
        ratio = np.zeros_like(difference)
        ratio[finite] = difference[finite] / limit
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        summary = (f'{data.nenv=} {step=} {name} ratio={ratio.max():.10g} env={worst[0]} '
                   f'index={worst[1:]} max_abs={difference.max():.10g}')
        assert ratio.max() <= 1, summary


def trajectory(graph, nenv, execute, group=1):
    from neuron_sim.cable.core.cable_axial_step import kernel as cable
    from neuron_sim.runtime import conv as _conv

    rng = np.random.default_rng(7107)
    edges = np.array(GRAPHS[graph], np.int32)
    kernel = cable.build(edges, 6, G=group)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    assert kernel.instructions['DMA'] == len(kernel.reads) + len(kernel.writes)
    position = rng.uniform(-1, 1, (nenv, 6, 3)).astype(np.float32)
    position[-1, edges[1, 1]] = position[-1, edges[1, 0]]
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(np.float32)
    ref_position, ref_velocity = position.copy(), velocity.copy()
    env = np.arange(nenv)[:, None]
    segment = np.arange(len(edges))
    nodes = np.arange(6)
    external = rng.uniform(-1, 1, position.shape).astype(np.float32)
    for frame in range(3):
        rest = rng.uniform(0.3, 1.2, (nenv, len(edges))).astype(np.float32)
        stiffness = ((env + segment + frame) % 6).astype(np.float32) / 8
        damping = ((env + 2 * segment + frame) % 5).astype(np.float32) / 16
        valid = (env + segment + frame) % 7 != 5
        node_valid = (env + nodes + frame) % 11 != 5
        fixed = (env + nodes + frame) % 5 == 0
        dt = ((env + nodes + frame) % 6).astype(np.float32) / 64
        valid[-1] = True
        node_valid[-1] = True
        fixed[-1, 0] = True
        dt[-1, 0] = 0.125
        mass = np.broadcast_to(np.array([1, 0.5, 1, 2, 0.25, 0], np.float32), fixed.shape).copy()
        mass[::2, 2] = 0 if frame == 1 else 1
        params = (mass, edges, rest, stiffness, damping,
                  0 if frame == 1 else external, dt, valid, node_valid, fixed)
        data = cable.pack(position, velocity, *params)
        before = position.copy(), velocity.copy()
        result = execute(kernel, data)
        np.testing.assert_array_equal(position, before[0])
        np.testing.assert_array_equal(velocity, before[1])
        reference = numpy_ref.run(ref_position, ref_velocity, *params)
        check(result, reference, cable.pack(ref_position, ref_velocity, *params), edges, frame + 1, actual_input=data)
        if frame:
            check(result, numpy_ref.run(position, velocity, *params), data, edges, 1)
        position, velocity = result.position, result.velocity
        ref_position, ref_velocity = reference.position, reference.velocity


def special(isolated, execute):
    from neuron_sim.cable.core.cable_axial_step import kernel as cable

    edges = np.empty((0, 2), np.int32) if isolated else np.array([[0, 1], [1, 2], [2, 2]])
    position = np.zeros((7, 3, 3), np.float32)
    position[:, 1, 0] = [np.nan, np.inf, -np.inf, 2, 3, 1, -2]
    velocity = np.ones_like(position)
    velocity[3, 1] = [np.inf, -np.inf, np.nan]
    external = np.full_like(position, 2)
    external[4:, 2] = [np.nan, -np.inf, np.inf]
    valid = np.ones((7, 3), bool)
    valid[3:5, 1:] = False
    inputs = position, velocity, [1, 1, 0], edges, 1, 2, 1, external, [0.25, -0., 1], True, valid, [False, True, False]
    data = cable.pack(*inputs)
    with np.errstate(invalid='ignore'):
        result = execute(cable.build(edges, 3), data)
        check(result, numpy_ref.run(*inputs), data, edges, 1)


def simulate(kernel, data):
    import nki

    from neuron_sim.cable.core.cable_axial_step import kernel as cable

    with (
        patch.object(nki, 'simulate', wraps=nki.simulate) as launch,
        patch.object(numpy_ref, 'run', side_effect=AssertionError),
    ):
        result = kernel.simulate(data)
    assert launch.call_count == (data.nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    assert all(call.args == (kernel.function,) for call in launch.call_args_list)
    return cable.CableAxialStep(*(getattr(result, name) for name in kernel.writes))


@pytest.mark.simulator
@pytest.mark.parametrize(('length', 'speed', 'load'), CASES)
def test_kernel_closed_form(length, speed, load):
    closed_form(length, speed, load, simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('graph', GRAPHS)
@pytest.mark.parametrize('nenv', [1, 7, 129, 4096])
def test_kernel_trajectory(graph, nenv):
    trajectory(graph, nenv, simulate)


@pytest.mark.simulator
@pytest.mark.parametrize('isolated', [False, True])
def test_kernel_special(isolated):
    special(isolated, simulate)


@pytest.mark.simulator
def test_run_and_mask_validation():
    from neuron_sim.cable.core.cable_axial_step import kernel as cable

    position = np.array([[[0, 0, 0], [2, 0, 0]]], np.float32)
    inputs = position, np.zeros_like(position), 1, np.array([[0, 1]]), 1, 2, 0, 0, 0.5
    np.testing.assert_array_equal(cable.run(*inputs).position, [[[0.5, 0, 0], [1.5, 0, 0]]])
    with pytest.raises(ValueError, match='boolean'):
        cable.run(*inputs, fixed=1)


@pytest.mark.simulator
def test_grouped_physical_masks():
    from neuron_sim.cable.core.cable_axial_step import kernel as cable

    edges = np.array([[0, 1], [1, 2]])
    position = np.zeros((256, 3, 3), np.float32)
    position[:, 1, 0] = 1
    position[::3, 2, 0] = 1
    fixed = np.arange(256)[:, None] % 2 == 0
    data = cable.pack(position, position, [1, 1, 0], edges, 1, 1, 1, 0, 0.125, fixed=fixed)
    kernel = cable.build(edges, 3, G=2)
    valid, active = kernel.simulate_batch(*next(kernel.batches(data)))[-2:]
    expected = np.array([True, True]) & (position[:, [0, 1], 0] != position[:, [1, 2], 0])
    np.testing.assert_array_equal(valid.reshape(256, 2), expected.astype(np.int32), strict=True)
    np.testing.assert_array_equal(active.reshape(256, 3), (~fixed & [True, True, False]).astype(np.int32), strict=True)


@pytest.fixture
def compiled(monkeypatch, tmp_path):
    from neuron_sim.cable.core.cable_axial_step import kernel as cable
    from tests.support import compiled

    launches = count()

    def execute(kernel, data):
        chunks = {name: [] for name in kernel.output_names}
        batch = 128 * kernel.G
        for index, args in enumerate(kernel.batches(data)):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            for name, output in zip(kernel.output_names, outputs, strict=True):
                host = getattr(data, name)
                width = 3 if host.ndim == 3 else 1
                assert output.shape == (128, kernel.G, host.shape[1], width)
                if host.dtype == np.bool_:
                    assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
                    output = output.astype(bool)
                assert output.dtype == host.dtype
                rows = output.reshape(batch, *host.shape[1:])
                chunks[name].append(rows[:data.nenv - index * batch])
        fields = {name: np.concatenate(parts) for name, parts in chunks.items()}
        for name in set(kernel.writes) - fields.keys():
            assert getattr(data, name).size == 0
            fields[name] = getattr(data, name)
        return cable.CableAxialStep(**fields)

    return execute


@pytest.mark.compiled
@pytest.mark.parametrize(('length', 'speed', 'load'), CASES)
def test_compiled_closed_form(compiled, length, speed, load):
    closed_form(length, speed, load, compiled)


@pytest.mark.compiled
@pytest.mark.parametrize('graph', GRAPHS)
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_compiled_trajectory(compiled, graph, nenv):
    trajectory(graph, nenv, compiled, group=2 if nenv == 7 else 1)


@pytest.mark.compiled
@pytest.mark.parametrize('isolated', [False, True])
def test_compiled_special(compiled, isolated):
    special(isolated, compiled)
