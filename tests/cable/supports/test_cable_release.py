"""Hand event traces and independent cable load and impulse checks.

Independent histories on the simulator, trn2 compiled program and the reference.
"""

from dataclasses import replace
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_release import reference
from neuron_sim.cable.supports.cable_release.reference import run
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def single(dtype, **changes):
    inputs = dict(position=np.array([[[0, 0, 0], [2, 0, 0]]], dtype=dtype),
                  velocity=np.zeros((1, 2, 3), dtype=dtype), inv_mass=[0.5, 1], edges=[[0, 1]],
                  rest_length=1, stiffness=4, damping=2, external_force=0, dt=0.125,
                  binding_force=[[-8, 2, 0], [6, 0, 1]], connected=True, overload_time=0,
                  threshold=[3, 5], duration=0.3125)
    inputs.update(changes)
    return run(**inputs)


def test_event_trace(dtype):
    connected, elapsed = True, 0
    for stiffness, step, reconnect, attached, time, event in [
        (4, 0.25, False, True, 0.25, False),
        (2, 0.125, False, True, 0, False),
        (4, 0.125, False, True, 0.125, False),
        (4, 0.125, False, True, 0.25, False),
        (4, 0.125, False, False, 0, True),
        (4, 0.5, False, False, 0, False),
        (0, 0.125, False, False, 0, False),
        (4, 0.5, True, True, 0, False),
        (4, 0.125, False, True, 0.125, False),
    ]:
        result = single(dtype, connected=connected, overload_time=elapsed, stiffness=stiffness,
                        dt=step, reconnect=[reconnect, False])
        np.testing.assert_array_equal(result.connected, [[[attached, True]]])
        np.testing.assert_array_equal(result.released, [[[event, False]]])
        np.testing.assert_array_equal(result.overload_time, np.array([[[time, 0]]], dtype=dtype), strict=True)
        np.testing.assert_array_equal(result.binding_force[0, 0, 0], [-8, 2, 0] if attached else [0, 0, 0])
        np.testing.assert_array_equal(result.binding_force[0, 0, 1], [6, 0, 1])
        connected, elapsed = result.connected, result.overload_time


@pytest.mark.parametrize(('speed', 'effective', 'signed', 'event'), [
    (-4, 0, -4, False), (-2, 0, 0, False), (-1, 2, 2, False), (1, 6, 6, True),
])
def test_reference_net_tension(dtype, speed, effective, signed, event):
    velocity = np.array([[[0, 3, 0], [speed, 0, 7]]], dtype=dtype)
    result = single(dtype, velocity=velocity, threshold=3, duration=0, binding_force=0)
    np.testing.assert_array_equal(result.tension, [[effective]])
    np.testing.assert_array_equal(result.released, [[[event, event]]])
    np.testing.assert_array_equal(result.node_force, [[[signed, 0, 0], [-signed, 0, 0]]])


def test_no_residual_support(dtype):
    result = single(dtype, overload_time=[0.25, 0], external_force=[0, 0, -2])
    np.testing.assert_array_equal(result.released, [[[True, False]]])
    np.testing.assert_array_equal(result.reaction, [[[[0, 0, 0], [-6, 0, -1]]]])
    np.testing.assert_array_equal(result.node_force, [[[4, 0, -2], [2, 0, -1]]])
    np.testing.assert_array_equal(result.velocity, [[[0.25, 0, -0.125], [0.25, 0, -0.125]]])
    np.testing.assert_array_equal(result.position, [[[1/32, 0, -1/64], [2 + 1/32, 0, -1/64]]])
    changed = single(dtype, overload_time=[0.25, 0], external_force=[0, 0, -2],
                     binding_force=[[1024, -512, 256], [6, 0, 1]])
    for actual, expected in zip(changed, result, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_release_and_reconnect_same_frame(dtype):
    result = single(dtype, connected=[False, True], reconnect=[True, False], threshold=3,
                    overload_time=[0.5, 0.25])
    np.testing.assert_array_equal(result.connected, [[[True, False]]])
    np.testing.assert_array_equal(result.released, [[[False, True]]])
    np.testing.assert_array_equal(result.overload_time, 0)
    np.testing.assert_array_equal(result.node_force, [[[-4, 2, 0], [-4, 0, 0]]])


def test_free_motion_after_release(dtype):
    first = single(dtype, duration=0.0625, threshold=3, inv_mass=1)
    second = single(dtype, position=first.position, velocity=first.velocity, inv_mass=1,
                    connected=first.connected, overload_time=first.overload_time)
    np.testing.assert_array_equal(second.connected, [[[False, False]]])
    np.testing.assert_array_equal(second.released, False)
    np.testing.assert_array_equal(second.reaction, 0)
    np.testing.assert_array_equal(second.tension, [[1.5]])
    np.testing.assert_array_equal(second.velocity, [[[11/16, 0, 0], [-11/16, 0, 0]]])
    np.testing.assert_array_equal(second.position, [[[19/128, 0, 0], [2 - 19/128, 0, 0]]])


def test_oblique_both_release(dtype):
    position = np.array([[[1, -1, 0], [4, -1, 4]]], dtype=dtype)
    result = single(dtype, position=position, stiffness=1.25, threshold=4, duration=0.0625)
    np.testing.assert_array_equal(result.released, [[[True, True]]])
    np.testing.assert_array_equal(result.reaction, 0)
    np.testing.assert_array_equal(result.node_force, [[[3, 0, 4], [-3, 0, -4]]])
    np.testing.assert_array_equal(result.velocity, [[[3/16, 0, 0.25], [-3/8, 0, -0.5]]])


@pytest.mark.parametrize('disabled', [dict(edge_valid=False), dict(node_valid=[False, True])])
def test_disabled_history(dtype, disabled):
    result = single(dtype, connected=[True, False], overload_time=[0.25, 0], reconnect=True,
                    binding_force=np.nan, **disabled)
    np.testing.assert_array_equal(result.connected, [[[True, False]]])
    np.testing.assert_array_equal(result.overload_time, [[[0.25, 0]]])
    for field in (result.released, result.binding_force, result.reaction, result.tension, result.node_force):
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_node_impulses(dtype, nenv):
    rng = np.random.default_rng(2801)
    edges = np.array([[2, 1], [1, 0], [3, 1]])
    position = np.broadcast_to([[0, 2, 0], [0, 0, 0], [-3, 0, 0], [0, 0, 4]], (nenv, 4, 3)).astype(dtype)
    velocity = rng.integers(-4, 5, position.shape).astype(dtype) / 8
    external = rng.integers(-8, 9, position.shape).astype(dtype) / 4
    binding = rng.integers(-16, 17, (nenv, 3, 2, 3)).astype(dtype) / 4
    mass_inv = np.array([0, 0.5, 1, 0.25], dtype=dtype)
    dt = rng.choice([0.125, 0.25], (nenv, 1)).astype(dtype)
    history = rng.choice([0, 0.25], (nenv, 3, 2)).astype(dtype)
    history[-1] = [[0, 0.25], [0, 0], [0.25, 0]]
    connected = rng.random(history.shape) > 0.25
    connected[-1] = True
    limit = np.full(history.shape, 1.5, dtype=dtype)
    duration = np.full(history.shape, 0.3125, dtype=dtype)
    if nenv == 129:
        limit[0, 0, 0] = 4 + velocity[0, 1, 0] - velocity[0, 2, 0]
        duration[1, 2, 1] = history[1, 2, 1] + dt[1, 0]
        connected[0, 0, 0] = connected[1, 2, 1] = True
    fixed = [False, False, False, True]
    args = (position, velocity, mass_inv, edges, 1, [2, 3, 1], 1, external, dt, binding,
            connected, history, limit, duration)
    for value in args:
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    result = run(*args, fixed=fixed)
    force = external.astype(np.float64)
    tension = np.zeros((nenv, 3))
    applied = np.zeros_like(binding)
    elapsed = np.zeros_like(history)
    released = np.zeros_like(connected)
    boundaries = 0
    for env in range(nenv):
        for edge, (start, end) in enumerate(edges):
            axis = edge
            direction = (1, 1, -1)[edge]
            rate = direction * (float(velocity[env, end, axis]) - float(velocity[env, start, axis]))
            pull = (4, 3, 3)[edge] + rate
            tension[env, edge] = pull
            for side, node in enumerate((start, end)):
                key = env, edge, side
                force[env, node, axis] += (1 - 2 * side) * direction * pull
                if not connected[key]:
                    continue
                boundaries += int(pull == limit[key])
                if pull > limit[key]:
                    time = float(history[key]) + float(dt[env, 0])
                    boundaries += int(time == duration[key])
                    if time >= duration[key]:
                        released[key] = True
                        continue
                    elapsed[key] = time
                applied[key] = binding[key]
                force[env, node] += binding[key]
    assert boundaries <= 0.01 * history.size
    next_velocity = velocity.astype(np.float64)
    next_position = position.astype(np.float64)
    for node, mass in ((1, 2), (2, 1)):
        next_velocity[:, node] += dt * force[:, node] / mass
        next_position[:, node] += dt * next_velocity[:, node]
    expected = (connected & ~released, elapsed, released, tension, applied, -applied,
                force, next_position, next_velocity)
    for actual, ref in zip(result, expected, strict=True):
        assert actual.dtype == (np.bool_ if ref.dtype == np.bool_ else dtype)
        np.testing.assert_array_equal(actual, ref)


@pytest.mark.parametrize('invalid', [dict(connected=1), dict(reconnect=0), dict(dt=-1), dict(duration=np.nan),
                                    dict(threshold=-1), dict(overload_time=np.inf)])
def test_invalid_history(dtype, invalid):
    with pytest.raises(ValueError):
        single(dtype, **invalid)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.cable.supports.cable_release import kernel as cable_release
    from tests.support import compiled as compiled_support

    if request.param == 'nki':
        def simulated(**inputs):
            with _testing.simulator_only():
                return cable_release.run(**inputs)

        return simulated

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        program = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        assert program.target == 'trn2'
        return program

    monkeypatch.setattr(compiler, '_compile_bir_to_neff', observe)
    folders = count()

    def compiled(**inputs):
        data = cable_release.pack(**inputs)
        kernel = cable_release.build(inputs['edges'], data.position.shape[1])
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        chunks = {name: [] for name in kernel.writes}
        for batch in kernel.batches(data):
            folder = tmp_path / str(next(folders))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            size = Path(neff).stat().st_size
            stats = resources(folder)
            assert size == stats['neff_bytes'] > 0 and stats['instructions']['Vector'] > 0
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            for name, output in zip(kernel.output_names, outputs, strict=True):
                host = getattr(data, name)
                if host.dtype == np.bool_:
                    assert output.dtype == np.int32 and np.all((output == 0) | (output == 1))
                else:
                    assert output.dtype == np.float32
                chunks[name].append(output.reshape(128, *host.shape[1:]).astype(host.dtype, copy=False))
        return cable_release.CableRelease(*(np.concatenate(parts)[:data.nenv] if parts else getattr(data, name)
                                            for name, parts in chunks.items()))

    return compiled


def _inputs(nenv=1, **changes):
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0]], np.float32), (nenv, 1, 1))
    inputs = dict(position=position, velocity=np.zeros_like(position), inv_mass=1, edges=np.array([[0, 1]]),
                  rest_length=1, stiffness=4, damping=0.5, external_force=0, dt=0.0625,
                  binding_force=[[-2, 1, 0], [3, 0, 1]], connected=True, overload_time=0,
                  threshold=[2, 8], duration=0.125)
    return inputs | changes


def _check(actual, expected, inputs):
    worst = 0.
    for name in expected._fields:
        result, target = getattr(actual, name), getattr(expected, name)
        assert result.shape == target.shape and result.dtype == target.dtype
        if target.dtype == np.bool_ or name in ('binding_force', 'reaction', 'overload_time'):
            np.testing.assert_array_equal(result, target, strict=True)
            continue
        np.testing.assert_array_equal(np.isfinite(result), np.isfinite(target))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite])
        values = target[finite].astype(np.float64)
        ratio = np.abs(result[finite] - values) / ((np.abs(values) + 1) * (16 * np.finfo(np.float32).eps))
        peak = ratio.max(initial=0.)
        assert peak <= 1, (name, peak)
        worst = max(worst, peak)
    frozen = (np.asarray(inputs.get('fixed', False)) | ~np.asarray(inputs.get('node_valid', True))
              | (np.asarray(inputs['inv_mass']) == 0) | (np.asarray(inputs['dt']) == 0))
    frozen = np.broadcast_to(frozen, expected.position.shape[:2])
    for name in ('position', 'velocity'):
        np.testing.assert_array_equal(getattr(actual, name)[frozen].view(np.uint32),
                                      getattr(expected, name)[frozen].view(np.uint32))


def _frames(launch, inputs, updates):
    actual_inputs = inputs.copy()
    reference_inputs = inputs.copy()
    trace = []
    for update in updates:
        actual_inputs.update(update)
        reference_inputs.update(update)
        expected = reference.run(**reference_inputs)
        actual = launch(**actual_inputs)
        _check(actual, expected, reference_inputs)
        trace.append(actual)
        for name in ('connected', 'overload_time', 'position', 'velocity'):
            actual_inputs[name] = getattr(actual, name)
            reference_inputs[name] = getattr(expected, name)
    return trace


def test_short_overload(launch):
    trace = _frames(launch, _inputs(fixed=True), [{}, {'threshold': 4}, {'threshold': 3}])
    np.testing.assert_array_equal([frame.overload_time[0, 0, 0] for frame in trace], [0.0625, 0, 0.0625])
    assert not any(frame.released.any() for frame in trace)


def test_release_reconnect(launch):
    trace = _frames(launch, _inputs(), [{}, {}, {'binding_force': [[60, 70, 80], [2, 0, 0]]},
                                       {'reconnect': [True, False]}, {'reconnect': False}])
    np.testing.assert_array_equal([frame.connected[0, 0, 0] for frame in trace], [1, 0, 0, 1, 1])
    np.testing.assert_array_equal([frame.released[0, 0, 0] for frame in trace], [0, 1, 0, 0, 0])
    np.testing.assert_array_equal(trace[3].binding_force[0, 0, 0], [60, 70, 80])
    np.testing.assert_array_equal(trace[3].overload_time, 0)


def test_stale_support(launch):
    loads = np.tile(np.array([[-8, 2, 0], [6, 0, 1]], np.float32), (7, 1, 1, 1))
    loads[-1, 0, 0] = [1024, -512, 256]
    first, second = _frames(launch, _inputs(7, binding_force=loads, overload_time=[0.0625, 0],
                                            external_force=[0, 0, -2]), [{}, {}])
    np.testing.assert_array_equal(first.node_force[0], [[4, 0, -2], [2, 0, -1]])
    for frame in (first, second):
        np.testing.assert_array_equal(frame.reaction[:, 0, 0], 0)
        for field in frame:
            np.testing.assert_array_equal(field[0], field[-1])


def test_shared_tail(launch):
    nenv = 129
    position = np.tile(np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0], [2, 2, 0]], np.float32), (nenv, 1, 1))
    loads = np.arange(18, dtype=np.float32).reshape(3, 2, 3) / 16
    scale = np.arange(1, nenv + 1, dtype=np.float32)[:, None, None, None] / 128
    history = np.zeros((nenv, 3, 2), np.float32)
    history[::3, 0, 1] = 0.0625
    history[-1, 2, 1] = 0.0625
    inputs = _inputs(nenv, position=position, velocity=np.zeros_like(position),
                     edges=np.array([[0, 1], [1, 2], [3, 1]]),
                     inv_mass=[0, 0.5, 1, 1], fixed=[False, False, False, True], binding_force=loads * scale,
                     overload_time=history, threshold=2)
    first, second = _frames(launch, inputs, [{}, {}])
    assert first.released[-1, 2, 1] and not first.released[0, 2, 1]
    assert second.released[-1, 1, 0] and not second.released[-1, 2, 1]
    np.testing.assert_array_equal(first.velocity[:, 1], first.node_force[:, 1] / 32)


def test_disabled_and_reconnect(launch):
    valid = np.array([False, True, True, True, False, False, True])[:, None]
    nodes = np.ones((7, 2), bool)
    nodes[2, 1] = False
    inputs = _inputs(7, connected=[False, True], overload_time=0.0625, threshold=3,
                     reconnect=[True, False], edge_valid=valid, node_valid=nodes)
    loads = np.tile(np.array(inputs['binding_force'], np.float32), (7, 1, 1, 1))
    loads[[0, 2]] = np.nan
    first, second = _frames(launch, inputs, [{'binding_force': loads}, {'node_valid': True, 'edge_valid': True,
                                                                       'binding_force': inputs['binding_force']}])
    np.testing.assert_array_equal(first.overload_time[[0, 2]], 0.0625)
    np.testing.assert_array_equal(first.connected[1, 0], [True, False])
    np.testing.assert_array_equal(second.released[2, 0], [False, True])


def test_kernel_net_tension(launch):
    velocity = np.zeros((7, 2, 3), np.float32)
    velocity[:, 1, 0] = [-12, -8, -4, 0, 4, 8, 12]
    inputs = _inputs(7, velocity=velocity, duration=0, threshold=4, binding_force=0,
                     dt=np.array([0, 1, 2, 3, 4, 5, 6], np.float32)[:, None] / 128)
    frame, = _frames(launch, inputs, [{}])
    np.testing.assert_array_equal(frame.tension[:, 0], [0, 0, 2, 4, 6, 8, 10])
    np.testing.assert_array_equal(frame.node_force[:, 0, 0], [-2, 0, 2, 4, 6, 8, 10])


def test_oblique_and_coincident(launch):
    position = np.array([[[1, -1, 0], [4, -1, 4], [4, -1, 4]]], np.float32)
    inputs = _inputs(position=position, velocity=np.zeros_like(position), edges=np.array([[0, 1], [1, 2]]),
                     stiffness=1.25, threshold=4, duration=0.0625, binding_force=[1, 2, 3])
    frame, = _frames(launch, inputs, [{}])
    np.testing.assert_array_equal(frame.released[0], [[True, True], [False, False]])
    np.testing.assert_array_equal(frame.binding_force[0, 1, 0], [1, 2, 3])


def test_isolated_nodes(launch):
    inputs = _inputs(edges=np.empty((0, 2), np.int32), external_force=[1, 2, -3], inv_mass=[0, 2])
    frame, = _frames(launch, inputs, [{}])
    np.testing.assert_array_equal(frame.velocity[0, 1], [0.125, 0.25, -0.375])
