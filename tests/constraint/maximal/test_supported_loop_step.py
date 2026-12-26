"""Exercise the attached loop extension in both device simulators.

The reference is compared with the loop-step reference cases and independent dense constraint solves.
"""

import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.constraint.maximal.maximal_loop_step import reference as old
from neuron_sim.constraint.maximal.maximal_loop_step import static as base
from neuron_sim.constraint.maximal.supported_loop_step import reference as segment
from neuron_sim.constraint.maximal.supported_loop_step import reference as numpy_ref
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from neuron_sim.runtime import launcher, loader
from tests.constraint.maximal import test_loop_step_reference as planar
from tests.constraint.maximal import test_maximal_loop_step as dense
from tests.constraint.maximal.test_loop_step_reference import PATHS
from tests.constraint.maximal.test_maximal_loop_step import _check
from tests.support.cases import loop_step_reference as bars


def _attach(graph, data):
    public = loader.put_model(loader.compile_source('<mujoco/>'))
    model = schema.attach(public, graph)
    fresh = loader.make_data(public, data.nenv, np.float32)
    fresh.xpos.fill(17)
    fresh.xquat.fill(-3)
    fields = {spec.name: getattr(data, spec.name) for spec in schema.FIELDS}
    return model, launcher.bind_batch(model, fresh, **fields)


def _compiled(folders):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support.compiled import compile_trn2

    def launch(kernel, *args):
        folder = folders.mktemp('supported')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert Path(neff).stat().st_size and '--target trn2' in log and 'bir_sim finished' in log
        artifact, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(artifact.read_text())['functions']
        counts = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
        occupied = set()
        for allocation in function['allocations']:
            for location in allocation.get('memorylocations', ()):
                if location['type'] == 'SB' and not location.get('runtime_reserved'):
                    assert location['allocated'] and location['dims'][0] == 128
                    start = location['addr']
                    occupied.update(range(start, start + location['dims'][1]))
        assert 0 < len(occupied) <= _conv.CAPACITY and counts['DMA'] == kernel.instructions['DMA']
        kinds = {spec.name: spec.kind for spec in schema.FIELDS}
        for name, array in zip(kernel.output_names, outputs, strict=True):
            assert array.dtype == (np.float32 if kinds[name] == 'real' else np.int32)
            if kinds[name] == 'bool':
                assert np.isin(array, [0, 1]).all()
        return outputs

    return launch


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.constraint.maximal.supported_loop_step import kernel as supported_loop_step
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    def run(model, data):
        kernel = supported_loop_step.build(model)
        assert supported_loop_step.BINDING is schema.BINDING
        assert (kernel.reads, kernel.writes) == (schema.BINDING.reads, schema.BINDING.writes)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        before = {name: value.tobytes() for name, value in vars(data).items() if isinstance(value, np.ndarray)}
        expected = numpy_ref.run(model, data)
        if request.param == 'trn2':
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(_conv.Kernel, 'simulate_batch', _compiled(tmp_path_factory))
                result = launcher.run_segment(model, data, schema.SEGMENT, device='sim')
        else:
            with simulator_only():
                result = launcher.run_segment(model, data, schema.SEGMENT, device='sim')
        assert launcher.last_run()['kernel_module'] == ops.label('supported_loop_step', 'kernel')
        for name, original in before.items():
            assert getattr(data, name).tobytes() == original
            if name not in kernel.writes:
                assert getattr(result, name).tobytes() == original
        _check(result, expected, kernel.writes)
        prescribed = data.loop_fixed | data.loop_kinematic | ~result.loop_active.any(axis=1)[:, None]
        for actual, initial in zip(_state(result), _state(data), strict=True):
            assert actual[prescribed].tobytes() == initial[prescribed].tobytes()
        return result

    return run


def test_first_frame(execute):
    graph, data = _setup(np.float32, 1)
    frame = bars.loop_step(bars.initial_state(np.float32, 1), 1, PATHS[:1])
    result = execute(*_attach(graph, _feed(data, frame.free, frame.valid)))
    np.testing.assert_array_equal(result.loop_active, [RESIDENT])
    assert not result.loop_cycle.any() and not result.loop_closure.any()
    assert result.loop_impulse[:, :2].any()
    for actual, target in zip(_state(result), frame.state, strict=True):
        np.testing.assert_allclose(actual, target, atol=16 * np.finfo(np.float32).eps, rtol=0)


@pytest.fixture(scope='module')
def combinations(execute):
    order = [3, 1, 0, 2]
    graph, data = _setup(np.float32, 129, (2, 3), order)
    paths = PATHS[np.arange(129) % 4]
    frame = bars.loop_step(bars.initial_state(np.float32, 129), 1, paths)
    enabled = (np.arange(129)[:, None] & (1 << np.arange(4))) != 0
    enabled[-1] = True
    data = _feed(data, _rotate(frame.free), enabled[:, order])
    data.loop_fixed[31, 1:] = True
    data.loop_inv_mass[:, 0] = 3
    data.loop_inv_inertia[:, 0] = np.eye(3)
    data.loop_local_anchor[~data.loop_enabled] = np.nan
    data.loop_resident[32:48] = [True, False, False, False]
    data.loop_resident[48:64] = False
    result = execute(*_attach(graph, data))
    return data, result, order


@pytest.mark.parametrize('mask', range(16))
def test_combinations(combinations, mask):
    _, result, order = combinations
    enabled = (mask & (1 << np.arange(4))) != 0
    triangle = enabled[:2].all() and enabled[2:].any()
    cycle = enabled & [triangle, triangle, triangle or enabled[3], triangle or enabled[2]]
    closure = enabled & [False, False, triangle, triangle or enabled[2]]
    active = cycle | (enabled & RESIDENT)
    for field, target in ((result.loop_cycle, cycle), (result.loop_active, active), (result.loop_closure, closure)):
        np.testing.assert_array_equal(field[mask], target[order])
    np.testing.assert_array_equal(result.loop_history_id[mask], np.where(active, IDS, -1)[order])
    np.testing.assert_array_equal(result.loop_history_body_id[mask], np.where(active[:, None], bars.EDGES, -1)[order])
    assert not result.loop_position_history[mask, :, ~active[order]].view('u4').any()
    assert not result.loop_velocity_history[mask, :, ~active[order]].view('u4').any()
    assert not result.loop_response[mask, ~active[order]].view('u4').any()
    assert not result.loop_impulse[mask, ~active[order]].view('u4').any()


def test_prescribed(combinations):
    data, result, _ = combinations
    assert result.loop_active[31].all() and result.loop_no_response[31].all()
    assert not result.loop_impulse[31].view('u4').any()
    assert result.loop_velocity_history[31].any()
    assert np.any(result.loop_omega[-1] != data.loop_omega[-1])
    assert np.any(result.loop_xquat[-1] != data.loop_xquat[-1])


def test_residency(combinations):
    _, result, _ = combinations
    assert not result.loop_active[0].any() and result.loop_active[128].all()
    np.testing.assert_array_equal(result.loop_active[40], [True, False, False, False])
    assert not result.loop_active[51].any()
    assert result.loop_active[63].all()


def test_loaded_handoff(execute):
    graph, data = _setup(np.float32, 4, (2, 3))
    model, batch = _attach(graph, data)
    previous = bars.initial_state(np.float32, 4)
    for number in range(1, 4):
        paths = np.roll(PATHS, number - 1, axis=0)
        frame = bars.loop_step(previous, number, paths)
        incoming = _feed(batch, frame.free, frame.valid)
        batch = execute(model, incoming)
        np.testing.assert_array_equal(batch.loop_active, frame.valid)
        np.testing.assert_array_equal(batch.loop_closure, frame.valid & ~RESIDENT)
        np.testing.assert_array_equal(batch.loop_history_id, np.where(frame.valid, IDS, -1))
        for history in (batch.loop_position_history, batch.loop_velocity_history):
            assert not history.swapaxes(1, 2)[~frame.valid].view('u4').any()
            assert np.any(history[:, 0] != history[:, -1])
        previous = _state(batch)


def test_wrong_history(combinations):
    _, result, _ = combinations
    broken = result.replace(loop_velocity_history=result.loop_velocity_history[:, ::-1])
    with pytest.raises(AssertionError):
        _check(broken, result, ('loop_velocity_history',))


IDS = np.array([13, 21, 34, 55])
RESIDENT = np.array([True, True, False, False])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _setup(dtype, count, rounds=(40, 64), order=(0, 1, 2, 3)):
    slots = list(order)
    graph = schema.LoopModel(3, bars.EDGES[slots], IDS[slots], *rounds)
    data = schema.make_data(graph, count, dtype)
    data.loop_inv_mass[:] = [0, 1, 1]
    data.loop_inv_inertia[:, 1:] = 8 * np.eye(3)
    data.loop_kinematic[:, 0] = True
    data.loop_local_anchor[:] = bars.ANCHORS[slots]
    data.loop_resident[:] = RESIDENT[slots]
    return graph, data


def _feed(data, free, enabled):
    return data.replace(loop_enabled=enabled, **{'loop_' + name: value for name, value in free._asdict().items()})


def _state(data):
    return bars.State(*(getattr(data, 'loop_' + name) for name in base.STATE))


def _legacy(data):
    return base.LoopData(data.nenv, data.dtype, **{spec.name: getattr(data, 'loop_' + spec.name)
                                                 for spec in base.FIELDS})


def _check_state(result, expected):
    for actual, target in zip(_state(result), expected, strict=True):
        np.testing.assert_array_equal(actual, target)
        assert actual.dtype == target.dtype


def test_first_frame_regression():
    graph, data = _setup(np.float32, 1)
    frame = bars.loop_step(bars.initial_state(np.float32, 1), 1, [[False, False]])
    data = _feed(data, frame.free, frame.valid)
    before = old.run(graph, _legacy(data))
    np.testing.assert_array_equal(before.active, [[False] * 4])
    errors = [np.max(abs(getattr(before, name) - target)) for name, target in frame.state._asdict().items()]
    np.testing.assert_array_equal(errors, np.array([0.019501165, 0.0069948947, 0.27716148, 0.46837482], np.float32))
    result = segment.run(graph, data)
    np.testing.assert_array_equal(result.loop_active, [RESIDENT])
    np.testing.assert_array_equal(result.loop_cycle, False)
    _check_state(result, frame.state)


@pytest.mark.parametrize('switch', [False, True])
def test_loaded_frames(dtype, switch):
    graph, data = _setup(dtype, 4)
    previous = bars.initial_state(dtype, 4)
    worst = 0.
    for number in range(1, 9):
        paths = np.roll(planar.PATHS, number - 1 if switch else 0, axis=0)
        frame = bars.loop_step(previous, number, paths)
        data = segment.run(graph, _feed(data, frame.free, frame.valid))
        _check_state(data, frame.state)
        planar._verify(frame._replace(state=_state(data)), previous, number, paths)
        expected = planar._expected(previous, number, paths)[1]
        for actual, target in zip(_state(data), expected, strict=True):
            worst = max(worst, dense._ratio(actual, target))
        np.testing.assert_array_equal(data.loop_active, frame.valid)
        np.testing.assert_array_equal(data.loop_cycle, frame.valid & paths.any(axis=1)[:, None])
        np.testing.assert_array_equal(data.loop_closure, frame.valid & ~RESIDENT)
        np.testing.assert_array_equal(data.loop_history_id, np.where(frame.valid, IDS, -1))
        np.testing.assert_array_equal(data.loop_velocity_history[:, -1], frame.velocity_error)
        np.testing.assert_array_equal(data.loop_position_history[:, -1],
                                      np.where(frame.valid[..., None], frame.position_error, 0))
        previous = _state(data)


def _rotate(state):
    rng = np.random.default_rng(1158)
    rotations = rng.normal(size=(len(state.xpos), 4))
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    result = bars.State(*(np.empty_like(field) for field in state))
    for env, rotation in enumerate(rotations):
        for source, target in zip(state, result, strict=True):
            width = source.shape[-1]
            scratch = np.empty(width)
            for body, value in enumerate(source[env]):
                if width == 4:
                    mujoco.mju_mulQuat(scratch, rotation, value.astype(float))
                else:
                    mujoco.mju_rotVecQuat(scratch, value.astype(float), rotation)
                target[env, body] = scratch
    return result


@pytest.mark.parametrize('rounds', [(0, 0), (1, 0), (0, 1), (2, 3)])
def test_rotated_dense_sweeps(dtype, rounds, monkeypatch):
    order = [3, 1, 0, 2]
    graph, data = _setup(dtype, 16, rounds, order)
    enabled = (np.arange(16)[:, None] & (1 << np.arange(4))) != 0
    frame = bars.loop_step(bars.initial_state(dtype, 16), 1, enabled[:, 2:])
    data = _feed(data, _rotate(frame.free), enabled[:, order])
    data.loop_inv_mass[:, 0] = 2
    data.loop_inv_inertia[:, 0] = np.eye(3)
    data.loop_local_anchor[~data.loop_enabled] = np.nan
    source = _legacy(data)
    connected = dense._connected

    def selected(model, mask, slot, earlier):
        return connected(model, mask, slot, earlier) or (not earlier and mask[slot] and RESIDENT[order[slot]])

    cycles = [[connected(graph, mask, slot, False) for slot in range(4)] for mask in source.enabled]
    with monkeypatch.context() as patch:
        patch.setattr(dense, '_connected', selected)
        expected = [dense._reference(graph, source, env) for env in range(data.nenv)]
    result = segment.run(graph, data)
    np.testing.assert_array_equal(result.loop_cycle, cycles)
    worst = 0.
    for name in base.BINDING.writes:
        actual = getattr(result, 'loop_' + name)
        target = np.stack([row[name] for row in expected])
        if actual.dtype.kind == 'f':
            ratio = dense._ratio(actual, target)
            assert ratio <= 1, (name, ratio)
            worst = max(worst, ratio)
        else:
            np.testing.assert_array_equal(actual, target)
    for actual, initial in zip(_state(result), _state(data), strict=True):
        assert actual.dtype == initial.dtype
        np.testing.assert_array_equal(actual[:, 0], initial[:, 0])


def test_rotated_full_projection(dtype):
    graph, data = _setup(dtype, 12)
    paths = np.tile(planar.PATHS, (3, 1))
    frame = bars.loop_step(bars.initial_state(dtype, 12), 1, paths)
    free = _rotate(frame.free)
    constraints = data.loop_inv_mass, data.loop_inv_inertia, bars.EDGES, bars.ANCHORS.astype(dtype)
    pose = bars.maximal_position_projection.run(*free, *constraints, iterations=40, valid=frame.valid)
    speed = bars.maximal_loop_velocity.run(pose.xpos, pose.xquat, free.velocity, free.omega, *constraints,
                                           iterations=64, valid=frame.valid)
    result = segment.run(graph, _feed(data, free, frame.valid))
    _check_state(result, bars.State(pose.xpos, pose.xquat, speed.velocity, speed.omega))
    np.testing.assert_array_equal(result.loop_impulse, speed.impulse)


def test_residency_is_per_edge_not_per_body(dtype):
    graph, data = _setup(dtype, 3, (1, 1))
    data.loop_enabled[:] = [True, False, True, False]
    data.loop_resident[:] = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0]]
    data.loop_local_anchor.fill(0)
    data.loop_xpos[:, :, 0] = [1, 3, 7]
    data.loop_velocity[:, :, 0] = [2, 4, 8]
    result = segment.run(graph, data)
    np.testing.assert_array_equal(result.loop_cycle, False)
    np.testing.assert_array_equal(result.loop_active, data.loop_resident)
    np.testing.assert_array_equal(result.loop_xpos[:, :, 0], [[1, 5, 5], [1, 1, 7], [1, 3, 7]])
    np.testing.assert_array_equal(result.loop_velocity[:, :, 0], [[2, 6, 6], [2, 2, 8], [2, 4, 8]])


def test_support_failure_and_reconnection(dtype):
    graph, data = _setup(dtype, 4, (1, 1))
    frame = bars.loop_step(bars.initial_state(dtype, 4), 1, planar.PATHS)
    data = segment.run(graph, _feed(data, frame.free, frame.valid))
    data.loop_enabled[:, 0] = False
    result = segment.run(graph, data)
    live = np.array([[0, 1, 0, 0], [0, 1, 0, 0], [0, 1, 1, 1], [0, 1, 0, 0]], bool)
    np.testing.assert_array_equal(result.loop_active, live)
    np.testing.assert_array_equal(result.loop_history_body_id, np.where(live[..., None], bars.EDGES, -1))
    np.testing.assert_array_equal(result.loop_history_id, np.where(live, IDS, -1))
    for history in (result.loop_position_history, result.loop_velocity_history):
        np.testing.assert_array_equal(history.swapaxes(1, 2)[~live], 0)
    for value in (result.loop_impulse, result.loop_response):
        np.testing.assert_array_equal(value[~live], 0)
    result.loop_enabled[:, 0] = True
    np.testing.assert_array_equal(segment.run(graph, result).loop_active, result.loop_enabled)


def test_no_response(dtype):
    graph, data = _setup(dtype, 1, (2, 2))
    data.loop_fixed[:, 1:] = True
    data.loop_enabled[:] = True
    data.loop_velocity[:, 0, 0] = 3
    result = segment.run(graph, data)
    _check_state(result, _state(data))
    np.testing.assert_array_equal(result.loop_no_response, True)
    np.testing.assert_array_equal(result.loop_impulse, 0)
    np.testing.assert_array_equal(result.loop_velocity_history[0, :, :2, 0], -3)


def test_advance(dtype):
    xml = '<mujoco><worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>'
    public = loader.put_model(loader.compile_source(xml))
    graph, data = _setup(dtype, 4)
    model = schema.attach(public, graph)
    assert schema.loop_model(model) is graph and model.nbody != graph.nbody
    with pytest.raises(ValueError, match='LoopModel'):
        schema.loop_model(public)
    frame = bars.loop_step(bars.initial_state(dtype, 4), 1, planar.PATHS)
    data = _feed(data, frame.free, frame.valid)
    inputs = {name: getattr(data, name) for name in schema.BINDING.reads}
    fresh = loader.make_data(public, 4, dtype)
    batch = launcher.bind_batch(model, fresh, **inputs)
    forward = launcher.run_plan(model, batch, device='reference', nstep=0)
    _check_state(forward, frame.free)
    result = launcher.run_plan(model, forward, device='reference')
    _check_state(result, frame.state)
    baseline = launcher.run_plan(public, fresh, device='reference')
    for name in ('xpos', 'xquat', 'qpos', 'qvel', 'time'):
        np.testing.assert_array_equal(getattr(result, name), getattr(baseline, name))
    assert all(name.startswith('loop_') for name in schema.BINDING.reads + schema.BINDING.writes)
