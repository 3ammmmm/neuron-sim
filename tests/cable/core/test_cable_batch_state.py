"""Independent cut-cell balances and constant-geometry relaxation curves, then the kernel against the reference.

The kernel cases follow two independent snapshot chains, including actual compiler-side program execution.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.cable.core.cable_batch_state import reference as numpy_ref
from neuron_sim.cable.core.cable_material_transport import reference as cable_material_transport
from neuron_sim.cable.core.cable_remesh import reference as cable_remesh

BINDINGS = {17: batch.Binding(3, 2, 0.5, 1 / 256, 20), 8: batch.Binding(5, 1, 2, 1 / 128, 15)}
OLD = {17: [0, 1, 3, 4], 8: [0, 2, 4], 12: []}
NEW = {8: [-0.5, 1, 2, 3], 12: [], 17: [0, 0.5, 3.5, 5]}


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, scale=None, steps=1):
    expected = np.asarray(expected, float)
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(actual.dtype).eps * steps * (1 + scale))
    assert np.max(ratio) <= 1, ratio


def make(dtype, count, meshes, fresh=False, capacity=6):
    state = batch.empty(count, len(meshes), capacity, dtype)
    for env in range(count):
        for column, (key, points) in enumerate(meshes.items()):
            index = env, (column + env) % len(meshes)
            state.cable_id[index] = key
            reverse = (env + key + fresh) % 2 == 1
            state.reverse[index] = reverse
            slots = np.arange(len(points))
            if fresh and capacity > len(points):
                slots[1:] += 1
            offsets = slots[:-1]
            if reverse:
                slots, offsets = slots[::-1], offsets[::-1]
            for node, point in zip(slots, points, strict=True):
                state.node_id[index][node] = 100 - int(4 * point)
                state.arc[index][node] = point
                state.fixed[index][node] = key == 17 and point == 0
                state.position[index][node] = [2 * point, env / 8 + point / 2, key + point / 4 + fresh / 2]
                state.velocity[index][node] = [key + fresh, point * point, env + 2 * fresh]
            for rank, slot in enumerate(offsets):
                width = points[rank + 1] - points[rank]
                value = (rank + 1 + env % 5 + key % 3 + 3 * fresh) * width
                state.mass[index][slot] = value
                state.reference_length[index][slot] = width + value / 64
                state.momentum[index][slot] = [value, -2 * value, env * width]
                state.plastic_stretch[index][slot] = value / 128
                state.internal_extension[index][slot] = value / 32
                state.temperature[index][slot] = 16 + rank * 4 + env / 8 + key + fresh * 10
    return state


def locate(state, env, key):
    column, = np.flatnonzero(state.cable_id[env] == key)
    index = env, column
    live = np.flatnonzero(state.node_id[index] >= 0)
    nodes = sorted(live, key=lambda slot: state.arc[index][slot])
    return index, nodes, [min(pair) for pair in zip(nodes[:-1], nodes[1:], strict=True)]


def extensive(state, index, edge):
    addr = (*index, edge)
    return np.array([state.reference_length[addr], state.mass[addr], *state.momentum[addr],
                     state.plastic_stretch[addr], state.internal_extension[addr],
                     float(state.temperature[addr]) * float(state.mass[addr])], float)


def integral(previous, initial, env, key, old, new):
    source, _, outgoing = locate(previous, env, key)
    target, _, incoming = locate(initial, env, key)
    cuts = sorted(set(old + new))
    balance = np.zeros((len(new) - 1, 8))
    total = sum(extensive(previous, source, edge) for edge in outgoing)
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        middle = (left + right) / 2
        before = np.searchsorted(old, middle) - 1
        after = np.searchsorted(new, middle) - 1
        retained = 0 <= after < len(incoming)
        if 0 <= before < len(outgoing):
            part = extensive(previous, source, outgoing[before]) * (right - left) / (old[before + 1] - old[before])
            if not retained:
                total -= part
        elif retained:
            part = extensive(initial, target, incoming[after]) * (right - left) / (new[after + 1] - new[after])
            total += part
        if retained:
            balance[after] += part
    return balance, total


@pytest.mark.parametrize('count', [1, 7, 129])
def test_material_direction_and_end_balance(dtype, count):
    previous = make(dtype, count, OLD, capacity=4)
    initial = make(dtype, count, NEW, True)
    actual = batch.restore(previous, initial)
    for field, template in zip(actual, initial, strict=True):
        assert field.dtype == template.dtype and not np.shares_memory(field, template)
    for env in range(count):
        for key in BINDINGS:
            index, nodes, edges = locate(actual, env, key)
            source, old_nodes, _ = locate(previous, env, key)
            expected, total = integral(previous, initial, env, key, OLD[key], NEW[key])
            measured = np.array([extensive(actual, index, edge) for edge in edges], dtype)
            check(measured, expected)
            check(measured.sum(axis=0), total)
            check(actual.temperature[index][edges], expected[:, 7] / expected[:, 1])
            for node, point in zip(nodes, NEW[key], strict=True):
                for output, origin, feed in ((actual.position, previous.position, initial.position),
                                             (actual.velocity, previous.velocity, initial.velocity)):
                    if point in OLD[key]:
                        equal(output[index][node], origin[source][old_nodes[OLD[key].index(point)]])
                    elif OLD[key][0] < point < OLD[key][-1]:
                        check(output[index][node], [np.interp(point, OLD[key], axis)
                                                   for axis in origin[source][old_nodes].T])
                    else:
                        equal(output[index][node], feed[index][node])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_two_frame_restored_loads(dtype, count):
    previous = make(dtype, count, OLD)
    initial = make(dtype, count, NEW, True)
    restored = batch.restore(previous, initial)
    step = (1 + np.arange(count, dtype=dtype) % 7) / 16
    first = batch.run(BINDINGS, restored, step)
    second = batch.run(BINDINGS, first.state, step * 2)
    for frame, response in enumerate((first, second), 1):
        assert response.tension.dtype == response.node_force.dtype == dtype
        equal(response.node_force[restored.node_id < 0], 0)
        equal(response.reaction[~restored.fixed], 0)
        for env in range(count):
            for key, material in BINDINGS.items():
                index, nodes, edges = locate(restored, env, key)
                expected, _ = integral(previous, initial, env, key, OLD[key], NEW[key])
                forces = np.zeros((len(nodes), 3))
                scale = np.zeros_like(forces)
                decay = math.exp(-float(step[env]) * (1 if frame == 1 else 3) / material.relaxation_time)
                for rank, edge in enumerate(edges):
                    row = expected[rank]
                    delta = np.diff(restored.position[index][nodes[rank:rank + 2]].astype(float), axis=0)[0]
                    length = math.sqrt(sum(value ** 2 for value in delta))
                    thermal = material.expansion * (row[7] / row[1] - material.reference_temperature)
                    stretch = max(0, length - row[0] * (1 + thermal) - row[5])
                    history = stretch + (row[6] - stretch) * decay
                    spring = material.stiffness * stretch
                    transient = material.transient_stiffness * (stretch - history)
                    tension = max(0, spring + transient)
                    check(response.state.internal_extension[index][edge], history, steps=frame)
                    check(response.tension[index][edge], tension, spring + abs(transient), frame)
                    vector = tension * delta / length
                    forces[rank] += vector
                    forces[rank + 1] -= vector
                    scale[rank:rank + 2] += abs(vector)
                check(response.node_force[index][nodes], forces, scale, frame)
                check(response.reaction[index][nodes], np.where(restored.fixed[index][nodes, None], -forces, 0),
                      scale, frame)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_selective_initialization(dtype, count):
    state = make(dtype, count, OLD)
    initial = make(dtype, count, NEW, True)
    for selected in (np.arange(count) % 3 == 0, np.zeros(count, bool), np.ones(count, bool)):
        result = batch.reset(state, initial, selected)
        for output, old, fresh in zip(result, state, initial, strict=True):
            equal(output[selected], fresh[selected])
            equal(output[~selected], old[~selected])
            assert not np.shares_memory(output, old) and not np.shares_memory(output, fresh)


@pytest.mark.parametrize('error', ['duplicate cable', 'duplicate node', 'repeated arc', 'direction', 'nan', 'anchor'])
def test_invalid_last_row_atomic(dtype, error):
    previous = make(dtype, 7, OLD)
    initial = make(dtype, 7, NEW, True)
    index, nodes, _ = locate(initial, 6, 17)
    if error == 'duplicate cable':
        initial.cable_id[index] = 8
    elif error == 'duplicate node':
        initial.node_id[index][nodes[2]] = initial.node_id[index][nodes[1]]
    elif error == 'repeated arc':
        initial.arc[index][nodes[2]] = initial.arc[index][nodes[1]]
    elif error == 'direction':
        initial.reverse[index] = not initial.reverse[index]
    elif error == 'nan':
        initial.arc[index][nodes[2]] = np.nan
    else:
        initial.fixed[index][nodes[0]] = False
    snapshot = [field.tobytes() for field in previous + initial]
    with pytest.raises(ValueError):
        batch.restore(previous, initial)
    assert [field.tobytes() for field in previous + initial] == snapshot


def test_empty_new_and_disjoint(dtype):
    previous = make(dtype, 7, {8: [0, 1], 12: [], 17: [0]})
    initial = make(dtype, 7, {8: [2, 3], 12: [1, 2], 17: [0, 1], 30: [0, 1]}, True)
    result = batch.restore(previous, initial)
    for field, fresh in zip(result[7:], initial[7:], strict=True):
        equal(field, fresh)
    for env in range(7):
        for key in (8, 12, 30):
            index, _, _ = locate(result, env, key)
            equal(result.position[index], initial.position[index])
            equal(result.velocity[index], initial.velocity[index])
    empty = make(dtype, 7, {})
    assert not batch.run({}, batch.restore(previous, empty), 0).tension.size


def test_real_remesh_and_reel_back(dtype):
    previous = make(dtype, 1, {8: [0, 2, 4]}, capacity=5)
    material = cable_remesh.Material(*(value[:, 0] for value in previous[7:12]))
    mesh = cable_remesh.CableMesh(previous.arc[:, 0], previous.node_id[:, 0], previous.fixed[:, 0],
                                  np.array([101]), material)
    for length, spacing in ((4, 1), (3, 2)):
        remap = cable_remesh.run(mesh, length, spacing, cable_remesh.Material(1, 1, [0, 0, 0], 0, 0))
        mesh = remap.mesh
        points = mesh.arc[0, remap.node_valid[0]].tolist()
        target = make(dtype, 1, {8: points}, capacity=5)
        target.node_id[:, 0] = mesh.node_id
        previous = batch.restore(previous, target)
        for output, expected in zip(previous[7:12], mesh.material, strict=True):
            equal(output[:, 0], expected)
        equal(previous.node_id[:, 0], mesh.node_id)


def test_transport_both_feeds(dtype):
    previous = make(dtype, 1, {8: [0, 1, 3]}, capacity=3)
    initial = make(dtype, 1, {8: [-1, 2, 5]}, capacity=3)
    inflow = cable_material_transport.Inflow(initial.mass[:, 0] / 3,
                                            initial.momentum[:, 0] / initial.mass[:, 0, :, None],
                                            np.ones((2, 1)), initial.temperature[:, 0])
    transported = cable_material_transport.run([1, 2], previous.mass[:, 0], previous.momentum[:, 0],
                                               np.ones((2, 1)), previous.temperature[:, 0], [1], inflow, [3, 3])
    result = batch.restore(previous, initial)
    check(result.mass[:, 0], transported.mass)
    check(result.momentum[:, 0], transported.momentum)
    check(result.temperature[:, 0], transported.scalar)


def test_sparse_identity_and_new_anchor(dtype):
    previous = make(dtype, 7, OLD)
    initial = make(dtype, 7, dict(reversed(list(OLD.items()))), True)
    for env in range(7):
        target, nodes, _ = locate(initial, env, 8)
        initial.fixed[target][nodes[-1]] = True
    result = batch.restore(previous, initial)
    for env in range(7):
        for key in BINDINGS:
            source, _, old_edges = locate(previous, env, key)
            target, nodes, edges = locate(result, env, key)
            for field, origin in zip(result[7:], previous[7:], strict=True):
                equal(field[target][edges], origin[source][old_edges])
            for node in nodes:
                old_slot, = np.flatnonzero(previous.node_id[source] == result.node_id[target][node])
                for field, origin, feed in zip(result[5:7], previous[5:7], initial[5:7], strict=True):
                    expected = feed[target][node] if key == 8 and node == nodes[-1] else origin[source][old_slot]
                    equal(field[target][node], expected)


FIRST = 2**60 + 17
SECOND = FIRST + 2**21
THIRD = 17
MATERIALS = {SECOND: numpy_ref.Binding(1.5, 0.5, 0.7, 0.001, 25), THIRD: numpy_ref.Binding(2, 1, 1.5),
             FIRST: numpy_ref.Binding(2.5, 1.25, 0.35, 0.002, 16)}
BASE = ((FIRST, [0, 1, 2, 4]), (SECOND, [-1, 0.5, 2]))
SPLIT = ((SECOND, [-2, 0, 1, 3]), (FIRST, [0, 0.5, 1, 1.75, 3, 4]))
MERGE = ((FIRST, [0, 3.5]), (SECOND, [0, 2]))


def _snapshot(count, grids, frame):
    state = numpy_ref.empty(count, 2, 6, np.float32)
    for field in (state.arc, *state[5:]):
        field.fill(np.nan)
    for env in range(count):
        for column, (key, cuts) in enumerate(grids):
            index = env, (column + env) % 2
            reverse = bool((env + frame + (key == SECOND)) % 2)
            state.cable_id[index] = key
            state.reverse[index] = reverse
            slots = np.arange(len(cuts))
            if frame and len(slots) < 6:
                slots[1:] += 6 - len(slots)
            nodes = slots[::-1] if reverse else slots
            for rank, (slot, arc) in enumerate(zip(nodes, cuts, strict=True)):
                state.node_id[index][slot] = 2**61 + 100 * env + 10 * frame + rank
                state.fixed[index][slot] = key == FIRST and arc == 0
                state.arc[index][slot] = arc
                state.position[index][slot] = [1.5 * arc + frame / 4, arc / 2 + env / 32, column + arc / 4]
                state.velocity[index][slot] = [env + frame, arc**2, column - rank]
                if state.fixed[index][slot] and frame == 0:
                    state.velocity[index][slot, 1] = -0.
            for rank, slot in enumerate(slots[:-1][::-1] if reverse else slots[:-1]):
                width = cuts[rank + 1] - cuts[rank]
                total = width * (1 + rank + env % 5 + 2 * frame + column)
                state.reference_length[index][slot] = width * (2 if key == SECOND else 0.8) + total / 128
                state.mass[index][slot] = total if key != THIRD else 0
                state.momentum[index][slot] = [total / 2, -total, width * env / 8]
                state.plastic_stretch[index][slot] = total / 256
                state.internal_extension[index][slot] = total / 32
                state.temperature[index][slot] = 16 + 4 * rank + env / 8 + frame
    return state


def _fractions(previous, initial, retain):
    result = np.zeros((*initial.arc.shape, *previous.arc.shape[1:]), np.float32)
    for env, slot in np.ndindex(initial.cable_id.shape):
        key = initial.cable_id[env, slot]
        if key < 0 or not retain[env]:
            continue
        for source in np.flatnonzero(previous.cable_id[env] == key):
            old = np.flatnonzero(previous.node_id[env, source] >= 0)
            new = np.flatnonzero(initial.node_id[env, slot] >= 0)
            for start, end in zip(new[:-1], new[1:], strict=True):
                left, right = sorted(initial.arc[env, slot, [start, end]])
                for first, last in zip(old[:-1], old[1:], strict=True):
                    low, high = sorted(previous.arc[env, source, [first, last]])
                    length = max(0, min(high, right) - max(low, left))
                    result[env, slot, start, source, first] = length / (high - low)
    return result


def _bits(got, want):
    if got.dtype == np.float32:
        got, want = got.view(np.uint32), want.view(np.uint32)
    equal(got, want)


def _check(name, got, want, scale=None, steps=1):
    assert got.shape == want.shape and got.dtype == want.dtype
    if got.dtype != np.float32 or name == 'arc':
        _bits(got, want)
        return 0.
    finite = np.isfinite(want)
    equal(np.isfinite(got), finite)
    _bits(got[~finite], want[~finite])
    ref = want[finite].astype(float)
    magnitude = np.abs(ref) if scale is None else scale[finite].astype(float)
    bound = 16 * np.finfo(np.float32).eps * steps * (1 + magnitude)
    ratio = np.max(np.abs(got[finite] - ref) / bound, initial=0.)
    assert ratio <= 1, (name, ratio)
    return ratio


def _compare(actual, previous, initial, selected, reset, dt, frame, device_input):
    restored = numpy_ref.reset(numpy_ref.restore(previous, initial), initial, reset)
    expected = numpy_ref.run(MATERIALS, restored, dt)
    fractions = _fractions(previous, initial, selected & ~reset)
    peak = _check('fractions', actual.fractions, fractions)
    equal(actual.fractions == 0, fractions == 0)
    for got, want in ((actual.restored, restored), (actual.state, expected.state)):
        want = numpy_ref.reset(want, previous, ~selected)
        for name, value, ref in zip(want._fields, got, want, strict=True):
            peak = max(peak, _check(name, value, ref))
            _bits(value[~selected], getattr(device_input, name)[~selected])
            if got is actual.restored:
                _bits(value[reset], ref[reset])
        for value, ref in ((got.position, want.position), (got.velocity, want.velocity)):
            _bits(value[want.fixed], ref[want.fixed])
    scale = np.zeros_like(expected.node_force, dtype=float)
    for index in np.ndindex(restored.cable_id.shape):
        nodes = np.flatnonzero(restored.node_id[index] >= 0)
        delta = np.diff(restored.position[index][nodes].astype(float), axis=0)
        norms = np.linalg.norm(delta, axis=1, keepdims=True)
        direction = np.divide(delta, norms, out=np.zeros_like(delta), where=norms != 0)
        loads = np.abs(direction * expected.tension[index][nodes[:-1], None])
        scale[index][nodes[:-1]] += loads
        scale[index][nodes[1:]] += loads
    for name, value, ref in zip(expected._fields[1:], actual[2:5], expected[1:], strict=True):
        ref[~selected] = 0
        equal(value[~selected], 0)
        if name == 'reaction':
            equal(value[~restored.fixed], 0)
        if name == 'tension':
            equal(value[ref == 0], 0)
        peak = max(peak, _check(name, value, ref, None if name == 'tension' else scale, frame))
    return numpy_ref.reset(expected.state, previous, ~selected)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.cable.core.cable_batch_state import kernel as device

    return device.build(2, 6, 3)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.cable.core.cable_batch_state import kernel as device

    folders = iter(range(100))

    def execute(program, data):
        chunks = []
        for args in program.batches(data):
            if request.param == 'nki':
                outputs = program.simulate_batch(*args)
            else:
                from nki import _config

                from tests.support import compiled
                from tests.support.chip_probe import resources

                folder = tmp_path / str(next(folders))
                folder.mkdir()
                with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                    path, outputs = compiled.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
                assert Path(path).stat().st_size > 0
                report = resources(folder)
                assert 0 < report['sbuf_bytes_per_partition'] <= device._conv.CAPACITY
                assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            chunks.append(outputs)
        fields = {}
        for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
            host = getattr(data, name)
            values = np.concatenate(parts).reshape(-1, *host.shape[1:])
            assert values.dtype == host.dtype
            _bits(values[data.nenv:], np.broadcast_to(values[0], values[data.nenv:].shape))
            fields[name] = values[:data.nenv]
        return data.replace(**fields)
    return execute


@pytest.mark.simulator
@pytest.mark.parametrize(('count', 'first', 'second'), [
    (1, SPLIT, MERGE), (7, MERGE, SPLIT), (7, BASE, BASE),
    (1, ((FIRST, [0, 1.3, 3.6, 5.5]), (SECOND, [-3, 4])), BASE),
    (7, ((THIRD, [0, 1, 2]),), ((THIRD, [0, 0.5, 2]), (SECOND, [3, 4]))),
    (1, ((FIRST, [0]), (SECOND, [])), MERGE), (7, (), SPLIT),
    (7, ((FIRST, [0, 1, 2, 4]), (SECOND, [3, 4, 5])), MERGE), (129, SPLIT, BASE),
], ids=['split', 'merge', 'reverse', 'payout', 'new', 'singleton', 'empty', 'disjoint', 'tail'])
def test_two_frames(launch, kernel, count, first, second):
    from neuron_sim.cable.core.cable_batch_state import kernel as device

    previous = reference = _snapshot(count, BASE, 0)
    rows = np.arange(count)
    for frame, grids in enumerate((first, second), 1):
        initial = _snapshot(count, grids, frame)
        if frame == 2:
            initial.fixed[initial.arc == 1] = True
        selected = rows % 7 != frame + 2
        reset = rows % 7 == frame
        if count == 129:
            selected[-1], reset[-1] = True, frame == 1
        dt = np.asarray(0.03 * frame + rows / 1024, np.float32)
        data = device.bind(MATERIALS, previous, initial, dt, selected=selected, reset=reset)
        actual = device.unpack(launch(kernel, data), initial)
        if frame == 2:
            _compare(actual, previous, initial, selected, reset, dt, 1, previous)
        reference = _compare(actual, reference, initial, selected, reset, dt, frame, previous)
        previous = actual.state


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['claim', 'stale', 'tail'])
def test_detect_fault(launch, monkeypatch, fault):
    from neuron_sim.cable.core.cable_batch_state import kernel as device

    count = 129 if fault == 'tail' else 1
    previous, initial = _snapshot(count, BASE, 0), _snapshot(count, SPLIT, 1)
    if fault == 'claim':
        original = device._match

        def wrong(cx, target, source):
            if source.shape[1] == 8:
                return device._pair(cx, 'eq', target.cols(0), source.cols(0))
            return original(cx, target, source)

        monkeypatch.setattr(device, '_match', wrong)
    elif fault == 'stale':
        original = device._relax

        def stale(cx, extension):
            history = cx.fields['internal_extension']
            tension = original(cx, extension)
            cx.fields['internal_extension'] = history
            return tension

        monkeypatch.setattr(device, '_relax', stale)
    else:
        original = device._conv.Kernel.batches

        def crossed(program, data):
            for index, args in enumerate(original(program, data)):
                if index:
                    for field in args:
                        field[0] = field[1]
                yield args

        monkeypatch.setattr(device._conv.Kernel, 'batches', crossed)
    program = device.build(2, 6, 3)
    output = launch(program, device.bind(MATERIALS, previous, initial, 0.1))
    actual = device.unpack(output, initial)
    with pytest.raises(AssertionError):
        _compare(actual, previous, initial, np.ones(count, bool), np.zeros(count, bool), 0.1, 1, previous)
