"""Dynamic distance networks checked against variable-length scalar edge lists.

Independent multi-frame launches, including physical-memory compiler replay.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import EdgeHistory, pbd_dynamic_topology
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _case(dtype, nenv=1, capacity=5):
    rng = np.random.default_rng(301)
    shape = (nenv, 6, 3)
    slots = (nenv, capacity)
    return dict(timestep=dtype(0.25), position=rng.uniform(-1, 1, shape).astype(dtype),
                velocity=rng.uniform(-0.2, 0.2, shape).astype(dtype),
                acceleration=rng.uniform(-0.5, 0.5, shape).astype(dtype),
                inv_mass=np.tile(np.array([0, 1, 2, 0.5, 1, 3], dtype), (nenv, 1)),
                valid=np.ones(shape[:2], bool), endpoints=np.full(slots + (2,), -99, np.int32),
                edge_id=np.full(slots, -1, np.int64), constraint_valid=np.zeros(slots, bool),
                rest_length=rng.uniform(0.4, 1.3, slots).astype(dtype),
                compliance=rng.uniform(0.01, 0.1, slots).astype(dtype), iterations=3)


def _frame(inputs, rows):
    inputs['constraint_valid'].fill(False)
    for env, links in enumerate(rows):
        for slot, identity, left, right in links:
            inputs['constraint_valid'][env, slot] = True
            inputs['edge_id'][env, slot] = identity
            inputs['endpoints'][env, slot] = left, right


def _reference(inputs, env, prior):
    dt = float(inputs['timestep'])
    valid = inputs['valid'][env]
    mass = inputs['inv_mass'][env].tolist()
    start = inputs['position'][env].tolist()
    velocity = inputs['velocity'][env].tolist()
    acceleration = inputs['acceleration'][env].tolist()
    points = [[0.] * 3 for _ in start]
    recovered = np.zeros((len(start), 3))
    for node, enabled in enumerate(valid):
        if enabled:
            points[node] = start[node].copy()
            if mass[node]:
                for axis in range(3):
                    points[node][axis] += dt * (velocity[node][axis] + dt * acceleration[node][axis])
    predicted = np.array(points)
    edges, tension = [], []
    neighbors = [[] for _ in start]
    for slot, enabled in enumerate(inputs['constraint_valid'][env]):
        if not enabled:
            continue
        left, right = inputs['endpoints'][env, slot].tolist()
        if valid[left] and valid[right]:
            key = (int(inputs['edge_id'][env, slot]), left, right)
            for node in (left, right):
                neighbors[node].append(len(edges))
            edges.append((slot, key))
            tension.append(-prior.get(key, 0.))
    initial = [-value for value in tension]
    for _ in range(inputs['iterations']):
        for index, (slot, (_, left, right)) in enumerate(edges):
            distance = math.dist(points[left], points[right])
            total = mass[left] + mass[right]
            if not distance or not total:
                continue
            softness = float(inputs['compliance'][env, slot]) / dt**2
            stretch = distance - float(inputs['rest_length'][env, slot])
            pull = (stretch - softness * tension[index]) / (total + softness)
            tension[index] += pull
            for axis in range(3):
                shift = (points[right][axis] - points[left][axis]) * pull / distance
                points[left][axis] += mass[left] * shift
                points[right][axis] -= mass[right] * shift
    for node in range(len(points)):
        if valid[node] and mass[node]:
            for axis in range(3):
                recovered[node, axis] = (points[node][axis] - start[node][axis]) / dt
    return edges, neighbors, initial, -np.array(tension), predicted, np.array(points), recovered


def _reference_check(inputs, prior):
    snapshots = [(array, array.copy()) for array in (*inputs.values(), *inputs.get('previous', ()))
                 if isinstance(array, np.ndarray)]
    with np.errstate(all='raise'):
        result = pbd_dynamic_topology(**inputs)
    for array, snapshot in snapshots:
        np.testing.assert_array_equal(array, snapshot, strict=True)
    dtype = inputs['position'].dtype
    history = result.history
    maximum = 0.
    next_prior = []
    for env, old in enumerate(prior):
        edges, neighbors, initial, final, predicted, points, speeds = _reference(inputs, env, old)
        count = len(edges)
        assert result.count[env] == count
        assert result.source_slot[env, :count].tolist() == [slot for slot, _ in edges]
        assert history.edge_id[env, :count].tolist() == [key[0] for _, key in edges]
        assert history.endpoints[env, :count].tolist() == [list(key[1:]) for _, key in edges]
        assert result.node_offsets[env].tolist() == np.cumsum([0, *map(len, neighbors)]).tolist()
        assert result.incident_edges[env, :2 * count].tolist() == [edge for row in neighbors for edge in row]
        assert np.all(result.incident_edges[env, 2 * count:] == -1)
        for field in (result.source_slot, history.edge_id, history.endpoints):
            assert np.all(field[env, count:] == -1)
        assert result.migrated.dtype == dtype
        assert result.migrated[env, :count].tolist() == initial
        assert np.all(result.migrated[env, count:] == 0)
        assert np.all(history.multiplier[env, count:] == 0)
        for actual, expected in ((result.predicted_position[env], predicted), (result.position[env], points),
                                 (result.velocity[env], speeds), (history.multiplier[env, :count], final)):
            assert actual.dtype == dtype
            limit = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
            ratio = np.max(np.abs(actual - expected) / limit, initial=0.)
            assert ratio <= 1
            maximum = max(maximum, ratio)
        stationary = ~inputs['valid'][env] | (inputs['inv_mass'][env] == 0)
        assert result.position[env, stationary].tobytes() == predicted[stationary].astype(dtype).tobytes()
        assert np.all(result.velocity[env, stationary] == 0)
        next_prior.append({key: float(history.multiplier[env, index]) for index, (_, key) in enumerate(edges)})
    inputs.update(position=result.position, velocity=result.velocity, previous=history)
    return result, next_prior


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 4])
def test_changing_network(dtype, nenv, iterations):
    inputs = _case(dtype, nenv)
    inputs['iterations'] = iterations
    inputs['valid'][1::3, 4] = False
    inputs['inv_mass'][2::4, 3] = 0
    inputs['compliance'][::2, 2] = 0
    frames = [
        [(0, 10, 0, 1), (2, 20, 1, 2), (4, 30, 2, 3)],
        [(0, 11, 0, 1), (1, 30, 2, 3), (3, 40, 1, 4)],
        [(0, 11, 1, 0), (1, 30, 1, 3), (2, 20, 1, 2), (3, 40, 1, 4), (4, 50, 0, 3)],
        [(1, 20, 1, 2), (2, 40, 1, 4), (4, 30, 1, 3)],
        [],
    ]
    prior = [{} for _ in range(nenv)]
    for frame in range(6):
        _frame(inputs, [frames[(env + frame) % len(frames)] for env in range(nenv)])
        _, prior = _reference_check(inputs, prior)


def test_migration_by_key_not_slot(dtype):
    inputs = _case(dtype)
    inputs['iterations'] = 0
    keys = [(2**55, 0, 1), (2**55 + 1, 1, 2), (7, 1, 3), (8, 3, 4)]
    values = [2., -3., 4., -5.]
    inputs['previous'] = EdgeHistory(np.array([[key[0] for key in keys]]),
                                     np.array([[key[1:] for key in keys]]), np.array([values], dtype))
    _frame(inputs, [[(0, 2**55 + 1, 1, 2), (1, 2**55, 0, 1), (2, 9, 1, 3), (3, 8, 4, 3)]])
    result, prior = _reference_check(inputs, [dict(zip(keys, values, strict=True))])
    np.testing.assert_array_equal(result.history.multiplier, [[-3, 2, 0, 0, 0]])
    _frame(inputs, [[(1, 2**55, 0, 1)]])
    _, prior = _reference_check(inputs, prior)
    _frame(inputs, [[(0, 2**55 + 1, 1, 2), (4, 2**55, 0, 1)]])
    result, _ = _reference_check(inputs, prior)
    np.testing.assert_array_equal(result.migrated, [[0, 2, 0, 0, 0]])


def test_shared_updates_with_history(dtype):
    inputs = _case(dtype)
    for name in ('position', 'velocity', 'acceleration'):
        inputs[name].fill(0)
    inputs['position'][0, :3, 0] = [0, 4, 6]
    inputs['inv_mass'].fill(1)
    inputs['rest_length'].fill(1)
    inputs['compliance'].fill(0.125)
    inputs['iterations'] = 1
    _frame(inputs, [[(1, 7, 0, 1), (4, 8, 1, 2)]])
    inputs['previous'] = EdgeHistory(np.array([[7]]), np.array([[[0, 1]]]), np.array([[-0.5]], dtype))
    result, _ = _reference_check(inputs, [{(7, 0, 1): -0.5}])
    np.testing.assert_array_equal(result.position[0, :3, 0], [0.5, 3.875, 5.625])
    np.testing.assert_array_equal(result.history.multiplier[0, :2], [-1, -0.375])
    np.testing.assert_array_equal(result.velocity[0, :3, 0], [2, -0.5, -1.5])


@pytest.mark.parametrize('mode', ['disabled', 'empty', 'invalid', 'coincident', 'fixed'])
def test_no_projection(dtype, mode):
    inputs = _case(dtype, capacity=0 if mode == 'empty' else 1)
    if mode not in ('empty', 'disabled'):
        _frame(inputs, [[(0, 2, 0, 1)]])
    if mode == 'invalid':
        inputs['valid'][0, 1] = False
    if mode in ('invalid', 'disabled'):
        inputs['rest_length'].fill(np.nan)
        inputs['compliance'].fill(np.inf)
    if mode == 'fixed':
        inputs['inv_mass'][0, 1] = 0
    if mode == 'coincident':
        inputs['position'][0, 1] = inputs['position'][0, 0]
        inputs['velocity'][0, 1] = inputs['acceleration'][0, 1] = 0
    inputs['previous'] = EdgeHistory(np.array([[2]]), np.array([[[0, 1]]]), np.array([[3]], dtype))
    result, _ = _reference_check(inputs, [{(2, 0, 1): 3.}])
    assert result.position.tobytes() == result.predicted_position.tobytes()
    assert result.migrated.tobytes() == result.history.multiplier.tobytes()


@pytest.mark.parametrize('old', [False, True])
def test_reject_duplicate_id(dtype, old):
    inputs = _case(dtype, 2)
    _frame(inputs, [[(0, 2, 0, 1)], [(1, 2, 3, 4), (4, 2, 0, 2)]])
    if old:
        inputs['previous'] = EdgeHistory(inputs['edge_id'], inputs['endpoints'], np.zeros((2, 5), dtype))
        inputs['constraint_valid'].fill(False)
    with pytest.raises(ValueError, match='duplicate'):
        pbd_dynamic_topology(**inputs)


@pytest.mark.parametrize('field,value', [('endpoints', -1), ('endpoints', 6), ('edge_id', -1),
                                         ('rest_length', np.nan), ('compliance', -1)])
def test_bad_active_slot(dtype, field, value):
    inputs = _case(dtype)
    _frame(inputs, [[(1, 1, 0, 1)]])
    inputs[field][0, 1] = value
    with pytest.raises(ValueError):
        pbd_dynamic_topology(**inputs)


ID = 2**55
CHAIN = [(0, ID, 0, 1), (2, ID + 1, 1, 2)]
FULL = [*CHAIN, (1, 18, 1, 3)]
CASES = [
    ('replace', 1, [CHAIN, [(0, ID + 2, 0, 1), CHAIN[1]]]),
    ('move', 7, [FULL, [(0, ID + 1, 1, 2), (1, ID, 0, 1)]]),
    ('rewire', 7, [FULL, [(0, ID, 0, 2), (1, 18, 3, 1), CHAIN[1]]]),
    ('reconnect', 1, [CHAIN, [], CHAIN]),
    ('tail', 129, [FULL, CHAIN, [(1, 18, 1, 3), (2, ID, 0, 1)]]),
    ('degenerate', 7, [[(1, 7, 0, 3), (2, 8, 2, 2)], FULL]),
    ('isolated', 7, [[], [(2, 8, 1, 4)], []]),
    ('empty', 1, [CHAIN, []]),
    ('hand_chain', 1, [CHAIN]),
    ('zero_rounds', 7, [FULL, [(2, ID, 0, 1), (0, 18, 3, 1)]]),
]


def _compile(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return outputs, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from neuron_sim.pbd.scheduling.pbd_dynamic_topology import kernel as device

    kernels, compiled = {}, {}

    def run(inputs):
        model, data = device.bind(**inputs)
        if model not in kernels:
            kernels[model] = device.build(model)
        kernel = kernels[model]
        batches = []
        for args in kernel.batches(data):
            if request.param == 'nki':
                result = kernel.simulate_batch(*args)
            elif model not in compiled:
                result, compiled[model] = _compile(kernel, args, tmp_path_factory.mktemp('topology'))
            else:
                result = compiled[model](*args)
            for index in (0, 1, 2, 3, 5):
                np.testing.assert_array_equal(result[index], result[index].astype(np.int64))
            batches.append(result)
        assert len(batches) == (data.nenv + 127) // 128
        return device.unpack(batches, data.nenv, data.capacity)

    return run


def _inputs(name, nenv):
    rng = np.random.default_rng(130)
    shape = (nenv, 5, 3)
    slots = (nenv, 3)
    mass = np.tile(np.array([0, 1, 2, .5, 1], np.float32), (nenv, 1))
    valid = np.ones(mass.shape, bool)
    if name == 'degenerate':
        mass[:, 3] = 0
    if name == 'tail':
        valid[1::3, 3] = False
        valid[2::5, 2] = False
    data = dict(timestep=.5, iterations=0 if name == 'zero_rounds' else 2,
                position=rng.uniform(-1, 1, shape).astype(np.float32),
                velocity=rng.uniform(-.2, .2, shape).astype(np.float32),
                acceleration=rng.uniform(-.25, .25, shape).astype(np.float32), inv_mass=mass, valid=valid,
                rest_length=rng.uniform(.4, 1.2, slots).astype(np.float32),
                compliance=rng.uniform(.02, .2, slots).astype(np.float32),
                constraint_valid=np.zeros(slots, bool), edge_id=np.full(slots, -1, np.int64),
                endpoints=np.full((*slots, 2), -99, np.int32))
    if name == 'zero_rounds':
        data['previous'] = EdgeHistory(np.tile([18, ID, ID + 1], (nenv, 1)),
                                       np.tile([[1, 3], [0, 1], [1, 2]], (nenv, 1, 1)),
                                       np.tile(np.array([2, -3, 4], np.float32), (nenv, 1)))
    if name == 'move':
        data['compliance'][:, 1] = 0
    if name == 'hand_chain':
        for field in ('position', 'velocity', 'acceleration', 'compliance'):
            data[field].fill(0)
        data['position'][0, :3, 0] = [0, 4, 6]
        mass.fill(1)
        data['rest_length'].fill(1)
    return data


def _kernel_check(actual, expected, inputs):
    for field in ('count', 'source_slot', 'node_offsets', 'incident_edges'):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), err_msg=field)
    np.testing.assert_array_equal(actual.history.edge_id, expected.history.edge_id)
    np.testing.assert_array_equal(actual.history.endpoints, expected.history.endpoints)
    np.testing.assert_array_equal(actual.migrated, expected.migrated)
    unused = actual.source_slot < 0
    np.testing.assert_array_equal(actual.history.multiplier[unused], 0.)
    stationary = ~inputs['valid'] | (inputs['inv_mass'] == 0)
    np.testing.assert_array_equal(actual.position[stationary], expected.position[stationary])
    np.testing.assert_array_equal(actual.velocity[stationary], 0.)
    for field in ('predicted_position', 'position', 'velocity', 'multiplier'):
        left, right = (result.history.multiplier if field == 'multiplier' else getattr(result, field)
                       for result in (actual, expected))
        assert left.dtype == right.dtype == np.float32
        assert left.shape == right.shape
        if not left.size:
            continue
        error = np.abs(left.astype(np.float64) - right)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(right.astype(np.float64))))
        assert ratio.max() <= 1., field


@pytest.mark.parametrize(('name', 'nenv', 'frames'), CASES, ids=[case[0] for case in CASES])
def test_frames(launch, name, nenv, frames):
    inputs = _inputs(name, nenv)
    for frame, links in enumerate(frames):
        if name == 'empty' and frame == 1:
            for field in ('edge_id', 'endpoints', 'constraint_valid', 'rest_length', 'compliance'):
                inputs[field] = inputs[field][:, :0]
        inputs['constraint_valid'].fill(False)
        for slot, identity, left, right in links:
            inputs['edge_id'][:, slot] = identity
            inputs['endpoints'][:, slot] = left, right
            inputs['constraint_valid'][:, slot] = True
        if name == 'tail':
            inputs['constraint_valid'][frame::4, 0] = False
        actual = launch(inputs)
        expected = pbd_dynamic_topology(**inputs)
        _kernel_check(actual, expected, inputs)
        if name == 'hand_chain':
            target = np.array([2.125, 3.4375, 4.4375])
            assert np.all(np.abs(actual.position[0, :3, 0] - target) <= 16 * np.finfo(np.float32).eps * (1 + target))
        if frame == 1 and name in ('replace', 'rewire'):
            assert not actual.migrated[:, 0].any()
            assert actual.migrated[:, -1 if name == 'rewire' else 1].any()
        if name == 'reconnect' and frame == 2:
            assert not actual.migrated.any()
        inputs.update(position=actual.position, velocity=actual.velocity, previous=actual.history)
