import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.pbd_rigid.pbd_rigid_restore import restore
from neuron_sim.pbd.core import pbd_step_state as step
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as pbd_rigid_exchange
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history


def _frame(count, dtype, new, released=False):
    nodes = (30, 10, 20) if new else (10, 20, 30)
    edges = ((2, 1), (1, 2), (0, 2)) if new else ((0, 1), (1, 2), (0, 1))
    plan = step.Plan(nodes, edges, mode='frame', iterations=1, warm_start=True)
    scale = np.arange(1, count + 1, dtype=dtype)[:, None]
    position = np.zeros((count, 3, 3), dtype)
    position[..., 0] = scale * np.array([12, 0, 4] if new else [0, 4, 12], dtype)
    ids = np.array([53, 51, 52] if new else [51, 52, 53])
    rest = scale * np.array([2, 1, 3] if new else [1, 3, 2], dtype)
    soft = np.tile(np.array([.25, .5, .25] if new else [.25, .25, .5], dtype), (count, 1))
    mask = np.ones((count, 3), bool)
    enabled = mask.copy()
    if released:
        enabled[::2, 2] = False
    state = step.bind(plan, .25 if new else .5, position, np.zeros_like(position), np.zeros_like(position),
                      np.ones_like(rest), mask, {'distance': (ids, rest, soft, enabled)})
    if new:
        return state
    result = pbd_frame_history(.5, position, np.zeros_like(position), np.zeros_like(position), np.ones_like(rest),
                               rest, soft, plan.endpoints('distance'), mask, enabled, 1, ids)
    return step.commit(state, result)


def _inputs(count=1, dtype=np.float32):
    shape = (count, 3)
    loads = np.arange(1, count * 9 + 1, dtype=dtype).reshape(count, 3, 3)
    old = History(np.array([71, 72, 73]), np.zeros(shape, int), np.array([[10, 20], [20, 30], [10, 20]]),
                  np.array([80, 90, 80]), np.tile(np.array([.25, .75], dtype), (*shape, 1)),
                  np.zeros_like(loads), np.full(shape, .125, dtype), np.ones(shape, bool), loads)
    links = History(np.array([72, 73, 71]), np.zeros(shape, int), np.array([[30, 20], [20, 10], [10, 20]]),
                    np.array([90, 80, 80]), np.tile(np.array([[.75, .25], [.75, .25], [.25, .75]], dtype),
                                                    (count, 1, 1)), np.zeros_like(loads), np.full(shape, .125, dtype),
                    np.ones(shape, bool), np.full_like(loads, np.nan))
    return dict(current=_frame(count, dtype, True), links=links, rigid_id=np.array([90, 80]),
                body_valid=np.ones((count, 2), bool), previous=_frame(count, dtype, False), history=old)


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shared_endpoints_per_connection(count, dtype):
    inputs = _inputs(count, dtype)
    inputs['reset'] = np.arange(count) % 5 == 3
    inputs['links'].generation[1::5, 1] = 1
    inputs['history'].valid[2::5, 2] = False
    inputs['current'].data['distance_id'][4::5, 1] = 99
    result = restore(**inputs)
    result.distance.validate()
    data = result.distance.data
    assert_array_equal(result.bindings, [[2, 0], [1, 2], [1, 2]])
    assert_array_equal(result.body_id, [0, 1, 1])
    assert_array_equal(result.history.node_id, [[20, 30], [10, 20], [10, 20]])
    assert_array_equal(result.history.weights, np.tile([.25, .75], (count, 3, 1)))
    assert_array_equal(data['position'], inputs['current'].data['position'])
    assert_array_equal(data['initial_multiplier'], 0)
    for env in range(count):
        reset = env % 5 == 3
        for target, source in enumerate((2, 0, 1)):
            live = not reset and not (target == 1 and env % 5 == 4)
            assert data['history_slot'][env, target] == (source if live else -1)
            assert data['history_valid'][env, target] == live
            assert data['history_multiplier'][env, target] == ((-.5, -1, -2)[target] * (env + 1) if live else 0)
            assert data['history_compliance'][env, target] == ((.5, .25, .25)[target] if live else 0)
        assert data['history_timestep'][env] == (0 if reset else .5)
        for target, source in enumerate((1, 2, 0)):
            live = not reset and not (target == 1 and env % 5 in (1, 2))
            assert result.claimed_slot[env, target] == (source if live else -1)
            assert result.history.valid[env, target] == live
            expected = 9 * env + 3 * source + np.arange(1, 4)
            assert_array_equal(result.history.multiplier[env, target], expected if live else 0)


@pytest.mark.parametrize('field,value', [('link_id', 99), ('rigid_id', 80), ('node_id', [10, 20]),
                                         ('generation', 3), ('weights', [.25, .75]), ('local_anchor', [1, 0, 0]),
                                         ('compliance', .25), ('valid', False)])
def test_replaced_joint_only(field, value):
    inputs = _inputs()
    array = getattr(inputs['links'], field)
    array[0 if field in ('link_id', 'rigid_id', 'node_id') else (0, 0)] = value
    result = restore(**inputs)
    assert_array_equal(result.claimed_slot, [[-1, 2, 0]])
    assert_array_equal(result.history.multiplier, [[[0, 0, 0], [7, 8, 9], [1, 2, 3]]])
    assert_array_equal(result.distance.data['history_slot'], [[2, 0, 1]])


@pytest.mark.parametrize('field,value', [('id', 66), ('rest', 3), ('compliance', 0), ('valid', False)])
def test_replaced_distance_only(field, value):
    inputs = _inputs()
    inputs['current'].data['distance_' + field][0, 0] = value
    result = restore(**inputs)
    assert_array_equal(result.distance.data['history_slot'], [[-1, 0, 1]])
    assert_array_equal(result.distance.data['history_multiplier'], [[0, -1, -2]])
    assert_array_equal(result.claimed_slot, [[1, 2, 0]])


def test_endpoint_masks_and_reactivation():
    inputs = _inputs(2)
    inputs['body_valid'][0, 1] = False
    data = inputs['current'].data
    data['valid'][1, 0] = data['dynamic'][1, 0] = False
    result = restore(**inputs)
    assert_array_equal(result.claimed_slot, [[1, -1, -1], [-1, 2, 0]])
    assert_array_equal(result.distance.data['history_slot'], [[2, 0, 1], [2, 0, -1]])
    fresh = _inputs(2)
    fresh['history'] = result.history
    again = restore(**fresh)
    assert_array_equal(again.claimed_slot, [[0, -1, -1], [-1, 1, 2]])
    assert_array_equal(again.history.multiplier[~result.history.valid], 0)


def test_changed_distance_endpoints():
    inputs = _inputs()
    data = inputs['current'].data
    for name in ('distance_id', 'distance_rest', 'distance_compliance'):
        data[name][:] = data[name][:, [2, 1, 0]]
    assert_array_equal(restore(**inputs).distance.data['history_slot'], [[-1, 0, -1]])


def test_reenabled_parallel_distance_starts_cold():
    inputs = _inputs(2)
    inputs['previous'] = _frame(2, np.float32, False, released=True)
    data = restore(**inputs).distance.data
    assert_array_equal(data['history_slot'], [[-1, 0, 1], [2, 0, 1]])
    assert_array_equal(data['history_multiplier'], [[0, -1, -2], [-1, -2, -4]])


def test_deleted_links_cannot_return_from_old_slots():
    inputs = _inputs()
    original = inputs['links']
    inputs['links'] = History(*(field[:1] if name in ('link_id', 'node_id', 'rigid_id') else field[:, :1]
                                for name, field in original._asdict().items()))
    single = restore(**inputs)
    assert_array_equal(single.claimed_slot, [[1]])
    inputs.update(history=single.history, links=original)
    restored = restore(**inputs)
    assert_array_equal(restored.claimed_slot, [[0, -1, -1]])
    assert_array_equal(restored.history.multiplier, [[[4, 5, 6], [0, 0, 0], [0, 0, 0]]])


def test_adjacent_large_generations_are_distinct():
    inputs = _inputs()
    inputs['history'].generation[0, 1] = 2**60
    generation = np.array([[2**60 + 1, 0, 0]], np.uint64)
    inputs['links'] = inputs['links']._replace(generation=generation)
    assert_array_equal(restore(**inputs).claimed_slot, [[-1, 2, 0]])


def test_cold_and_empty_links():
    inputs = _inputs()
    inputs.update(previous=None, history=None)
    result = restore(**inputs)
    assert_array_equal(result.history.multiplier, 0)
    assert_array_equal(result.claimed_slot, -1)
    assert_array_equal(result.distance.data['history_slot'], -1)
    inputs['links'] = History(*(field[:0] if name in ('link_id', 'node_id', 'rigid_id') else field[:, :0]
                                for name, field in inputs['links']._asdict().items()))
    empty = restore(**inputs)
    assert empty.bindings.shape == (0, 2)
    assert empty.history.multiplier.shape == (1, 0, 3)


def test_no_aliases_or_environment_writes():
    inputs = _inputs(2)
    result = restore(**inputs)
    for field in result.history:
        assert not any(np.shares_memory(field, source) for source in (*inputs['links'], *inputs['history']))
    result.history.multiplier[0] = 0
    result.distance.data['history_multiplier'][0] = 0
    assert_array_equal(result.history.multiplier[1, 0], [13, 14, 15])
    assert_array_equal(result.distance.data['history_multiplier'][1], [-1, -2, -4])
    assert_array_equal(inputs['previous'].data['history_multiplier'][0], [-1, -2, -.5])
    assert_array_equal(inputs['current'].data['history_valid'], False)


def test_exchange_does_not_replay_settled_reactions():
    inputs = _inputs(2)
    result = restore(**inputs)
    links = result.history
    points = np.zeros((2, 3, 3), np.float32)
    centers = np.zeros((2, 2, 3), np.float32)
    quat = np.tile(np.array([1, 0, 0, 0], np.float32), (2, 2, 1))
    mass = np.array([[1, 1], [0, 0]], np.float32)
    frame = pbd_rigid_exchange.run(
        .5, points, points, np.zeros((2, 3), np.float32), np.ones((2, 3), bool), centers, quat, centers, quat,
        mass, np.zeros((2, 2, 3, 3), np.float32), inputs['body_valid'], result.bindings, links.weights,
        result.body_id, links.local_anchor, links.compliance, inputs['links'].valid, 1,
        np.array(result.distance.plan.node_id), inputs['rigid_id'], links.link_id, links.generation, links)
    assert_array_equal(frame.previous_multiplier[0], [[4, 5, 6], [7, 8, 9], [1, 2, 3]])
    assert_array_equal(frame.claimed_slot[1], -1)
    assert_array_equal(frame.previous_multiplier[1], 0)
    for field in (frame.multiplier, frame.correction, frame.translation, frame.rotation, frame.velocity,
                  frame.body_velocity, frame.omega):
        assert_array_equal(field, 0)


@pytest.mark.parametrize('problem', ['duplicate', 'unknown', 'mask', 'precision', 'batch'])
def test_invalid_layout(problem):
    inputs = _inputs()
    if problem == 'duplicate':
        inputs['links'].link_id[0] = 71
    elif problem == 'unknown':
        inputs['links'].rigid_id[0] = 100
    elif problem == 'mask':
        inputs['body_valid'] = np.ones((1, 2), int)
    elif problem == 'precision':
        inputs['history'] = _inputs(dtype=np.float64)['history']
    else:
        inputs['history'] = _inputs(2)['history']
    with pytest.raises(ValueError):
        restore(**inputs)
