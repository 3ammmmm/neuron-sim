"""Checkpoint continuations against the standalone PBD reference functions."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.pbd.core import pbd_step_state as ports
from neuron_sim.pbd.core.pbd_restart import restore, save
from neuron_sim.pbd.core.pbd_batch_state import reference as batch
from neuron_sim.pbd.core.pbd_compliant_step.reference import pbd_compliant_step
from neuron_sim.pbd.core.pbd_distance_step.reference import pbd_distance_step
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory, pbd_frame_history
from neuron_sim.pbd.scheduling.pbd_mixed_schedule.reference import ScheduleFamily, pbd_mixed_schedule

FRAME = ports.Plan((10, 20, 30, 40), ((0, 1), (1, 0), (1, 2), (0, 3)), mode='frame',
                   iterations=2, warm_start=True)
PRECISIONS = [np.float32, np.float64]


def scene(count=3, dtype=np.float64):
    def rows(values):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    position = rows([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 3, 0]])
    acceleration = np.zeros_like(position)
    acceleration[:, 1, 2] = np.arange(count) / 128
    distance = (np.array([71, 72, 73, 74]), rows([1, 1, 1.25, 1]), rows([.125, .25, .125, 0]),
                np.ones((count, 4), bool))
    return dict(position=position, velocity=np.zeros_like(position), acceleration=acceleration,
                inv_mass=rows([0, 1, .5, 0]), valid=np.ones((count, 4), bool), timestep=.5,
                families={'distance': distance})


def advance(plan, inputs, history=None):
    nodes = {name: value for name, value in inputs.items() if name != 'families'}
    if plan.mode == 'mixed':
        groups = {name: ScheduleFamily(plan.endpoints(name), *values[1:])
                  for name, values in inputs['families'].items()}
        return pbd_mixed_schedule(**nodes, **groups, schedule=plan.schedule)
    ids, rest, soft, enabled = inputs['families']['distance']
    nodes.update(endpoints=plan.endpoints('distance'), iterations=plan.iterations, rest_length=rest,
                 constraint_valid=enabled)
    if plan.mode == 'distance':
        return pbd_distance_step(**nodes)
    if plan.mode == 'compliant':
        return pbd_compliant_step(**nodes, compliance=soft, substeps=plan.substeps)
    return pbd_frame_history(**nodes, compliance=soft, constraint_id=ids, warm_start=plan.warm_start, history=history)


def resume_frame(bound, reference):
    data, plan = bound.data, bound.plan
    aligned = FrameHistory(data['history_timestep'].max(), data['distance_id'], plan.endpoints('distance'),
                           data['distance_rest'], data['history_compliance'], data['history_valid'],
                           data['history_multiplier'])
    inputs = {name: data[name] for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid')}
    distance = tuple(data['distance_' + key] for key in ('id', 'rest', 'compliance', 'valid'))
    inputs.update(timestep=data['timestep'][0], families={'distance': distance})
    result = advance(plan, inputs, aligned)
    result = result._replace(claimed_slot=np.where(result.claimed_slot >= 0, data['history_slot'], -1))
    for field in ('claimed_slot', 'initial_multiplier', 'predicted_position', 'position', 'velocity'):
        assert_array_equal(getattr(result, field), getattr(reference, field))
    assert_array_equal(result.history.valid, reference.history.valid)
    assert_array_equal(result.history.multiplier, reference.history.multiplier)
    return ports.commit(bound, result)


@pytest.mark.parametrize('dtype', PRECISIONS)
@pytest.mark.parametrize('count', [1, 7, 129])
def test_parallel_edges_and_reactivation(count, dtype):
    inputs = scene(count, dtype)
    ids, rest, soft, enabled = inputs['families']['distance']
    ids = np.tile(ids, (count, 1))
    ids[1::2, :2] = [72, 71]
    inputs['families']['distance'] = ids, rest, soft, enabled
    enabled[1::3, 0] = False
    first = advance(FRAME, inputs)
    snapshot = save(ports.commit(ports.bind(FRAME, **inputs), first))
    assert first.history.multiplier[0, 0] != first.history.multiplier[0, 1]
    assert not first.history.valid[:, 3].any()
    plan = replace(FRAME, distance=((0, 1), (1, 0), (2, 1)))
    new_ids = ids[:, [1, 0, 2]].copy()
    new_ids[1::2, :2] = ids[1::2, :2]
    new_ids[:, 2] = 90
    active = np.ones((count, 3), bool)
    active[::3, 1] = False
    inputs.update(timestep=.25, families={'distance': (new_ids, rest[:, :3], soft[:, :3] * 2, active)})
    reset = np.arange(count) % 5 == 3
    bound = restore(snapshot, plan, **inputs, reset=reset)
    valid = first.history.valid.copy()
    valid[reset] = False
    previous = first.history._replace(valid=valid)
    nodes = {name: np.where(reset[:, None, None], inputs[name], getattr(first, name))
             for name in ('position', 'velocity')}
    second = advance(plan, dict(inputs, **nodes), previous)
    assert_array_equal(bound.data['history_slot'], second.claimed_slot)
    assert_array_equal(bound.data['history_timestep'], np.where(reset, 0, .5))
    assert_array_equal(second.claimed_slot[0], [1, -1, -1])
    output = resume_frame(bound, second)
    active[:] = True
    new_ids[:, 2] = 73
    following = restore(save(output), plan, **inputs)
    third = advance(plan, dict(inputs, position=second.position, velocity=second.velocity), second.history)
    assert_array_equal(third.claimed_slot[0], [0, -1, -1])
    resume_frame(following, third)


def test_zero_multiplier_is_not_a_validity_flag():
    inputs = scene(2)
    _, rest, _, enabled = inputs['families']['distance']
    enabled[:] = False
    enabled[0, 0] = True
    rest[:, 0] = 2
    first = advance(FRAME, inputs)
    assert_array_equal(first.history.multiplier, 0)
    snapshot = save(ports.commit(ports.bind(FRAME, **inputs), first))
    enabled[:, 0] = True
    bound = restore(snapshot, FRAME, **inputs)
    assert_array_equal(bound.data['history_valid'][:, 0], [True, False])
    assert_array_equal(bound.data['history_slot'][:, 0], [0, -1])
    nodes = dict(inputs, position=first.position, velocity=first.velocity)
    resume_frame(bound, advance(FRAME, nodes, first.history))


@pytest.mark.parametrize('count', [0, 3])
def test_no_connections(count):
    inputs = scene(count)
    plan = replace(FRAME, distance=())
    inputs['families']['distance'] = tuple(value[..., :0] for value in inputs['families']['distance'])
    first = advance(plan, inputs)
    snapshot = save(ports.commit(ports.bind(plan, **inputs), first))
    data = restore(snapshot, plan, **inputs).data
    assert_array_equal(data['position'], first.position)
    assert data['history_valid'].shape == (count, 0)


@pytest.mark.parametrize('fault', ['missing', 'scratch', 'slot', 'valid', 'duplicate', 'precision'])
def test_corrupt_checkpoint(fault):
    inputs = scene()
    snapshot = save(ports.commit(ports.bind(FRAME, **inputs), advance(FRAME, inputs)))
    with np.load(BytesIO(snapshot), allow_pickle=False) as archive:
        fields = dict(archive)
    if fault == 'missing':
        del fields['history_valid']
    elif fault == 'scratch':
        fields['distance_multiplier'] = fields['history_multiplier']
    elif fault == 'slot':
        fields['history_slot'][0, 0] = 1
    elif fault == 'valid':
        fields['history_valid'][0, 0] = False
    elif fault == 'duplicate':
        fields['distance_id'][0, 0] = 72
    else:
        fields['history_multiplier'] = fields['history_multiplier'].astype(np.float32)
    stream = BytesIO()
    np.savez(stream, **fields)
    with pytest.raises(ValueError):
        restore(stream.getvalue(), FRAME, **inputs)


@pytest.mark.parametrize('change', ['id', 'rest', 'rigidity', 'pair', 'disabled', 'fixed', 'invalid', 'cold', 'zero'])
def test_incompatible_history(change):
    inputs = scene()
    snapshot = save(ports.commit(ports.bind(FRAME, **inputs), advance(FRAME, inputs)))
    plan = FRAME
    ids, rest, soft, active = inputs['families']['distance']
    if change == 'id':
        ids[0] += 20
    elif change == 'rest':
        rest[:, 0] += .5
    elif change == 'rigidity':
        soft[:, 0] = 0
    elif change == 'pair':
        plan = replace(plan, distance=((0, 2), *FRAME.distance[1:]))
    elif change == 'disabled':
        active[:, 0] = False
    elif change == 'fixed':
        inputs['inv_mass'][:, 1] = 0
    elif change == 'invalid':
        inputs['valid'][:, 0] = False
    elif change == 'cold':
        plan = replace(plan, warm_start=False)
    else:
        plan = replace(plan, iterations=0)
    data = restore(snapshot, plan, **inputs).data
    assert_array_equal(data['history_valid'][:, 0], False)
    assert_array_equal(data['history_slot'][:, 0], -1)
    assert_array_equal(data['history_multiplier'][:, 0], 0)
    assert_array_equal(data['history_valid'][:, 1], change not in ('fixed', 'invalid', 'cold', 'zero'))


@pytest.mark.parametrize('mode', ['distance', 'compliant', 'mixed'])
@pytest.mark.parametrize('dtype', PRECISIONS)
def test_only_node_state_survives(mode, dtype):
    inputs = scene(7, dtype)
    plan = replace(FRAME, mode=mode, warm_start=False, iterations=0 if mode == 'mixed' else 2)
    if mode == 'mixed':
        plan = replace(plan, angle=((0, 1, 2),), area=((0, 1, 2),),
                       schedule=((('distance', 'angle'), ('area',)),))
        for name in ('angle', 'area'):
            inputs['families'][name] = (np.array([71]), np.full((7, 1), .25, dtype), np.full((7, 1), .125, dtype),
                                        np.ones((7, 1), bool))
    first = advance(plan, inputs)
    committed = ports.commit(ports.bind(plan, **inputs), first)
    if mode == 'mixed':
        for name in ports.FAMILIES:
            assert committed.data[name + '_multiplier'].any()
            assert committed.data[name + '_residual'].any()
    snapshot = save(committed)
    with np.load(BytesIO(snapshot), allow_pickle=False) as archive:
        assert not set(archive.files).intersection(ports.SCRATCH)
        assert not any(name.startswith('history_') for name in archive.files)
    committed.data['position'].fill(-1)
    inputs['acceleration'][:, 2, 0] = 1
    bound = restore(snapshot, plan, **inputs)
    for name in ports.FAMILIES:
        assert_array_equal(bound.data[name + '_multiplier'], 0)
        assert_array_equal(bound.data[name + '_residual'], 0)
    assert_array_equal(bound.data['history_valid'], False)
    expected = advance(plan, dict(inputs, position=first.position, velocity=first.velocity))
    actual = advance(plan, dict(inputs, position=bound.data['position'], velocity=bound.data['velocity']))
    ports.check_exchange(bound, ports.commit(bound, actual), expected)
    bound.data['velocity'].fill(-1)
    assert_array_equal(restore(snapshot, plan, **inputs).data['velocity'], first.velocity)


@pytest.mark.parametrize('dtype', PRECISIONS)
def test_batch_migrate_anchors_and_reset(dtype):
    count = 129
    inputs = scene(count, dtype)
    plan = replace(FRAME, mode='batch', warm_start=False)

    def binding():
        ids, rest, soft, _ = inputs['families']['distance']
        return batch.Binding(plan.node_id, inputs['position'][0], inputs['velocity'][0], inputs['inv_mass'][0],
                             ids, plan.distance, rest[0], soft[0])

    first = batch.advance(batch.initialize(binding(), count), .5, inputs['acceleration'], 2)
    snapshot = save(ports.commit(ports.bind(plan, **inputs), first))
    plan = replace(plan, node_id=(30, 20, 10, 50), distance=((0, 1), (1, 2), (2, 1), (1, 3)))
    inputs['position'] = inputs['position'][:, [2, 1, 0, 3]]
    inputs['position'][:, 2, 0] = -.5
    inputs['inv_mass'][:] = [.5, 1, 0, 1]
    inputs['timestep'] = .25
    values = tuple(value[..., [2, 1, 0, 3]] for value in inputs['families']['distance'])
    inputs['families']['distance'] = values
    values[2][:, 1] *= 2
    reset = np.arange(count) % 7 == 2
    migrated = batch.reset(batch.migrate(first.state, binding()), reset)
    bound = restore(snapshot, plan, **inputs, reset=reset)
    data = bound.data
    actual = batch.BatchState(binding(), data['position'], data['velocity'], data['history_multiplier'],
                              data['history_valid'], data['history_timestep'])
    for field in actual._fields[1:]:
        assert_array_equal(getattr(actual, field), getattr(migrated, field))
    assert_array_equal(data['history_slot'][0], [0, -1, 2, -1])
    expected = batch.advance(migrated, .25, inputs['acceleration'], 2)
    result = batch.advance(actual, .25, inputs['acceleration'], 2)
    ports.check_exchange(bound, ports.commit(bound, result), expected)


def test_reject_uncommitted_and_incompatible_targets():
    inputs = scene()
    state = ports.bind(FRAME, **inputs)
    with pytest.raises(ValueError, match='committed'):
        save(state)
    snapshot = save(ports.commit(state, advance(FRAME, inputs)))
    for target in (scene(4), scene(dtype=np.float32)):
        with pytest.raises(ValueError, match='precision'):
            restore(snapshot, FRAME, **target)
    with pytest.raises(ValueError, match='node migration'):
        restore(snapshot, replace(FRAME, node_id=FRAME.node_id[::-1]), **inputs)
    with pytest.raises(ValueError, match='reset'):
        restore(snapshot, FRAME, **inputs, reset=np.zeros(3))


def _npz(**arrays):
    with BytesIO() as stream:
        np.savez(stream, **arrays)
        return stream.getvalue()


@pytest.mark.parametrize('snapshot,match', [
    ({'position': np.zeros((3, 4, 3))}, 'bytes returned by save'),
    ('checkpoint.npz', 'bytes returned by save'),
    (None, 'bytes returned by save'),
    (b'', 'not a PBD checkpoint'),
    (b'PK\x03\x04 not a zip', 'not a PBD checkpoint'),
    (_npz(position=np.zeros((3, 4, 3))), 'not a PBD checkpoint'),
    (_npz(plan='{"unknown": 1}'), 'not a PBD checkpoint'),
    (_npz(plan='not json'), 'not a PBD checkpoint'),
])
def test_restore_refuses_what_is_not_a_pbd_checkpoint(snapshot, match):
    """Another topic's dict, a path, empty or foreign bytes, an archive without a plan: ValueError."""
    with pytest.raises(ValueError, match=match):
        restore(snapshot, FRAME, **scene())


def test_a_diverged_row_stays_in_its_row():
    """A row whose nodes went to NaN before the save is restored as NaN; the other rows continue as saved.

    The step never moves a fixed node (zero inverse mass), so a diverged row has NaN on its dynamic nodes only;
    a committed state whose fixed node moved is refused by ``StepState.validate`` ("fixed node moved")."""
    inputs = scene()
    state = ports.commit(ports.bind(FRAME, **inputs), advance(FRAME, inputs))
    dynamic = ~state.data['fixed'][1]
    assert dynamic.any() and not dynamic.all()
    state.data['position'][1, dynamic] = np.nan
    state.data['velocity'][1, dynamic] = np.nan
    snapshot = save(state)
    bound = restore(snapshot, FRAME, **scene())
    for name in ('position', 'velocity'):
        assert np.isnan(bound.data[name][1, dynamic]).all()
        assert_array_equal(bound.data[name][1, ~dynamic], state.data[name][1, ~dynamic])
        assert_array_equal(bound.data[name][[0, 2]], state.data[name][[0, 2]])
