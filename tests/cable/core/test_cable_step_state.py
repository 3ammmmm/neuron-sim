"""Exercise the local schema with real cable snapshots and step results.
"""

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import layout, loader
from neuron_sim.cable.core import cable_step_state as step
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.cable.core.cable_bending_geometry import reference as cable_bending_geometry
from neuron_sim.cable.supports.cable_end_buffer import reference as cable_end_buffer
from neuron_sim.cable.core.cable_full_step import reference as cable_full_step
from neuron_sim.cable.supports.cable_sliding_mass import reference as cable_sliding_mass
from neuron_sim.cable.core.cable_tension_limit import reference as cable_tension_limit
from neuron_sim.cable.supports.cable_winch import reference as cable_winch
from neuron_sim.types import make_data_class

MODEL = step.Dimensions(1, 3)
EDGES = np.array([[0, 1], [1, 2]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def chain(dtype, count=1):
    state = batch.empty(count, 1, 3, dtype)
    state.cable_id[:] = 31
    state.node_id[:] = [77, 11, 23]
    state.arc[:] = [10, 12, 15]
    state.position[:] = [[0, 0, 0], [3, 4, 0], [3, 8, 3]]
    state.position[..., 0] += np.arange(count)[:, None, None]
    state.fixed[:] = [True, False, True]
    state.reference_length[:] = [6, 4]
    state.mass[:] = [2, 8]
    state.momentum[:] = [[1, 2, 3], [-1, 4, 2]]
    state.temperature[:] = [20, 32]
    state.plastic_stretch[:] = [0.25, 0.5]
    state.internal_extension[:] = [0.125, 0.25]
    state.internal_extension[..., 0] += np.arange(count)[:, None]
    return state


def snapshot(data, model=MODEL):
    return batch.State(**step.unpack(model, data))


def test_binding():
    assert step.BATCH == batch.State._fields
    assert step.BINDING.segment == 'cable_step_state'
    assert step.BINDING.reads == (*batch.State._fields, 'length', 'moving', 'endpoint_id', 'endpoint_fixed')
    assert step.BINDING.writes == step.STATE + step.SCRATCH
    assert {'actual_length', 'tension', 'reaction', 'work', 'predicted_position'} <= set(step.SCRATCH)
    assert not set(step.SCRATCH).intersection(step.BINDING.reads)
    assert tuple(step.AXES) == tuple(spec.name for spec in step.FIELDS)
    assert step.AXES['momentum'] == ('cable', 'segment', 'component')
    assert step.AXES['position'] == ('cable', 'node', 'component')
    assert step.AXES['endpoint_id'] == ('cable', 'endpoint')


def declared(size):
    xml = f'''<mujoco><custom><numeric name="other" data="19 8"/>
        <numeric name="cable_capacity" data="{size}"/>
        <numeric name="cable_ncable" data="2"/></custom></mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def test_static_capacity():
    fields = {spec.name: spec for spec in step.FIELDS}
    small, large = declared(3), declared(8)
    for model, size in ((small, 3), (large, 8), (small, 3)):
        assert layout.tile_shape(fields['position'], model, 2) == (128, 2, 2, size, 3)
        assert layout.tile_shape(fields['mass'], model, 2) == (128, 2, 2, size - 1)
        assert layout.bytes_per_partition(fields['momentum'], model, 2) == 4 * 2 * 2 * (size - 1) * 3
        assert step.dimensions(model) == step.Dimensions(2, size)
    with pytest.raises(ValueError, match='capacity'):
        step.dimensions(declared(1.5))


@pytest.mark.parametrize('size', [-1, True, 4.5, 2**31])
def test_bad_capacity(size):
    with pytest.raises(ValueError, match='capacity'):
        step.Dimensions(1, size)


@pytest.mark.parametrize(('count', 'width', 'size'), [(0, 2, 5), (1, 0, 1), (7, 2, 0), (1, 1, 1)])
def test_empty(count, width, size):
    model = step.Dimensions(width, size)
    state = batch.empty(count, width, size, np.float32)
    data = step.pack(model, state, length=state.mass)
    equal(data['endpoint_id'], -1)
    assert data['tension'].shape == (count, width, max(0, size - 1))
    equal(snapshot(data, model).node_id, state.node_id)


def test_full_step_and_geometric_arc(dtype):
    state = chain(dtype)
    result = cable_full_step.run(state.position[:, 0], state.velocity[:, 0], 1, EDGES,
                                 state.reference_length[:, 0], 2, 0, state.position[:, 0], 1, 0, 0.125,
                                 fixed=state.fixed[:, 0])
    motion = state._replace(position=result.position[:, None], velocity=result.velocity[:, None])
    geometry = cable_bending_geometry.run(state.position[:, 0], EDGES)
    data = step.pack(MODEL, motion, length=np.full_like(state.mass, 7), actual_length=geometry.edge_length[:, None],
                     tension=result.tension[:, None], node_force=result.node_force[:, None],
                     reaction=result.reaction[:, None])
    equal(data['tension'], [[[-2, 2]]])
    equal(data['node_force'], result.node_force[:, None])
    equal(data['reaction'], result.reaction[:, None])
    equal(data['endpoint_fixed'], True)
    equal(data['position'][0, 0, [0, 2]], [[0, 0, 0], [3, 8, 3]])
    equal(snapshot(data).velocity, motion.velocity)
    equal(data['length'], 7)
    equal(data['actual_length'], 5)
    equal(data['reference_length'], [[[6, 4]]])
    equal(np.diff(data['arc']), [[[2, 3]]])
    sample = cable_sliding_mass.run(state.position[:, 0], state.velocity[:, 0], data['actual_length'][:, 0, :1],
                                    0, 1, 0, 0)
    equal(sample.segment, 1)
    equal(sample.fraction, 0)


def test_winch_two_frames(dtype):
    state = chain(dtype)
    state.fixed[:] = [True, True, False]
    data = step.pack(MODEL, state, length=np.full_like(state.mass, 6))
    for speed, expected in ((-2, 4), (3, 7)):
        position, velocity = (data[name][:, 0] for name in ('position', 'velocity'))
        weights = (~data['fixed'][:, 0]).astype(dtype)
        result = cable_winch.run(position, velocity, weights, EDGES, data['length'][:, 0], speed, 0, 8, 0, 1, 4)
        limit = cable_tension_limit.run(position, velocity, weights, EDGES, expected, 0, 1, 4)
        motion = snapshot(data)._replace(position=result.position[:, None], velocity=result.velocity[:, None])
        data = step.pack(MODEL, motion, length=result.length[:, None], tension=result.tension[:, None],
                         no_response=result.no_response[:, None], work=result.work[:, None],
                         actual_change=result.actual_change[:, None],
                         predicted_position=limit.predicted_position[:, None])
        equal(data['length'], expected)
        equal(data['actual_change'], speed)
        equal(data['no_response'], [[[True, False]]])
        equal(data['tension'], limit.tension[:, None])
        equal(data['tension'], [[[0, int(speed < 0)]]])
        equal(data['work'], [[[0, 2 if speed < 0 else 0]]])
        equal(data['position'], limit.position[:, None])


def test_moving_support(dtype):
    state = chain(dtype)
    support = cable_end_buffer.run([3, 8, 3], [0, 0, 1], 0, 0, np.array([[0, 0, 4]], dtype), 2, 0, 0, -2, 2, 0.5)
    state.position[:, 0, 2] = support.position
    state.velocity[:, 0, 2] = support.velocity
    data = step.pack(MODEL, state, length=state.mass, moving=np.array([[[False, True]]]))
    equal(data['endpoint_id'], [[[77, 23]]])
    equal(data['moving'], [[[False, True]]])
    equal(snapshot(data).position[0, 0, 2], [3, 8, 3.5])
    equal(snapshot(data).velocity[0, 0, 2], [0, 0, 1])


def test_partial_restore(dtype):
    old = chain(dtype)
    old.fixed[:] = False
    old.arc[:] = [0, 2, 4]
    old.internal_extension[:] = [2, 6]
    source = step.pack(MODEL, old, length=old.mass, tension=np.full_like(old.mass, 99))
    model = step.Dimensions(2, 4)
    target = batch.empty(1, 2, 4, dtype)
    target.cable_id[:] = [90, 31]
    target.reverse[0, 1] = True
    target.node_id[0, 1] = [70, 40, -1, 12]
    target.arc[0, 1] = [5, 3, 0, 1]
    target.reference_length[0, 1] = [10, 8, 0]
    target.mass[0, 1] = [4, 2, 0]
    target.temperature[0, 1] = [8, 9, 0]
    target.internal_extension[0, 1] = [12, 20, 0]
    restored = batch.restore(snapshot(source), target)
    data = step.pack(model, restored, length=target.reference_length)
    equal(data['endpoint_id'][0, 1], [12, 70])
    equal(data['internal_extension'][0, 1], [9, 4, 0])
    equal(data['reference_length'][0, 1], [7, 5, 0])
    equal(data['mass'][0, 1], [6, 5, 0])
    equal(data['temperature'][0, 1], np.array([24, 29.6, 0], dtype))
    equal(data['momentum'][0, 1, 1], [0, 3, 2.5])
    equal(data['position'][0, 1, 3], [1.5, 2, 0])
    equal(data['length'], target.reference_length)
    equal(data['tension'], 0)
    for value, expected in zip(snapshot(data, model), restored, strict=True):
        equal(value, expected, strict=True)
        assert not np.shares_memory(value, expected)


def test_tail_exchange(dtype):
    state = chain(dtype, 129)
    response = batch.run({31: batch.Binding(2, 3, 1)}, state, 0.25)
    data = step.pack(MODEL, response.state, length=state.mass, tension=response.tension)
    padded, valid = layout.pad(make_data_class(data)(129, dtype, **data), 2)
    equal(valid, np.arange(256) < 129)
    padded.internal_extension[~valid] = -999
    padded.position[~valid] = np.nan
    trimmed = layout.unpad(padded, 129)
    order = np.roll(np.arange(129), 1)
    exchanged = {name: getattr(trimmed, name)[order] for name in data}
    result = snapshot(exchanged)
    for value, expected in zip(result, response.state, strict=True):
        equal(value, expected[order], strict=True)
    equal(exchanged['tension'], response.tension[order])
    result.internal_extension[0] = 999
    equal(exchanged['internal_extension'][0], response.state.internal_extension[128])
    data['internal_extension'][128] = 777
    assert response.state.internal_extension[128, 0, 0] != 777
    equal(data['internal_extension'][0], response.state.internal_extension[0])


def test_next_frame_uses_history_not_tension(dtype):
    state = chain(dtype, 7)
    bindings = {31: batch.Binding(2, 3, 1)}
    first = batch.run(bindings, state, 0.25)
    expected = batch.run(bindings, first.state, 0.5)
    data = step.pack(MODEL, first.state, length=state.reference_length, tension=first.tension)
    data['tension'].fill(123)
    second = batch.run(bindings, snapshot(data), 0.5)
    equal(second.state.internal_extension, expected.state.internal_extension, strict=True)
    equal(second.tension, expected.tension, strict=True)
    assert np.all(second.tension[..., 0] == 0)
    assert np.all(second.tension[..., 1] > 0)
    assert np.all(second.state.internal_extension[..., 0] < first.state.internal_extension[..., 0])


def test_lost_anchor_rejected_by_restore():
    state = chain(np.float32)
    data = step.pack(MODEL, state, length=state.mass)
    state.fixed[..., 0] = False
    with pytest.raises(ValueError, match='fixed material point'):
        batch.restore(snapshot(data), state)


@pytest.mark.parametrize(('name', 'other'), [('arc', 'mass'), ('momentum', 'velocity'),
                                           ('internal_extension', 'mass'), ('tension', 'internal_extension')])
def test_wrong_axis_or_alias(name, other):
    state = chain(np.float32)
    data = step.pack(MODEL, state, length=state.mass)
    data[name] = data[other] if data[name].shape == data[other].shape else data[other].copy()
    with pytest.raises(ValueError, match='shape|aliased'):
        snapshot(data)


@pytest.mark.parametrize('name', ['endpoint_id', 'endpoint_fixed', 'node_id', 'arc', 'moving', 'history'])
def test_invalid_identity_or_ownership(name):
    state = chain(np.float32, 129)
    state.fixed[..., -1] = False
    data = step.pack(MODEL, state, length=state.mass)
    if name == 'history':
        data['internal_extension'] = np.broadcast_to(state.mass[:1], state.mass.shape)
    elif name == 'moving':
        data[name][-1, 0, 1] = True
    elif name in ('node_id', 'arc'):
        data[name][-1, 0, 1] = data[name][-1, 0, 0]
    else:
        data[name][-1, 0] = data[name][-1, 0, ::-1]
    with pytest.raises(ValueError, match='endpoint|duplicate|material|support|aliased'):
        snapshot(data)


@pytest.mark.parametrize('model', [step.Dimensions(1, 2), step.Dimensions(0, 3)])
def test_exceeds_declaration(model):
    state = chain(np.float64)
    with pytest.raises(ValueError, match='shape'):
        step.pack(model, state, length=state.mass)


@pytest.mark.parametrize(('name', 'index', 'value'), [('position', (1, 0, 1, 2), np.nan), ('arc', (1, 0, 2), np.inf),
                                                      ('mass', (1, 0, 0), np.nan), ('length', (1, 0, 1), np.inf)])
def test_nonfinite_row_passes_the_structural_check(name, index, value):
    """A diverged row stops only the value check: ``finite=False`` passes it, ``nonfinite_rows`` names it."""
    state = chain(np.float32, 3)
    data = step.pack(MODEL, state, length=state.mass)
    equal(step.nonfinite_rows(data), [False, False, False])
    data[name][index] = value
    with pytest.raises(ValueError, match='invalid'):
        step.validate(MODEL, data)
    step.validate(MODEL, data, finite=False)
    equal(step.nonfinite_rows(data), [False, True, False])


def test_structural_check_keeps_identity_and_sign_checks():
    state = chain(np.float32, 2)
    data = step.pack(MODEL, state, length=state.mass)
    data['position'][1, 0, 0, 0] = np.nan
    data['mass'][1, 0, 1] = -1
    with pytest.raises(ValueError, match='negative mass'):
        step.validate(MODEL, data, finite=False)
    data['mass'][1, 0, 1] = 8
    data['node_id'][1, 0, 1] = data['node_id'][1, 0, 0]
    with pytest.raises(ValueError, match='duplicate'):
        step.validate(MODEL, data, finite=False)


def test_nonfinite_rows_ignore_empty_slots():
    state = chain(np.float32, 2)
    data = step.pack(MODEL, state, length=state.mass)
    data['node_id'][0, 0, 2] = -1
    data['fixed'][0, 0, 2] = False
    data['position'][0, 0, 2] = np.nan       # the empty slot
    data['mass'][0, 0, 1] = np.nan           # the segment after the last live node
    equal(step.nonfinite_rows(data), [False, False])


def test_with_rows_takes_the_given_rows():
    values = {'a': np.zeros((3, 2)), 'b': np.zeros(4)}
    out = step.with_rows(values, {'a': np.ones((3, 2)), 'b': np.ones(4)}, np.array([False, True, False]))
    equal(out['a'], [[0, 0], [1, 1], [0, 0]])
    equal(out['b'], 0)     # not one row per environment
    equal(values['a'], 0)
