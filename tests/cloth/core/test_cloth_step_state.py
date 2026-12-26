"""Cloth step state: field layout, packing, restore by material identity and rejection of corrupt snapshots.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import layout
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.cloth.core.cloth_full_step.reference import cloth_full_step
from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance

POINTS = [[0, 0, 0], [2, 0, 0], [1, 1, 0], [1, -1, 0], [3, -1, 0]]
FACES = np.array([[0, 1, 2], [1, 0, 3], [1, 3, 4]])
SIDES = [[[0, 1], [1, 1]], [[2, 1], [0, 2]]]


def mesh(dtype=np.float32, capacity=7):
    points = np.array(POINTS, dtype)
    return cloth.bind(points, points / 8, FACES, 1, 2, capacity, fixed=[True, False, True, False, True],
                      rest_angle=[.25, -.5], seam_sides=SIDES, coordinate=[[0, 1], [.5, .25]])


def check_batch(actual, expected):
    for name in cloth.ClothBatch._fields:
        equal(getattr(actual, name), getattr(expected, name), err_msg=name, strict=True)


def test_schema():
    model = state.bind(mesh())
    assert (model.nnode, model.nface, model.nedge, model.nhinge, model.nfixed, model.nseam) == (7, 3, 7, 2, 3, 2)
    equal(model.edges, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [1, 4], [3, 4]])
    equal(model.fixed_nodes, [0, 2, 4])
    equal(model.binding.initial.edges, [[0, 1], [1, 3]])
    equal(model.reference_metric[0], [[4, 2], [2, 2]])
    assert state.STAGES == () and state.BINDING.segment == 'cloth_step_state'
    assert state.BINDING.reads == cloth.ClothBatch._fields
    assert set(state.HISTORY) == {'previous', 'direction', 'reversal', 'damage', 'plastic_stretch', 'rest_angle',
                                  'seam_damage'}
    assert set(state.BINDING.writes) == set(state.HISTORY) | set(state.SCRATCH) | {
        'position', 'velocity', 'mass', 'fixed', 'boundary', 'active', 'seam_active'}
    assert not set(state.SCRATCH).intersection(state.STATE)
    assert tuple(spec.name for spec in state.FIELDS) == state.STATE + state.SCRATCH
    specs = {spec.name: spec for spec in state.FIELDS}
    for name, tail in [('position', (7, 3)), ('triangle_force', (3, 3, 3)), ('bending_force', (2, 4, 3)),
                       ('point_force', (2, 2, 3)), ('plastic_stretch', (3, 2)), ('node_id', (7, 2))]:
        assert layout.tile_shape(specs[name], model, 2) == (128, 2, *tail)
    assert state.AXES['seam_edges'] == ('seam', 'side', 'end')
    assert state.AXES['damage'] == ('face', 'mode')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_single_triangle_step(dtype):
    reference = np.array(POINTS[:3], dtype)
    binding = cloth.bind(reference + 1, np.ones_like(reference), FACES[:1], 1, 2, 3, fixed=[True, False, True])
    model = state.bind(binding, reference)
    reference.fill(9)
    equal(model.reference, POINTS[:3])
    assert (model.nedge, model.nhinge, model.nseam) == (3, 0, 0)
    data = state.pack(model, cloth.create(binding, [7]))
    for spec in state.FIELDS:
        if 'seam' in state.AXES[spec.name]:
            assert layout.bytes_per_partition(spec, model, 1) == getattr(data, spec.name).nbytes == 0
    step = cloth_full_step(model.reference, data.faces[0], data.hinges[0], data.position, data.velocity, data.mass,
                           data.fixed, .25, lame_lambda=1, lame_mu=2, bending_stiffness=1, wind=[0, 0, 0], density=0,
                           normal_coeff=0, tangent_coeff=0, rest_angle=data.rest_angle)
    updated = data.replace(**step._asdict())
    batch = state.unpack(model, updated)
    equal(batch.velocity[0], [[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    equal(batch.position[0], [[1, 1, 1], [3.25, 1.25, 1.25], [2, 2, 1]])
    equal(updated.total_force, 0)
    equal(data.position[0], np.array(POINTS[:3]) + 1)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [0, 1, 7, 129])
def test_round_trip(dtype, nenv):
    model = state.bind(mesh(dtype))
    ids = np.arange(nenv)[::-1] + 11
    batch = cloth.create(model.binding, ids)
    batch.position[:, 1, 2] = ids
    batch.previous[:, 2, 0] = ids / 256
    data = state.pack(model, batch)
    padded, valid = layout.pad(data, 1)
    assert padded.nenv == (nenv + 127) // 128 * 128
    equal(valid, np.arange(padded.nenv) < nenv)
    for spec in state.FIELDS:
        value = getattr(data, spec.name)
        assert value.dtype == {'real': dtype, 'bool': np.bool_, 'int': np.int32}[spec.kind]
        if nenv:
            equal(getattr(padded, spec.name)[nenv:], np.broadcast_to(value[0], (padded.nenv - nenv, *value.shape[1:])))
    result = state.unpack(model, layout.unpad(padded, nenv))
    check_batch(result, batch)
    for name in state.STATE:
        assert not np.shares_memory(getattr(data, name), getattr(batch, name))
        assert not np.shares_memory(getattr(data, name), getattr(result, name))


def test_reference_isolation():
    model = state.bind(mesh())
    data = state.pack(model, cloth.create(model.binding, [3, 5]))
    for array in (model.reference, model.reference_metric, model.edges, model.fixed_nodes, model.binding.coordinate,
                  model.binding.initial.reference_area, model.binding.initial.position):
        assert not array.flags.writeable
    data.position[0] = -1
    data.plastic_stretch[0] = 2
    data.rest_angle[0] = 3
    equal(model.reference, POINTS)
    equal(model.reference_metric[0], [[4, 2], [2, 2]])
    equal(data.position[1, :5], POINTS)
    equal(model.binding.initial.plastic_stretch, 1)
    equal(model.binding.initial.rest_angle, [.25, -.5])


def test_material_restore():
    model = state.bind(mesh())
    batch = cloth.create(model.binding, [23])
    for index, name in enumerate(('plastic_stretch', 'previous', 'direction', 'reversal', 'damage')):
        getattr(batch, name)[0] = (np.arange(3)[:, None] + 4 * index) / 32
    batch.rest_angle[0] = [.125, .75]
    batch.seam_damage[0] = [1, .375]
    batch.seam_active[0, 0] = False
    source = state.pack(model, batch)
    target = cloth.create(model.binding, [4, 9])
    for names, order in [(('face_id', 'faces', 'boundary', 'plastic_stretch', 'previous', 'direction', 'reversal',
                           'damage'), [2, 0, 1]), (('hinge_id', 'hinges', 'active', 'rest_angle'), [1, 0]),
                         (('seam_id', 'seam_edges', 'seam_active', 'seam_damage'), [1, 0])]:
        for name in names:
            value = getattr(target, name)
            value[1] = value[1, order]
    data = state.pack(model, target)
    data.total_force.fill(5)
    restored = state.restore(model, data, [9], source, [23])
    for index, name in enumerate(('plastic_stretch', 'previous', 'direction', 'reversal', 'damage')):
        value = getattr(restored, name)[1]
        equal(value, np.broadcast_to((np.array([2, 0, 1])[:, None] + 4 * index) / 32, value.shape))
    equal(restored.rest_angle[1], [.75, .125])
    equal(restored.seam_damage[1], [.375, 1])
    equal(restored.seam_active[1], [True, False])
    equal(restored.total_force[1], 0)
    equal(restored.total_force[0], 5)
    equal(data.total_force, 5)
    check_batch(state.unpack(model, state.restore(model, restored, [9])), target)


def test_split_and_reset():
    model = state.bind(mesh())
    batch = cloth.create(model.binding, [7, 1], release=[[True, False], [False, False]])
    batch.position[0, 5:, 2] = [4, 5]
    data = state.pack(model, batch)
    result = state.restore(model, data, [1], data, [7])
    equal(result.count, [7, 7])
    equal(result.node_id[1, 5:], [[0, 1], [1, 1]])
    equal(result.faces[1], [[0, 1, 2], [6, 5, 3], [6, 3, 4]])
    equal(result.seam_edges[1, 0], [[1, 2], [5, 3]])
    equal(result.active[1], [False, True])
    equal(result.rest_angle[1], [0, -.5])
    equal(result.position[1, 5:, 2], [4, 5])
    equal(result.fixed[1, 5:], [True, False])
    check_batch(state.unpack(model, state.restore(model, result, [1])), batch)


def test_seam_failure():
    model = state.bind(mesh())
    batch = cloth.create(model.binding, [31], seam_release=[False, True])
    batch.seam_damage[0] = [.25, .5]
    data = state.pack(model, batch)
    step = advance(data.position, data.velocity, data.seam_edges[0], model.binding.coordinate, 10, 0, 1, 1, 1,
                   damage=data.seam_damage, active=data.seam_active)
    failed = data.replace(seam_damage=step.damage, seam_active=data.seam_active & ~step.failed,
                          point_force=step.point_force)
    equal(failed.point_force, 0)
    saved = state.unpack(model, failed)
    equal(saved.seam_damage, [[1, .5]])
    equal(saved.seam_active, False)
    reset = state.restore(model, failed, [31])
    equal(reset.seam_active, True)
    equal(reset.seam_damage, 0)


@pytest.mark.parametrize('name', ['env_id', 'node_id', 'face_id', 'hinge_id', 'seam_id', 'faces', 'hinges',
                                  'seam_edges', 'boundary', 'seam_damage'])
def test_corrupt_reference(name):
    model = state.bind(mesh())
    batch = cloth.create(model.binding, [11, 13])
    value = getattr(batch, name)
    if name == 'env_id':
        value[0] = value[1]
    elif name == 'boundary':
        value[0, 0, 0] = True
    elif name == 'seam_damage':
        value[0, 0] = 1
    else:
        value[0, :2] = value[0, [1, 0]]
    with pytest.raises(ValueError):
        state.pack(model, batch)


def test_wrong_binding_and_axes():
    model = state.bind(mesh())
    batch = cloth.create(model.binding, [8, 9])
    data = state.pack(model, batch)
    with pytest.raises(ValueError, match='binding'):
        state.unpack(state.bind(mesh(), np.array(POINTS, np.float32) * 2), data)
    with pytest.raises(ValueError, match='plastic_stretch'):
        state.unpack(model, data.replace(plastic_stretch=data.plastic_stretch.swapaxes(1, 2)))
    with pytest.raises(ValueError, match='reference'):
        state.bind(model.binding, data.position)
    with pytest.raises(ValueError, match='int32'):
        state.pack(model, batch._replace(env_id=np.array([2**32, 1])))


def test_same_capacity_different_topology():
    original = mesh()
    points = np.array(POINTS, np.float32)
    other = cloth.bind(points, points / 8, FACES, 1, 2, 7, seam_sides=SIDES[::-1])
    model = state.bind(original)
    batch = cloth.create(other, [9])
    with pytest.raises(ValueError, match='reference'):
        state.pack(model, batch)
    target = state.pack(model, cloth.create(original, [9]))
    source = state.pack(state.bind(other), batch)
    with pytest.raises(ValueError, match='binding'):
        state.restore(model, target, [9], source)
    bad = np.array(SIDES)
    bad[0, 1] = [3, 0]
    bad.setflags(write=False)
    with pytest.raises(ValueError, match='seam sides'):
        state.bind(original._replace(seam_sides=bad))


def test_empty_mesh():
    points = np.empty((0, 3), np.float32)
    binding = cloth.bind(points, points, FACES[:0], 1, 1, 0)
    model = state.bind(binding)
    assert not any((model.nnode, model.nedge, model.nface, model.nfixed, model.nhinge, model.nseam))
    batch = cloth.create(binding, [6])
    data = state.pack(model, batch)
    assert all(getattr(data, name).size == 0 for name in state.STATE + state.SCRATCH if name not in ('env_id', 'count'))
    check_batch(state.unpack(model, data), batch)
