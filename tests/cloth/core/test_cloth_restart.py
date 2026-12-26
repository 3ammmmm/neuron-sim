from io import BytesIO

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_restart as restart
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from tests.cloth.core.test_cloth_batch_state import COORD, CREASE, FACE, FACES, NODE, POINTS, SEAM, SIDES, binding, check_row, masks, reference, shuffled


def fresh(model, ids):
    return state.pack(model, cloth.create(model.binding, ids))


def same(actual, expected, fields=state.STATE + state.SCRATCH):
    for name in fields:
        equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('numbers', [[], [0], [7], [3, 4, 2, 6, 5, 0, 1]])
def test_portable_snapshot(dtype, numbers):
    source = state.bind(binding(dtype))
    data = state.pack(source, shuffled(source.binding, numbers, masks(np.array(numbers, int)), 313))
    for name in state.SCRATCH:
        getattr(data, name).fill(17)
    saved = restart.save(source, data)
    assert not set(saved).intersection((*state.SCRATCH, 'boundary', 'hinges', 'seam_edges', 'reference_metric'))
    data.position.fill(-100)
    data.seam_active.fill(True)
    stream = BytesIO()
    np.savez(stream, **saved)
    stream.seek(0)
    model = state.bind(binding(dtype))
    target = fresh(model, numbers[::-1])
    with np.load(stream, allow_pickle=False) as archive:
        result = restart.restore(model, target, archive)
    for row, number in enumerate(numbers[::-1]):
        check_row(result, row, reference(dtype, number, masks([number])[0]))
    for name in state.SCRATCH:
        equal(getattr(result, name), 0)
    same(restart.restore(model, result, saved), result)


def test_partial_tail_swap_and_fanout():
    model = state.bind(binding(np.float32))
    ids = np.arange(129)[::-1]
    target = state.pack(model, shuffled(model.binding, ids, masks(ids), 100))
    for name in state.SCRATCH:
        getattr(target, name).fill(42)
    saved = restart.save(model, target)
    result = restart.restore(model, target, saved, [128, 1, 0], [0, 7, 7])
    for row, number in [(0, 0), (127, 7), (128, 7)]:
        check_row(result, row, reference(np.float32, number, masks([number])[0]))
    for name in ('env_id', 'face_id', 'hinge_id', 'seam_id'):
        equal(getattr(result, name), getattr(target, name))
    for name in state.STATE + state.SCRATCH:
        actual, old = getattr(result, name), getattr(target, name)
        equal(actual[1:127], old[1:127], strict=True)
        assert not np.shares_memory(actual, old)
        if name in state.SCRATCH:
            equal(actual[[0, 127, 128]], 0)
    result.position[127].fill(-100)
    check_row(result, 128, reference(np.float32, 7, masks([7])[0]))
    same(restart.restore(model, target, saved, []), target)


def test_material_renumbering_changes_fan_anchors():
    old = state.bind(binding(np.float64))
    data = state.pack(old, shuffled(old.binding, [1], masks([1]), 7))
    vertex = np.array([5, 3, 4, 1, 0, 2])
    face = np.array([2, 3, 0, 1])
    seam = np.array([1, 2, 0])
    points = np.array(POINTS, np.float64)[np.argsort(vertex)]
    sides = np.array(SIDES)[np.argsort(seam)]
    sides[..., 0] = face[sides[..., 0]]
    model = state.bind(cloth.bind(points, points * 0, vertex[FACES][np.argsort(face)],
                                  np.arange(1, 5)[np.argsort(face)], 1, 12, seam_sides=sides,
                                  coordinate=np.array(COORD)[np.argsort(seam)]))
    saved = restart.save(old, data)
    target = fresh(model, [8])
    with pytest.raises(ValueError, match='incompatible'):
        restart.restore(model, target, saved, [8], [1])
    result = restart.restore(model, target, saved, [8], [1], vertex_map=vertex, face_map=face, seam_map=seam)
    ref = reference(np.float64, 1, masks([1])[0])
    triangles = result.faces[0, face]
    equal(triangles[1, 0], triangles[2, 0])
    assert triangles[1, 0] != triangles[0, 1]
    equal(result.node_id[0, triangles[1, 0]], [3, 0])
    for name in NODE:
        equal(getattr(result, name)[0, triangles], ref[name][ref['faces']])
    for name in FACE:
        equal(getattr(result, name)[0, face], ref[name])
    equal(result.active[0], [True, True, False])
    equal(result.rest_angle[0], ref['rest_angle'][::-1])
    equal(result.seam_active[0, seam], ref['seam_active'])
    equal(result.seam_damage[0, seam], ref['seam_damage'])
    for index, pair in enumerate(SIDES):
        for side, (triangle, corner) in enumerate(pair):
            equal(result.seam_edges[0, seam[index], side], triangles[triangle, [corner, (corner + 1) % 3]])


@pytest.mark.parametrize('fault', ['sides', 'faces', 'coordinate', 'node_id', 'active', 'missing', 'dtype',
                                   'revive', 'duplicate', 'unknown', 'bad_map'])
def test_invalid_checkpoint_is_atomic(fault):
    model = state.bind(binding(np.float32))
    target = fresh(model, [11, 22])
    saved = restart.save(model, target)
    options = {}
    if fault == 'sides':
        saved['sides'][0, 0, 1] = 1
    elif fault == 'faces':
        saved['faces'][0, 0, :2] = [1, 0]
    elif fault == 'coordinate':
        saved['coordinate'][1, 1] = .625
    elif fault == 'node_id':
        saved['node_id'][0, 0] = [1, 0]
    elif fault == 'active':
        saved['active'][1, 0] = False
    elif fault == 'missing':
        del saved['previous']
    elif fault == 'dtype':
        saved['velocity'] = saved['velocity'].astype(np.float64)
    elif fault == 'revive':
        saved['seam_damage'][0, 1] = 1
    elif fault == 'duplicate':
        options['dst_ids'] = [11, 11]
    elif fault == 'unknown':
        options['src_ids'] = [11, 33]
    else:
        options['face_map'] = [0, 1, 1, 3]
    with pytest.raises(ValueError):
        restart.restore(model, target, saved, **options)
    same(target, fresh(model, [11, 22]))


@pytest.mark.parametrize('released', [False, True])
def test_misdirected_seam_rejected_on_save(released):
    model = state.bind(binding(np.float32))
    data = state.pack(model, cloth.create(model.binding, [8], True, released))
    data.seam_edges[0, 0, 0] = data.seam_edges[0, 0, 0, ::-1].copy()
    with pytest.raises(ValueError, match='reference'):
        restart.save(model, data)


def test_no_seams_with_isolated_vertex():
    points = np.array(POINTS[:4], np.float32)
    model = state.bind(cloth.bind(points, points / 4, FACES[:1], 1, 2, 4))
    data = fresh(model, [3])
    data.position[0, 3] = 17
    saved = restart.save(model, data)
    assert saved['seam_active'].nbytes == saved['rest_angle'].nbytes == 0
    same(restart.restore(model, fresh(model, [3]), saved), data)


def test_capacity_depends_on_selected_fans_only():
    source = state.bind(binding(np.float32, capacity=16))
    data = state.pack(source, cloth.create(source.binding, [10, 20], masks([0, 7])))
    saved = restart.save(source, data)
    assert saved['position'].shape == (2, 12, 3)
    model = state.bind(binding(np.float32, capacity=6))
    target = fresh(model, [10, 20])
    same(restart.restore(model, target, saved, [10]), target)
    with pytest.raises(ValueError, match='capacity'):
        restart.restore(model, target, saved, [20])


@pytest.mark.simulator
def test_step_across_failure_and_restart():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.cloth.core.cloth_step_entry import kernel as entry
    from tests.support.kernel_contract_checks import simulator_only

    model = state.bind(binding(np.float32))
    bound = entry.bind(model, dt=.03125, crease=CREASE, seam=SEAM)

    def step(data):
        with simulator_only():
            return _conv.run_segment(bound, data, entry.BINDING.segment)[0]

    data = fresh(model, [9])
    data.seam_damage[0] = [.125, .75, .25]
    data.seam_active[0, 0] = False
    for frame in range(2):
        equal(data.seam_active, [[False, frame == 0, True]])
        saved = restart.save(model, data)
        restored = restart.restore(model, fresh(model, [9]), saved)
        same(restored, data, state.STATE)
        uninterrupted = step(data)
        same(step(restored), uninterrupted)
        equal(uninterrupted.seam_active, [[False, False, True]])
        equal(uninterrupted.seam_damage[0, :2], [.125, 1.])
        equal(uninterrupted.point_force[0, :2], 0)
        assert uninterrupted.point_force[0, 2].any()
        equal(uninterrupted.position[data.fixed], data.position[data.fixed])
        equal(uninterrupted.velocity[data.fixed], 0)
        assert np.any(uninterrupted.position != data.position)
        data = uninterrupted


@pytest.mark.parametrize('saved', [b'PK\x03\x04', 'checkpoint.npz', object(), None])
def test_restore_refuses_what_is_not_a_cloth_checkpoint(saved):
    """The bytes of pbd_restart, a path, another tool's Snapshot object: ValueError, the target unchanged."""
    model = state.bind(binding(np.float32))
    target = fresh(model, [11, 22])
    with pytest.raises(ValueError, match='arrays returned by save'):
        restart.restore(model, target, saved)
    same(target, fresh(model, [11, 22]))


def test_restore_refuses_a_checkpoint_of_another_topic_or_with_lists():
    model = state.bind(binding(np.float32))
    target = fresh(model, [11, 22])
    with pytest.raises(ValueError, match='invalid cloth checkpoint fields'):
        restart.restore(model, target, {'xpos': np.zeros((2, 3, 3))})
    saved = restart.save(model, target)
    saved['env_id'] = saved['env_id'].tolist()
    with pytest.raises(ValueError, match='not arrays'):
        restart.restore(model, target, saved)


def test_a_diverged_row_stays_in_its_row():
    """A row whose motion went to NaN before the save comes back as NaN; the other row is restored as saved.

    Only the real motion fields (position, velocity, mass) can hold NaN; the boolean pin mask ``fixed``
    is in MOTION too and must come back exactly as saved in both rows.
    """
    model = state.bind(binding(np.float64))
    source = fresh(model, [11, 22])
    real = [spec.name for spec in state.FIELDS if spec.name in state.MOTION and spec.kind == 'real']
    assert set(real) == {'position', 'velocity', 'mass'}
    for name in real:
        getattr(source, name)[0] = np.nan
    saved = restart.save(model, source)
    result = restart.restore(model, fresh(model, [11, 22]), saved)
    count = source.count[0]
    for name in state.MOTION:
        if name in real:
            assert np.isnan(getattr(result, name)[0, :count]).all(), name
        else:
            equal(getattr(result, name)[0, :count], getattr(source, name)[0, :count], err_msg=name, strict=True)
        equal(getattr(result, name)[1], getattr(source, name)[1], err_msg=name)
