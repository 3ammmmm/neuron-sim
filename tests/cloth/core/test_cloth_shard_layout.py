from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.core import cloth_shard_layout as shards
from neuron_sim.runtime import plan
from neuron_sim.cloth.core import step_cloth
from neuron_sim.runtime.shard.shard_state_migration import Shard
from neuron_sim.sim import Sim
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth

XML = '<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>'


def mesh(seams=True):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    sides = [[[0, 0], [1, 1]], [[0, 2], [1, 2]]] if seams else ()
    return state.bind(cloth.bind(points, points / 8, np.array([[0, 1, 2], [2, 1, 3]]), 1, 2, 6,
                                 seam_sides=sides, fixed=[False, True, False, True]))


def declaration(model):
    # The advance declaration is the same on every device (step_cloth.enable hands one ClothAdvance to
    # step_extension.enable); the reference device declares it without the kernel toolchain.
    sim = Sim(XML, 1, 'cpu')
    step_cloth.enable(sim, model, state.pack(model, cloth.create(model.binding, [0])))
    extension, = plan.declarations(sim._model)
    return extension


@pytest.fixture(scope='module')
def bound():
    model = mesh()
    return model, declaration(model)


def snapshot(model, ids):
    rows = np.arange(len(ids))
    cuts = (rows % 2 == 1)[:, None]
    released = np.column_stack((rows % 3 == 1, rows % 4 == 2)) if model.nseam else False
    batch = cloth.create(model.binding, ids, cuts, released)
    for offset, name in enumerate(('position', 'velocity', 'plastic_stretch', 'previous', 'direction',
                                   'reversal', 'damage'), 1):
        values = getattr(batch, name)
        values += offset / 16 + np.arange(values.size).reshape(values.shape) / 8192
    batch.rest_angle[:, 0] = np.where(cuts[:, 0], 0, (rows + 1) / 256)
    if model.nseam:
        batch.seam_damage[:] = (rows[:, None] + [1, 2]) / 512
        batch.seam_damage[rows % 4 == 2, 1] = 1
        for name in ('seam_id', 'seam_edges', 'seam_active', 'seam_damage'):
            values = getattr(batch, name)
            values[3::4] = values[3::4, ::-1].copy()
    for name in ('face_id', 'faces', 'boundary', 'plastic_stretch', 'previous', 'direction', 'reversal', 'damage'):
        values = getattr(batch, name)
        values[3::4] = values[3::4, ::-1].copy()
    return state.pack(model, batch)


def placement(bound, groups):
    return shards.build(*bound, [Shard(core, len(ids), tuple(zip(ids, range(len(ids)), strict=True))[::-1])
                                 for core, ids in groups.items()])


def buffers(data, groups, fill, selected=None):
    lookup = {env: row for row, env in enumerate(data.env_id)}
    result = {}
    for core, ids in groups.items():
        for name in cloth.ClothBatch._fields:
            values = getattr(data, name)
            physical = values.astype(np.float32 if values.dtype.kind == 'f' else np.int32)
            for start in range(0, len(ids), 128):
                block = np.full((128, *values.shape[1:]), fill, physical.dtype)
                for row, env in enumerate(ids[start:start + 128]):
                    if selected is None or env in selected:
                        block[row] = physical[lookup[env]]
                result[core, start // 128, name] = block.ravel().view(np.uint8)
    return result


def transfer(bound, data, before, after, source, selected=None, existing=None):
    copies = shards.plan_copies(placement(bound, before), placement(bound, after), selected)
    chosen = set(selected) if selected is not None else {env for group in after.values() for env in group}
    fields = {name for name in cloth.ClothBatch._fields if getattr(data, name).size}
    assert len(copies) == len(chosen) * len(fields)
    assert {(item.env_id, item.field) for item in copies} == {(env, name) for env in chosen for name in fields}
    if existing is None:
        target = buffers(data, after, -31, set())
        expected = buffers(data, after, -31, chosen)
    else:
        target = buffers(existing, after, -31)
        for name in cloth.ClothBatch._fields:
            values = getattr(existing, name).copy()
            for row, env in enumerate(existing.env_id):
                if env in chosen:
                    values[row] = getattr(data, name)[data.env_id == env][0]
            existing = existing.replace(**{name: values})
        expected = buffers(existing, after, -31)
    for item in copies:
        old, new = item.source, item.target
        assert item.nbytes == getattr(data, item.field)[0].size * 4
        for address, groups in ((old, before), (new, after)):
            assert address.byte_offset % item.nbytes == 0
            assert 0 <= address.byte_offset < 128 * item.nbytes
            assert groups[address.core][128 * address.batch + address.byte_offset // item.nbytes] == item.env_id
        src = source[old.core, old.batch, item.field]
        dst = target[new.core, new.batch, item.field]
        dst[new.byte_offset:new.byte_offset + item.nbytes] = src[old.byte_offset:old.byte_offset + item.nbytes]
    for key in target:
        equal(target[key], expected[key], err_msg=str(key), strict=True)
    return target


@pytest.mark.parametrize('count', [1, 7, 128, 129, 259])
def test_split_reorder_reassemble(bound, count):
    ids = [37 + 5 * row for row in range(count)]
    data = snapshot(bound[0], ids)
    whole = {2: ids}
    split = {3: ids[::2], 8: [], 2: ids[1::2]}
    reordered = {2: ids[::-3], 3: ids[-2::-3], 9: ids[-3::-3]}
    current = buffers(data, whole, -99)
    for before, after in ((whole, split), (split, reordered), (reordered, whole)):
        current = transfer(bound, data, before, after, current)


def test_shared_nodes_and_released_seams(bound):
    ids = [91, 22, 53, 84]
    data = snapshot(bound[0], ids)
    before, after = {7: ids}, {7: ids[1:] + ids[:1]}
    result = transfer(bound, data, before, after, buffers(data, before, -99))

    def read(name, dtype=np.int32):
        return result[7, 0, name].view(dtype).reshape(128, -1)[:4]

    equal(read('count')[:, 0], [6, 4, 6, 4])
    equal(read('faces')[0], [0, 1, 2, 5, 4, 3])
    equal(read('faces')[3], [0, 1, 2, 2, 1, 3])
    equal(read('seam_edges')[0], [0, 1, 4, 3, 2, 0, 3, 5])
    equal(read('seam_active'), [[0, 1], [1, 0], [1, 1], [1, 1]])
    equal(read('seam_damage', np.float32), np.array([[2, 3], [3, 512], [5, 4], [1, 2]]) / 512)
    equal(bound[0].binding.initial.seam_active, True)
    equal(bound[0].binding.initial.faces, [[0, 1, 2], [2, 1, 3]])


@pytest.mark.parametrize('selected', [[], [128], [127, 128, 129], [130, 2, 1]])
def test_partial_restore(bound, selected):
    ids = list(range(131))
    data = snapshot(bound[0], ids)
    before = {4: selected[::-1]}
    after = {4: ids, 11: [888]}
    transfer(bound, data, before, after, buffers(data, before, -99), selected)


def test_restore_over_live_neighbors(bound):
    ids = [71, 18, 95, 42, 33, 60]
    saved = snapshot(bound[0], ids)
    live = state.pack(bound[0], cloth.create(bound[0].binding, ids))
    live.position[:] = -8
    live.seam_active[3, 0] = False
    live.seam_damage[3, 0] = 1
    before, after = {1: ids[::-1]}, {1: ids}
    result = transfer(bound, saved, before, after, buffers(saved, before, -99), [18, 95, 33], live)
    equal(result[1, 0, 'seam_active'].view(np.int32).reshape(128, 2)[:6],
          [[1, 1], [0, 1], [1, 0], [0, 1], [0, 1], [1, 1]])


def test_no_seams():
    model = mesh(False)
    data = snapshot(model, [11, 22])
    before = {3: [11, 22]}
    transfer((model, declaration(model)), data, before, {4: [22, 11]}, buffers(data, before, -99))


@pytest.mark.parametrize('rows', [[(1, 0), (1, 1)], [(1, 0), (2, 0)], [(1, 0), (2, 2)], [(1, 0)],
                                  [(1, 0), (2**31, 1)]])
def test_invalid_live_rows(bound, rows):
    with pytest.raises(ValueError):
        shards.build(*bound, [Shard(5, 2, rows)])


@pytest.mark.parametrize('selected', [None, [2], [3], [1, 1], [True]])
def test_invalid_restore(bound, selected):
    with pytest.raises((TypeError, ValueError)):
        shards.plan_copies(placement(bound, {7: [1, 2]}), placement(bound, {8: [1, 3]}), selected)


def test_wrong_binding(bound):
    model, extension = bound
    other = mesh()
    with pytest.raises(ValueError, match='different cloth binding'):
        shards.plan_copies(placement(bound, {1: [4]}), placement((other, declaration(other)), {1: [4]}))
    with pytest.raises(ValueError, match='advance'):
        shards.build(model, replace(extension, phase='solve'), [])
    with pytest.raises(ValueError, match='field declaration'):
        shards.build(mesh(False), extension, [])
