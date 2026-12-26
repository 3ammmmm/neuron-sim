import numpy as np
import pytest

from neuron_sim.contact.slots.mixed_width_slot_map import mixed_width_slot_map
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run
from tests.contact.slots.test_multi_slot_maps import _points
from tests.contact.slots.test_mixed_width_slot_map import POSE, _scene


def _run_batch(layout, args, compiled, directory):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import mixed_width_group_map as device

    groups = (len(args[0]) + 127) // 128
    cx = _conv.Context(groups)
    packed, inputs = [], []
    for source in args:
        rows, width = source.shape[1:]
        batch = np.zeros((128 * groups, rows, width), source.dtype)
        batch[:len(source)] = source
        packed.append(batch.reshape(128, groups, rows, width))
        inputs.append(cx.temp(rows, width, nl.int32 if source.dtype == np.int32 else nl.float32))
    borrowed = cx.live
    outputs = device.emit(cx, layout, 3, *inputs)
    assert cx.live == borrowed + groups * 4 * (args[2].shape[1] + layout.ncon_max)
    assert cx.peak <= _conv.CAPACITY
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(output.slot for output in outputs)

    @nki.jit
    def kernel(candidates, valid, points, geom, dim, active):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((candidates, valid, points, geom, dim, active)):
            nisa.dma_copy(dst=tiles[index], src=source)
        device.execute_ops(tiles, ops)
        result = []
        for index in destinations:
            table = nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=table, src=tiles[index])
            result.append(table)
        return tuple(result)

    directory.mkdir()
    result = _run(kernel, packed, compiled, directory)
    tables = []
    for table, width in zip(result, (args[2].shape[1], layout.ncon_max), strict=True):
        assert table.dtype == np.int32 and table.shape == (128, groups, 1, width)
        table = table.reshape(128 * groups, width)
        np.testing.assert_array_equal(table[len(args[0]):], -1)
        tables.append(table[:len(args[0])])
    return tables


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('single,nenv', [(0, 7), (1, 129), (2, 129)], ids=['zero', 'two', 'one'])
def test_mixed_width(single, nenv, dtype, compiled, monkeypatch, tmp_path):
    from tests.support.mujoco_reference.kernel_compare import metrics

    monkeypatch.setitem(POSE, 'zero', POSE['empty'])
    mjm, layout, candidates, contacts = _scene(dtype, ('zero', 'two', 'one'))
    forward, inverse = mixed_width_slot_map(layout, 3, candidates, contacts)
    capacity = forward.shape[1] + 1
    points = np.zeros((3, capacity, 13), np.float32)
    geom = np.empty((3, capacity, 2), np.int32)
    geom[:] = [mjm.geom(name).id for name in ('ball', 'cyl')]
    dim = np.full((3, capacity, 1), 3, np.int32)
    active = np.zeros_like(dim)
    for scene, (records, previous) in enumerate(zip(contacts, (0, 2, 1), strict=True)):
        count = len(records['dim'])
        assert count == previous + 1
        np.testing.assert_array_equal(records['geom'][previous], geom[scene, previous])
        assert forward[scene, previous] == 2 and inverse[scene, 2] == previous
        points[scene, :count] = _points(records)
        geom[scene, :count] = records['geom']
        dim[scene, :count, 0] = records['dim']
        active[scene, :count, 0] = records['active']
    features = [_points({key: field[scene] for key, field in candidates.items()}) for scene in range(3)]
    args = (np.asarray(features, np.float32),
            candidates['active'][:, :, None].astype(np.int32), points, geom, dim, active)
    ids = (np.arange(nenv) + single) % len(contacts)
    alone = _run_batch(layout, [arg[single:single + 1] for arg in args], compiled, tmp_path / 'single')
    mixed = _run_batch(layout, [arg[ids] for arg in args], compiled, tmp_path / 'mixed')
    expected = (np.pad(forward, ((0, 0), (0, 1)), constant_values=-1), inverse)
    for name, batch, isolated, reference in zip(('to_slot', 'to_record'), mixed, alone, expected, strict=True):
        check = metrics.check_array(name, batch, reference[ids], 0, 0, dtype, exact_int=True)
        assert check.ok, check.line()
        np.testing.assert_array_equal(batch[ids == single], np.broadcast_to(isolated, batch[ids == single].shape))
