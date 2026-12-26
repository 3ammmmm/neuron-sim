from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.slots.multirecord_slot_map import multirecord_slot_map
from tests.contact.slots.test_multirecord_slot_map import FIELDS, SEGMENT, _scene
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run


def _probe(layout, capacity, groups):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import uncapped_multi_slot_maps as device

    cx = _conv.Context(groups)
    inputs = [cx.temp(rows, width, dtype) for rows, width, dtype in (
        (layout.ncand, 13, nl.float32), (layout.ncand, 1, nl.int32), (capacity, 13, nl.float32),
        (capacity, 2, nl.int32), (capacity, 1, nl.int32), (capacity, 1, nl.int32))]
    borrowed = cx.live
    outputs = device.emit(cx, layout, 3, *inputs)
    assert cx.live == borrowed + groups * 4 * (capacity + layout.ncon_max)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(tile.slot for tile in outputs)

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

    return kernel


def _points(fields):
    return np.column_stack([fields[name].reshape(len(fields['dist']), -1) for name in FIELDS])


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('case,nenv,dtype,tied', [('double', 1, np.float64, False), ('hole', 7, np.float32, False),
                                                ('exchange', 129, np.float32, False), ('tie', 7, np.float32, True)])
def test_maps(compiled, case, nenv, dtype, tied, tmp_path, monkeypatch):
    poses = [(0, 0, 0)] if case == 'double' else [(0, .5, 0), (.5, 0, 0), (.5, .5, 1)]
    mjm, model, data, sources = _scene(dtype, poses, tied)
    layout, params = make_contact_layout(model), make_contact_params(model.cast(dtype))
    capacity, groups = layout.ncon_max + 1, (nenv + 127) // 128
    lanes = groups * 128
    args = [np.zeros((lanes, rows, width), kind) for rows, width, kind in (
        (layout.ncand, 13, np.float32), (layout.ncand, 1, np.int32), (capacity, 13, np.float32),
        (capacity, 2, np.int32), (capacity, 1, np.int32), (capacity, 1, np.int32))]
    expected = []
    group = np.flatnonzero(params.dim == 3)
    slots = np.flatnonzero(layout.contact_dim == 3)
    for env in range(nenv):
        scene = (env + env // 128) % len(poses)
        source = sources[scene]
        order = np.arange(len(source['dim']))
        if env % 2 == 0:
            order = order[::-1]
        records = {name: values[order] for name, values in source.items()}
        candidates = {name: getattr(data, 'cand_' + name)[scene] for name in FIELDS}
        candidates['active'] = candidates['dist'] < params.includemargin
        pair_rows = np.flatnonzero(np.any(records['geom'] == mjm.geom('cap').id, axis=1))
        assert len(pair_rows) == (0 if scene == 2 else 2)
        if case == 'exchange' and scene != 2:
            keep = group[-2 + scene]
            keep_pos = candidates['pos'][keep]
            drop = pair_rows[np.argmax(np.linalg.norm(records['pos'][pair_rows] - keep_pos, axis=1))]
            records = {name: np.delete(values, drop, axis=0) for name, values in records.items()}
            candidates['active'][group[-1 - scene]] = False
        forward, inverse = multirecord_slot_map(layout, 3, candidates, records)
        if case == 'hole' and scene == 0:
            assert inverse[slots[0]] >= 0 and inverse[slots[1]] == -1 and inverse[slots[2]] >= 0
        if case == 'exchange' and scene != 2:
            np.testing.assert_array_equal(inverse[slots[-2:]] >= 0, [scene == 0, scene == 1])
        rows = np.flatnonzero(forward >= 0)
        chosen = group[np.searchsorted(slots, forward[rows])]
        if len(rows):
            got = {'contact_' + name: candidates[name][chosen] for name in FIELDS}
            want = {'contact_' + name: records[name][rows].reshape(got['contact_' + name].shape) for name in FIELDS}
            testing.assert_fields(got, want, SEGMENT, dtype=dtype)
        count = len(forward)
        args[0][env], args[1][env, :, 0] = _points(candidates), candidates['active']
        args[2][env, :count] = _points(records)
        args[3][env, :count] = records['geom'][:, ::-1] if env % 2 else records['geom']
        args[4][env, :count, 0], args[5][env, :count, 0] = records['dim'], records['active']
        args[3][env, count:], args[4][env, count:] = records['geom'][0], 3
        forward = np.pad(forward, (0, capacity - count), constant_values=-1)
        legal = [(forward, inverse)]
        if tied and len(pair_rows):
            np.testing.assert_array_equal(_points(records)[pair_rows[0]], _points(records)[pair_rows[1]])
            alternate, back = forward.copy(), inverse.copy()
            alternate[pair_rows], back[forward[pair_rows]] = forward[pair_rows[::-1]], pair_rows[::-1]
            legal.append((alternate, back))
        expected.append(legal)
    kernel = _probe(layout, capacity, groups)
    result = _run(kernel, [arg.reshape(128, groups, *arg.shape[1:]) for arg in args], compiled, tmp_path)
    for table, width in zip(result, (capacity, layout.ncon_max), strict=True):
        assert table.dtype == np.int32 and table.shape == (128, groups, 1, width)
        np.testing.assert_array_equal(table.reshape(lanes, -1)[nenv:], -1)
    for env, legal in enumerate(expected):
        tables = [table.reshape(lanes, -1)[env] for table in result]
        if not any(all(np.array_equal(table, ref) for table, ref in zip(tables, item, strict=True)) for item in legal):
            pytest.fail(f'env {env}: got {tables}, legal maps {legal}')


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_three_record_cost(compiled, tmp_path):
    """The optimum costs sqrt(41)+sqrt(2), not 5+sqrt(10) as squared costs would choose."""
    layout = SimpleNamespace(ncand=3, ncon_max=3, candidates={(4, 7, 3): ((0, 0, 3),)}, contact_dim=(3, 3, 3))
    shape = (128, 1, 3)
    candidates, points = (np.zeros((*shape, 13), np.float32) for _ in range(2))
    candidates[..., 3:5] = [[2, 1], [0, -2], [20, 20]]
    points[..., 3:5] = [[-1, -3], [20, 20], [-3, -3]]
    valid = np.ones((*shape, 1), np.int32)
    geom = np.broadcast_to(np.array([7, 4], np.int32), (*shape, 2)).copy()
    args = (candidates, valid, points, geom, 3 * valid, valid.copy())
    forward, inverse = _run(_probe(layout, 3, 1), args, compiled, tmp_path)
    for table, reference in ((forward, [1, 2, 0]), (inverse, [2, 0, 1])):
        np.testing.assert_array_equal(table.reshape(-1, 3), np.broadcast_to(reference, (128, 3)))


@pytest.mark.simulator
def test_capped_group(monkeypatch):
    _, model, _, _ = _scene(np.float32, [(0, 0, 0)], False)
    layout = make_contact_layout(model)
    with pytest.raises(ValueError, match='uncapped'):
        _probe(replace(layout, contact_dim=layout.contact_dim[:-1]), 4, 1)
