from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.core.test_contact_slot_force_address import witness as witness  # noqa: F401


def caller(group, slots, rows, width):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.core import contact_slot_force_rows as device
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    records = cx.temp(slots, 3, nl.int32)
    force = cx.temp(max(1, rows), 1)
    outputs = device.emit(cx, records.cols(0), records.cols(1), records.cols(2), force.rows(0, rows), width)
    dests = tuple(tile.slot for tile in outputs)
    assert cx.live == 4 * group * (slots * 3 + max(1, rows) + slots * width * 3)
    assert cx.peak <= _conv.CAPACITY
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(intervals, forces):
        tiles = [nl.ndarray(shapes[slot], dtypes[slot], buffer=nl.sbuf) for slot in range(len(shapes))]
        nisa.dma_copy(dst=tiles[0], src=intervals)
        nisa.dma_copy(dst=tiles[1], src=forces)
        device.execute_ops(tiles, ops)
        result = []
        for dest in dests:
            out = nl.ndarray(shapes[dest], dtypes[dest], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[dest])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


def check(records, force, index, raw, nenv, compiled, path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    group = (nenv + 127) // 128
    lanes = (np.arange(nenv) + np.arange(nenv) // 128) % len(records)
    lanes = np.pad(lanes, (0, 128 * group - nenv), mode='edge')

    def pack(field):
        return field[lanes].reshape(128, group, *field.shape[1:])

    kernel, peak = caller(group, records.shape[1], force.shape[1], index.shape[2])
    physical = force if force.shape[1] else np.full((len(force), 1), -77., np.float32)
    args = [pack(records), pack(physical[..., None])]
    if compiled:
        result, _, counts = compile_program(SimpleNamespace(function=kernel), args, path)
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    for actual, expected in zip(result, (index, (index >= 0).astype(np.int32), raw), strict=True):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual.view(np.uint32), pack(expected).view(np.uint32), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('reserved,nenv', [(False, 7), (True, 129)], ids=['source', 'assembled'])
def test_slot_force_address(witness, reserved, nenv, compiled, tmp_path):  # noqa: F811
    mjm, model, sources, dtype, starts, c_address, _ = witness
    for env, source in enumerate(sources):
        source.efc_force[:] = (np.arange(source.nefc) + 1) * (-.25 if env else .125)
    data = put_data(mjm, sources, model, dtype)
    start = np.broadcast_to(starts, c_address.shape) if reserved else data.efc_pos[:, starts] - 1
    stop = np.where(data.efc_active[:, starts], start + 4, start)
    records = np.stack((data.contact_cand, start, stop), axis=-1).astype(np.int32)
    force = data.efc_force if reserved else np.stack([source.efc_force for source in sources])
    index = np.full((*c_address.shape, 4), -1, np.int32)
    raw = np.zeros(index.shape, np.float32)
    for env, slot in zip(*np.nonzero(c_address >= 0), strict=True):
        source_rows = c_address[env, slot] + np.arange(4)
        index[env, slot] = starts[slot] + np.arange(4) if reserved else source_rows
        raw[env, slot] = sources[env].efc_force[source_rows]
    check(records, force.astype(np.float32), index, raw, nenv, compiled, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_nonmonotone_partial_ranges(compiled, tmp_path):
    records = np.array([[(0, 4, 5), (-1, 1, 4), (9, 1, 3), (3, 3, 3)]], np.int32)
    force = np.array([[10., -0., -3.25, 80., .125]], np.float32)
    index = np.array([[[4, -1, -1], [-1, -1, -1], [1, 2, -1], [-1, -1, -1]]], np.int32)
    raw = np.array([[[.125, 0, 0], [0, 0, 0], [-0., -3.25, 0], [0, 0, 0]]], np.float32)
    check(records, force, index, raw, 1, compiled, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('rows', [0, 2], ids=['empty', 'full'])
def test_boundary(rows, compiled, tmp_path):
    records = np.array([[(7, 1, 2), (0, 0, 1)]] if rows else [[(-1, -1, -1)] * 2], np.int32)
    force = np.array([[-5., 7.]], np.float32)[:, :rows]
    index = np.array([[[1], [0]]] if rows else [[[-1], [-1]]], np.int32)
    raw = np.array([[[7.], [-5.]]] if rows else [[[0.], [0.]]], np.float32)
    check(records, force, index, raw, 1, compiled, tmp_path)
