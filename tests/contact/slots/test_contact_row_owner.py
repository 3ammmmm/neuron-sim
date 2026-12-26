from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support.cases.contact_slot_witness import build_witness
from tests.constraint.core.test_efc_jac import compile_program
from tests.scenarios.test_contact_slot_row_owner import contact_row_owners


def caller(count, nrow, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.slots import contact_row_owner as device
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    records = cx.temp(count, 3, nl.int32)
    owner, valid = device.emit(cx, records.cols(0), records.cols(1), records.cols(2), nrow)
    assert cx.live == 4 * group * (count * 3 + 2 * nrow)
    assert cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    outputs = (owner.slot, valid.slot)

    @nki.jit
    def kernel(intervals):
        tiles = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=tiles[0], src=intervals)
        device.execute_ops(tiles, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[slot])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


def witness(dtype, reserved):
    model, _, sources, environments = build_witness()
    nrow = sum(len(record.rows) for record in environments[0])
    cases = []
    for source, candidates in zip(sources, environments, strict=True):
        source.qpos[:] = (source.qpos + .001).astype(dtype)
        source.qvel[:] = source.qvel.astype(dtype)
        mujoco.mj_forward(model, source)
        given = []
        for record in reversed(candidates):
            begin = end = -1
            if record.contact is not None:
                contact = source.contact[record.contact]
                assert tuple(contact.geom) == record.geom
                begin = record.rows[0] if reserved else contact.efc_address
                end = begin + 2 * (contact.dim - 1)
            given.append((record.slot, begin, end))

        expected = np.full(nrow, -1, np.int32)
        keys = contact_row_owners(source, candidates)
        by_slot = {record.slot: record for record in candidates}
        for c_row, (slot, _, offset) in enumerate(keys):
            expected[by_slot[slot].rows[offset] if reserved else c_row] = slot
        cases.append((given, expected))
    assert not np.array_equal(cases[0][1], cases[1][1])
    return cases


def check(cases, nenv, compiled, path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    inputs, owners = zip(*(cases[(index + index // 128) % len(cases)] for index in range(nenv)), strict=True)
    group = (nenv + 127) // 128
    lanes = np.minimum(np.arange(128 * group), nenv - 1)
    records = np.array(inputs, np.int32)[lanes].reshape(128, group, -1, 3)
    expected = np.stack(owners, dtype=np.int32)[lanes]
    kernel, peak = caller(records.shape[2], expected.shape[1], group)
    if compiled:
        result, _, counts = compile_program(SimpleNamespace(function=kernel), [records], path)
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(records)
    for actual, want in zip(result, (expected, (expected >= 0).astype(np.int32)), strict=True):
        np.testing.assert_array_equal(actual, want.reshape(128, group, -1, 1), strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('reserved,nenv', [(False, 7), (True, 129)], ids=['c_rows', 'reserved_rows'])
def test_witness_rows(compiled, dtype, reserved, nenv, tmp_path):
    check(witness(dtype, reserved), nenv, compiled, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_given_intervals(compiled, tmp_path):
    wide = 2**24 + 1
    check([([(0, 6, 7), (9, 1, 1), (wide, 2, 5)], [-1, -1, wide, wide, wide, -1, 0])], 1, compiled, tmp_path)
