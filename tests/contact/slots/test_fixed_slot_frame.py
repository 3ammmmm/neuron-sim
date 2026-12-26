from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.sensors.contact.sensor_contact_gather import gather
from tests.support.compiled import namespace


def _fixture(nenv, dtype):
    group = (nenv + 127) // 128
    lanes = 128 * group
    table = np.full((lanes, 3, 3, 3), -17, dtype)
    slot = np.full((lanes, 5), -1, np.int32)
    valid = np.zeros(slot.shape, np.int32)
    expected = np.zeros((*slot.shape, 3, 3), np.float64)
    for env in range(nenv):
        hole = (1, 0, None, None)[env % 4]
        records = {}
        for row in range(3):
            if row == hole or env % 4 == 3:
                continue
            angle = (.005, -.55, .72)[row] + .0001 * (env % 137)
            quat = np.zeros(4, dtype)
            quat[0], quat[2 if row == 0 else 1] = np.cos(angle), np.sin(angle)
            table[env, row] = quat_to_mat(quat)
            basis = np.empty(9)
            mujoco.mju_quat2Mat(basis, quat.astype(np.float64))
            records[row] = basis.reshape(3, 3)
        slot[env, :3] = np.roll([2, 0, 1], env % 3)
        slot[env, 3] = 2
        for query, row in enumerate(slot[env, :3]):
            if row in records:
                valid[env, query] = 1
                expected[env, query] = records[row]
    return table, slot, valid, expected


def _probe(group, slots, queries):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import fixed_slot_frame as _fixed_slot_frame

    cx = _conv.Context(group)
    table = cx.temp(slots, 9)
    slot, valid = (cx.temp(queries, 1, nl.int32) for _ in range(2))
    before = cx.live
    frame = _fixed_slot_frame.emit(cx, table, slot, valid)
    assert cx.live == before + 4 * group * queries * 9 and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = (slot.slot, valid.slot, frame.slot)

    @nki.jit
    def kernel(frames, indices, flags):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, src in enumerate((frames, indices, flags)):
            nisa.dma_copy(dst=tiles[num], src=src)
        _fixed_slot_frame.execute_ops(tiles, ops)
        results = []
        for num in targets:
            out = nl.ndarray(shapes[num], dtypes[num], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[num])
            results.append(out)
        return tuple(results)

    return kernel


def test_float64_reference():
    table, slot, valid, expected = _fixture(7, np.float64)
    frame, = gather(valid.astype(bool), slot, table)
    np.testing.assert_array_equal(frame, expected)
    testing.assert_fields({'contact_frame': frame}, {'contact_frame': expected}, 'contact_assemble')


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_fixed_slot_frame(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    table, slot, valid, expected = _fixture(nenv, np.float32)
    group = len(table) // 128
    queries = slot.shape[1]
    args = (table.reshape(128, group, -1, 9), slot.reshape(128, group, queries, 1),
            valid.reshape(128, group, queries, 1))
    kernel = _probe(group, table.shape[1], queries)
    if compiled:
        compile_trn2 = namespace()['compile_trn2']
        neff, outputs = compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    got_slot, got_valid, got_frame = outputs
    got = dict(slot=got_slot.reshape(slot.shape), valid=got_valid.reshape(valid.shape),
               contact_frame=got_frame.reshape(expected.shape))
    testing.assert_fields(got, dict(slot=slot, valid=valid, contact_frame=expected), 'contact_assemble',
                          dtype=np.float32)
    selected, = gather(valid.astype(bool), slot, table)
    np.testing.assert_array_equal(got['contact_frame'], selected, strict=True)
