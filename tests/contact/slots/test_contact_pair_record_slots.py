from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.support import compiled as compiled_support
from tests.support.cases.contact_slot_witness import build_witness as build_slot_witness
from tests.contact.convex_ccd.test_multipoint_candidate_identity import FIELDS, SEGMENT, build_witness


def _run(compiled, directory, start, *arrays):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.slots import contact_pair_record_slots as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    nenv = len(arrays[0])
    group = (nenv + 127) // 128
    cx = _conv.Context(group)
    tiles, args = [], []
    for data in arrays:
        dtype = nl.int32 if data.dtype == np.int32 else nl.float32
        tiles.append(cx.temp(*data.shape[1:], dtype))
        padded = np.zeros((128 * group, *data.shape[1:]), np.int32 if dtype == nl.int32 else np.float32)
        padded[:nenv] = data
        args.append(padded.reshape(128, group, *data.shape[1:]))
    initial = cx.live
    position, valid = device.emit(cx, *tiles, start)
    assert cx.live == initial + 8 * group * position.shape[0]
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = (position.slot, valid.slot)

    @nki.jit
    def probe(candidates, active, records, present):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, src in enumerate((candidates, active, records, present)):
            nisa.dma_copy(dst=slots[index], src=src)
        _conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm) for index in outputs]
        for offset, index in enumerate(outputs):
            nisa.dma_copy(dst=result[offset], src=slots[index])
        return result[0], result[1]

    if compiled:
        compiler = compiled_support.namespace()
        neff, actual = compiler['compile_trn2'](probe, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            actual = nki.simulate(probe)(*args)
    for output, index, empty in zip(actual, outputs, (-1, 0), strict=True):
        assert output.shape == shapes[index] and output.dtype == np.int32
        np.testing.assert_array_equal(output.reshape(-1, position.shape[0])[nenv:], empty)
    return tuple(output.reshape(-1, position.shape[0])[:nenv] for output in actual)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('dtype,tied,nenv', [(np.float64, False, 7), (np.float32, False, 129), (np.float32, True, 2)])
def test_c_records(monkeypatch, tmp_path, compiled, dtype, tied, nenv):
    witness = build_witness(dtype, tied)
    contact, result = witness.source.contact, witness.candidates
    layout = make_contact_layout(witness.model)
    dim = contact.dim[0]
    ((_, first, count),) = layout.candidates[*sorted(contact.geom[0]), dim]
    indices = first + np.arange(count)
    group_slots = np.flatnonzero(layout.contact_dim == dim)
    params = make_contact_params(witness.model.cast(dtype))
    start = int(np.count_nonzero(params.dim[:first] == dim))
    env = np.arange(nenv)
    order = (env[:, None] + np.arange(2)) % 2
    candidates = np.broadcast_to(result.cand_pos[0, indices], (nenv, count, 3))
    active = np.tile(result.cand_dist[0, indices] < params.includemargin[indices], (nenv, 1))
    active[env % 6 == 2, 0] = False
    active[env % 6 == 3, 1] = False
    active[env % 6 == 4] = False
    present = (contact.dist < contact.includemargin)[order]
    present[env % 6 == 2] &= order[env % 6 == 2] != 0
    present[env % 6 == 3] &= order[env % 6 == 3] != 1
    present[env % 6 == 4] = False
    present[env % 6 == 5, 1] = False
    position, valid = _run(compiled, tmp_path, start, candidates, active[..., None].astype(np.int32),
                           contact.pos[order], present[..., None].astype(np.int32))
    np.testing.assert_array_equal(valid, present)
    row_positions = [np.flatnonzero(witness.row_at_slot[group_slots] == row).item() for row in range(count)]
    expected = np.where(present, np.asarray(row_positions)[order], -1)
    if tied:
        assert all(np.array_equal(*getattr(contact, field)) for field in FIELDS)
        np.testing.assert_array_equal(np.sort(position, axis=1), np.sort(expected, axis=1))
    else:
        np.testing.assert_array_equal(position, expected)
    claimed = witness.candidate_at_slot[group_slots[position[present]]]
    assert np.all(claimed >= 0)
    got = {'contact_' + field: getattr(result, 'cand_' + field)[0, claimed] for field in FIELDS}
    want = {'contact_' + field: getattr(contact, field)[order[present]].reshape(got['contact_' + field].shape)
            for field in FIELDS}
    testing.assert_fields(got, want, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_single_pair_in_middle_slot(tmp_path, compiled):
    _, model, sources, tables = build_slot_witness()
    data = loader.make_data(model, len(sources)).replace(
        geom_xpos=np.stack([source.geom_xpos for source in sources]),
        geom_xmat=np.stack([source.geom_xmat.reshape(-1, 3, 3) for source in sources]))
    candidates = contact_assemble.run(model, data)
    pair = tables[0][1]
    indices = slice(pair.candidate, pair.candidate + 1)
    records = np.zeros((len(sources), 1, 3))
    present = np.zeros((len(sources), 1, 1), np.int32)
    for env, source in enumerate(sources):
        for contact in source.contact:
            if tuple(contact.geom) == pair.geom and contact.dist < contact.includemargin:
                records[env, 0] = contact.pos
                present[env, 0] = 1
    active = candidates.cand_dist[:, indices] < make_contact_params(model).includemargin[indices]
    position, valid = _run(compiled, tmp_path, pair.candidate, candidates.cand_pos[:, indices],
                           active[..., None].astype(np.int32), records, present)
    expected = np.array([[table[1].slot if table[1].contact is not None else -1] for table in tables])
    np.testing.assert_array_equal(position, expected)
    np.testing.assert_array_equal(valid, expected >= 0)
    for env in np.flatnonzero(valid[:, 0]):
        contact = sources[env].contact[tables[env][1].contact]
        got = {'contact_' + field: getattr(candidates, 'cand_' + field)[env, position[env, 0]] for field in FIELDS}
        want = {'contact_' + field: np.asarray(getattr(contact, field)).reshape(got['contact_' + field].shape)
                for field in FIELDS}
        testing.assert_fields(got, want, 'narrowphase_plane_sphere')


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('rows', [1, 2])
def test_middle_hole_and_global_distance(tmp_path, compiled, rows):
    candidates = np.array([[[2, 3, 0], [0, 0, 0], [0, 2, 0]]], np.float32)
    records = np.array([[[0, 0, 0], [0, 1, 0]]], np.float32)[:, :rows]
    active = np.array([[[1], [0], [1]]], np.int32)
    position, valid = _run(compiled, tmp_path, 8, candidates, active, records, np.ones((1, rows, 1), np.int32))
    np.testing.assert_array_equal(position, [[10]] if rows == 1 else [[8, 10]])
    np.testing.assert_array_equal(valid, np.ones((1, rows), np.int32))


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_two_records_one_candidate(tmp_path, compiled):
    records = np.array([[[1, 0, 0], [-1, 0, 0]], [[1, 0, 0], [-1, 0, 0]]], np.float32)
    candidates = np.array([[[-1, 0, 0]], [[1, 0, 0]]], np.float32)
    position, valid = _run(compiled, tmp_path, 5, candidates, np.ones((2, 1, 1), np.int32), records,
                           np.ones((2, 2, 1), np.int32))
    np.testing.assert_array_equal(position, [[-1, 5], [5, -1]])
    np.testing.assert_array_equal(valid, [[0, 1], [1, 0]])
