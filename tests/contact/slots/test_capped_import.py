import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.capped_contact_import.reference import capped_contact_import
from tests.contact.slots.test_capped_contact_import import FIELDS, _model, _source
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run

BANKS = ({'dist': 1, 'pos': 3, 'frame': 9, 'friction': 5, 'solref': 2, 'solreffriction': 2,
          'solimp': 5, 'includemargin': 1}, {'geom': 2, 'dim': 1, 'cand': 1, 'efc_address': 1})


def _views(banks):
    fields = {}
    for bank, widths in zip(banks, BANKS, strict=True):
        offset = 0
        for name, width in widths.items():
            fields[name] = bank.cols(offset, width)
            offset += width
    return fields


def _probe(group, rows, slots, counters, capacity):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.slots.capped_contact_import import kernel as port
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    banks = [cx.temp(count, sum(widths.values()), dtype) for count in (rows, slots)
             for widths, dtype in zip(BANKS, (nl.float32, nl.int32), strict=True)]
    valid, diag = cx.temp(rows, 1, nl.int32), cx.temp(1, counters + 2, nl.int32)
    borrowed = cx.live
    port.emit(cx, valid, _views(banks[:2]), 1, capacity, 3, _views(banks[2:]), diag.cols(0), diag.cols(1),
              diag.cols(2, counters))
    assert cx.live == borrowed and not any(tile.slot in cx.free for tile in (*banks, valid, diag))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(records, keys, prior, prior_keys, bits, diagnostics):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate((records, keys, prior, prior_keys, bits, diagnostics)):
            nisa.dma_copy(dst=tiles[index], src=arg)
        port.execute_ops(tiles, ops)
        outputs = []
        for index in (2, 3, 5):
            out = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            outputs.append(out)
        return tuple(outputs)

    return kernel, shapes[:6], cx.peak


def _pack(fields, widths, leading):
    return np.concatenate([fields[name].reshape(*leading, width) for name, width in widths.items()], axis=-1)


def _slot_fields(data, address):
    return {**{name: getattr(data, 'contact_' + name) for name in (*FIELDS, 'cand')}, 'efc_address': address}


def _table(mjm, pose, dtype, candidate, swap=False):
    source = _source(mjm, pose, dtype)
    table = {name: getattr(source.contact, name).copy() for name in (*FIELDS, 'efc_address')}
    table['cand'] = np.array([candidate[*item.geom, item.dim] for item in source.contact], np.int32)
    if swap:
        table['dist'] = _source(mjm, pose[::-1], dtype).contact.dist.copy()
    return table


@pytest.mark.parametrize('pose', [(2, 1, 2), (3, 1, 2)])
def test_float64_source_order(pose):
    mjm = _model()
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    table = _table(mjm, pose, np.float64, candidate)
    data = loader.make_data(model, 1, np.float64)
    result, address = capped_contact_import(data, [table], 1, 2, 3, np.full_like(data.contact_cand, -1))
    rows = sorted(np.flatnonzero(table['dim'] == 3), key=table['dist'].__getitem__)[:2]
    for key, value in _slot_fields(result, address).items():
        expected = table[key][rows].reshape(2, *value.shape[2:])
        np.testing.assert_array_equal(value[0, 1:3], expected, strict=True, err_msg=key)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('poses,nenv,capacity,swap', [
    ([(8, 1, 8), (8, 8, 8)], 7, 2, False), ([(8, 2, 1)], 1, 2, False),
    ([(3, 1, 2), (1, 2, 3), (8, 2, 8)], 129, 2, True), ([(2, 1, 2)], 1, 2, False),
    ([(3, 1, 2)], 1, 0, False),
], ids=['underfull-empty', 'exact', 'overflow-swap', 'cutoff-tie', 'zero-capacity'])
def test_import(poses, nenv, capacity, swap, compiled, tmp_path, monkeypatch):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference.kernel_compare import metrics

    mjm = mjref.round_model_f32(_model())
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    candidate = {key: entries[0][1] for key, entries in layout.candidates.items()}
    data = loader.make_data(model, nenv, np.float32)
    slots, counters = layout.ncon_max, data.overflow_count.shape[1]
    address = np.zeros((nenv, slots), np.int32)
    for value in _slot_fields(data, address).values():
        value[:] = np.arange(value.size).reshape(value.shape) + 17
    address[:] += 2**24
    data.overflow_count[:] = 2**24 + 1 + np.arange(counters)
    data.flags[:] = 33
    data.contact_cand[1::2, 0] = -1
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    rows = 6
    kernel, shapes, _ = _probe(group, rows, slots, counters, capacity)
    tolerance = metrics.Tolerances.load()
    for step in range(1 + swap):
        tables = [_table(mjm, pose, np.float32, candidate, swap=step) for pose in poses]
        contacts = [tables[env % len(tables)] for env in range(nenv)]
        bits = np.zeros((nenv, rows), np.int32)
        args = []
        for widths, dtype in zip(BANKS, (np.float32, np.int32), strict=True):
            bank = np.full((nenv, rows, sum(widths.values())), -99, dtype)
            for env, table in enumerate(contacts):
                indices = np.delete(np.arange(rows), env % rows)[:len(table['dim'])]
                bits[env, indices] = 1
                if 'dim' in widths:
                    bank[env, :, 2:4] = (3, 1)
                bank[env, indices] = _pack(table, widths, (len(indices),))
            args.append(bank)
        before = _slot_fields(data, address)
        diag = np.column_stack((data.ncon, data.flags, data.overflow_count))
        args.extend([*(_pack(before, widths, (nenv, slots)) for widths in BANKS), bits, diag])
        folder = tmp_path / str(step)
        folder.mkdir()
        physical = [arg[lanes].reshape(shape) for arg, shape in zip(args, shapes, strict=True)]
        floats, integers, diag = _run(kernel, physical, compiled, folder)
        got = {}
        for bank, widths in zip((floats, integers), BANKS, strict=True):
            offset = 0
            for name, width in widths.items():
                got[name] = bank[..., offset:offset + width].reshape(-1, *before[name].shape[1:])
                offset += width

        reference, ref_address = capped_contact_import(data, contacts, 1, capacity, 3, address)
        want = {key: value[lanes] for key, value in _slot_fields(reference, ref_address).items()}
        actual_rows, c_rows = [], []
        for lane, env in enumerate(lanes):
            table = contacts[env]
            ranked = sorted(np.flatnonzero(table['dim'] == 3), key=table['dist'].__getitem__)
            used = set()
            for slot, row in enumerate(ranked[:capacity], 1):
                match, = [other for other in ranked if table['cand'][other] == got['cand'][lane, slot]]
                score, chosen = table['dist'][[row, match]]
                assert match not in used and abs(score - chosen) <= 16 * np.finfo(np.float32).eps * max(
                    abs(score), abs(chosen))
                used.add(match)
                actual_rows.append({name: value[lane, slot] for name, value in got.items()})
                c_rows.append({name: table[name][match].reshape(before[name].shape[2:]) for name in got})
                if want['cand'][lane, slot] != table['cand'][match]:
                    for name in want:
                        want[name][lane, slot] = c_rows[-1][name]
        for name in got:
            np.testing.assert_array_equal(got[name], want[name], strict=True, err_msg=name)
        if c_rows:
            actual = {'contact_' + key: np.stack([row[key] for row in actual_rows]) for key in got}
            expected = {'contact_' + key: np.stack([row[key] for row in c_rows]) for key in got}
            testing.assert_fields(actual, expected, 'contact_assemble', dtype=np.float32)
            for key, value in actual.items():
                limits = (0, 0) if value.dtype.kind == 'i' else tolerance.lookup('contact_assemble', key, 'kernel')
                result = metrics.check_array(key, value, expected[key], *limits, np.float32)
                assert result.ok, result.line()
        diag = diag.reshape(len(lanes), -1)
        np.testing.assert_array_equal(diag, np.column_stack((reference.ncon, reference.flags,
                                                            reference.overflow_count))[lanes], strict=True)
        data = data.replace(**{'contact_' + key: value[:nenv] for key, value in got.items() if key != 'efc_address'},
                            ncon=diag[:nenv, 0], flags=diag[:nenv, 1], overflow_count=diag[:nenv, 2:])
        address = got['efc_address'][:nenv]
