import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots.capped_contact_import.reference import capped_contact_import
from neuron_sim.contact.slots.uncapped_contact_import import uncapped_contact_import
from tests.contact.slots.test_capped_contact_import import _model
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run
from tests.contact.slots.test_mixed_import import _points
from tests.contact.slots.test_capped_import import _pack, _slot_fields
from tests.contact.slots.test_mixed_group_forward_records import _check_slots, _frame


def _launch(kernel, args, compiled, directory):
    """One batch of ``kernel``: the trn2 compiled program, or ``Kernel.simulate_batch`` (the NKI simulator)."""
    if compiled:
        return _run(kernel.function, args, compiled, directory)
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*args)


def _scene(tmp_path, fixed_dim, dtype):
    from tests.support.mujoco_reference import mjref

    path = tmp_path / 'mixed.xml'
    mujoco.mj_saveLastXML(str(path), _model())
    root = ET.parse(path).getroot()
    root.find('custom/numeric').set('data', '3')
    for index in (5, 6):
        root.find('worldbody').append(ET.fromstring(f'<body><joint type="slide" axis="0 0 1"/>'
                                                    f'<geom name="ball{index}" size=".25"/></body>'))
        ET.SubElement(root.find('contact'), 'pair', geom1='base', geom2=f'ball{index}')
    mjm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    capped_dim = 4 - fixed_dim
    mjm.pair_dim[:] = (fixed_dim, capped_dim, fixed_dim, capped_dim, capped_dim, fixed_dim, capped_dim)
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    ids = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    return mjm, model, layout, ids, np.flatnonzero(layout.contact_dim == capped_dim)


FIRST = (1.08, 1.03, 1.50, 1.10, 1.18, 1.05, 1.12)
SWAP = (1.08, 1.18, 1.50, 1.10, 1.03, 1.05, 1.12)
TIE = (1.08, 1.03, 1.50, 1.10, 1.12, 1.05, 1.12)
EMPTY = (1.50,) * 7


def _reference(data, records, candidates, layout, fixed_dim, group):
    interim, address = uncapped_contact_import(data, layout, fixed_dim, candidates, records)
    return capped_contact_import(interim, records, group[0], len(group), 4 - fixed_dim, address)


@pytest.mark.parametrize('fixed_dim', [1, 3])
def test_float64_c_order(tmp_path, monkeypatch, fixed_dim):
    mjm, model, layout, ids, group = _scene(tmp_path, fixed_dim, np.float64)
    sources, rows, candidates = _frame(mjm, model, [TIE], np.float64, ids)
    before = loader.make_data(model, 1, np.float64)
    data, address = _reference(before, rows, candidates, layout, fixed_dim, group)
    _check_slots(sources[0], 0, layout, fixed_dim, ids, before, data, address)


def _inputs(kernel, data, address, rows, candidates, lanes):
    from neuron_sim.contact.slots import mixed_contact_groups as port

    fields = _slot_fields(data, address)
    banks = []
    for widths, dtype in ((port.REAL, np.float32), (port.PACKED_KEYS, np.int32)):
        bank = np.full((data.nenv, kernel.shapes[2][2], sum(widths.values())), -91, dtype)
        for env, table in enumerate(rows):
            count = len(table['dim'])
            if 'valid' in widths:
                bank[env, :, 2] = table['dim'][-1] if count else 1
                bank[env, :, -1] = 0
            bank[env, :count] = _pack(dict(table, valid=np.ones(count)), widths, (count,))
        banks.append(bank)
    slots = [_pack(fields, widths, data.contact_cand.shape) for widths in (port.REAL, port.KEYS)]
    diag = np.column_stack((data.ncon, data.flags, data.overflow_count))
    arrays = (_points(candidates), candidates['active'], *banks, *slots, diag)
    return [array[lanes].astype(dtype).reshape(shape) for array, shape, dtype in
            zip(arrays, kernel.shapes, kernel.dtypes, strict=True)]


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('fixed_dim,nenv,frames', [
    (3, 7, (FIRST, SWAP)), (1, 129, (FIRST, SWAP)), (1, 1, (TIE,)), (3, 1, (FIRST, EMPTY, SWAP)),
], ids=['capped-first', 'fixed-first-tail', 'cutoff-tie', 'retire-refill'])
def test_mixed_groups(fixed_dim, nenv, frames, compiled, monkeypatch, tmp_path):
    from neuron_sim.contact.slots import mixed_contact_groups as port
    from neuron_sim.runtime import conv as _conv
    from tests.support.mujoco_reference.kernel_compare import metrics

    mjm, model, layout, ids, group = _scene(tmp_path, fixed_dim, np.float32)
    data = loader.make_data(model, nenv, np.float32)
    address = np.full_like(data.contact_cand, -1)
    data.overflow_count[:] = 2**24 + 1
    data.flags[:] = 1
    kernel = port.build(model, (nenv + 127) // 128)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    lanes = np.arange(128 * kernel.G) % nenv
    tolerance = metrics.Tolerances.load()
    fixed_slots = layout.contact_dim == fixed_dim
    for step, pose in enumerate(frames):
        poses = [pose if env % 2 == 0 else SWAP for env in range(nenv)]
        sources, rows, candidates = _frame(mjm, model, poses, np.float32, ids)
        before = data
        reference, expected_addr = _reference(before, rows, candidates, layout, fixed_dim, group)
        expected = _slot_fields(reference, expected_addr)
        args = _inputs(kernel, before, address, rows, candidates, lanes)
        folder = tmp_path / str(step)
        folder.mkdir()
        real, keys, diag = _launch(kernel, args, compiled, folder)
        actual = {}
        for bank, widths in ((real, port.REAL), (keys, port.KEYS)):
            offset = 0
            for name, width in widths.items():
                actual[name] = bank[..., offset:offset + width].reshape(len(lanes), *expected[name].shape[1:])
                offset += width
        want = {name: values[lanes] for name, values in expected.items()}
        if pose == TIE:
            for lane, env in enumerate(lanes):
                table = rows[env]
                chosen = actual['cand'][lane, group]
                assert len(np.unique(chosen)) == len(group)
                for slot, cand in zip(group, chosen, strict=True):
                    row, = np.flatnonzero((table['cand'] == cand) & (table['dim'] == 4 - fixed_dim))
                    depth = expected['dist'][env, slot]
                    assert abs(table['dist'][row] - depth) <= 16 * np.finfo(np.float32).eps * abs(depth)
                    for name, field in want.items():
                        field[lane, slot] = table[name][row].reshape(field.shape[2:])
        for name, value in actual.items():
            field = 'contact_' + name
            limits = (0, 0) if value.dtype.kind == 'i' else tolerance.lookup('contact_assemble', field, 'kernel')
            result = metrics.check_array(field, value, want[name], *limits, np.float32)
            assert result.ok, result.line()
            assert value.dtype == (np.int32 if name in port.KEYS else np.float32)
            np.testing.assert_array_equal(value, want[name], err_msg=field)
            if step and nenv > 1:
                prior = _slot_fields(before, address)[name]
                np.testing.assert_array_equal(value[:, fixed_slots], prior[lanes][:, fixed_slots], err_msg=name)
            actual[name] = value[:nenv]
        diag = diag.reshape(len(lanes), -1)
        np.testing.assert_array_equal(diag, np.column_stack((reference.ncon, reference.flags,
                                                            reference.overflow_count))[lanes])
        address = actual.pop('efc_address')
        data = before.replace(**{'contact_' + name: value for name, value in actual.items()}, ncon=diag[:nenv, 0],
                              flags=diag[:nenv, 1], overflow_count=diag[:nenv, 2:])
        for env in range(min(nenv, 2)):
            _check_slots(sources[env], env, layout, fixed_dim, ids, before, data, address)
        if pose != EMPTY:
            np.testing.assert_array_equal(data.contact_cand[0, fixed_slots] >= 0, [True, False, True])
            assert sources[0].ncon == data.ncon[0] + 1
        if step and nenv > 1:
            old, new = before.contact_cand[0, group], data.contact_cand[0, group]
            assert old[0] not in new and new[0] not in old
