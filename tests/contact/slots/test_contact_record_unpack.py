from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support.contact.fixed_contact_to_dense_record import fixed_contact_to_dense_record
from tests.contact.slots.test_refresh_fixed_slots_kernel import _run
from tests.contact.slots.test_contact_import_frame import FIELDS, _model, _source

NAMES = (*('contact_' + field for field in FIELDS[:-1]), 'efc_address')


def _launch(kernel, args, compiled, directory):
    """One batch of ``kernel``: the trn2 compiled program, or ``Kernel.simulate_batch`` (the NKI simulator)."""
    if compiled:
        return _run(kernel.function, args, compiled, directory)
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*args)


def _frame(mjm, nenv, step):
    inverse = np.full((nenv, 5), -1, np.int32)
    forward = np.full((nenv, 3), -1, np.int32)
    fixed, originals = {}, []
    for env in range(nenv):
        middle_hole = env % 4 < 2
        changed = env % 4 == 0 and step
        source = _source(mjm, env % 5, int(changed), ())
        assert source.ncon == 3
        rows = [0, 2] if middle_hole else ([0, 1, 2] if env % 4 == 2 else [])
        slots = ([2, 0] if changed else [0, 2]) if middle_hole else [1, 2, 0][:len(rows)]
        inverse[env, rows] = slots
        forward[env, slots] = rows
        original = {}
        for name, field in zip(NAMES, FIELDS, strict=True):
            raw = getattr(source.contact, field).copy()
            if field == 'frame':
                raw = raw.reshape(3, 3, 3)
            original[name] = raw[rows]
            if middle_hole:
                assert not np.array_equal(*original[name]), name
            if not env:
                dtype = np.int32 if raw.dtype.kind == 'i' else np.float32
                fixed[name] = np.full((nenv, *raw.shape), -71, dtype)
            fixed[name][env, slots] = original[name]
        originals.append(original)
    data = SimpleNamespace(contact_cand=np.where(forward < 0, -1, 0), **fixed)
    return data, forward, inverse, originals


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_current_frame(nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.slots import contact_record_unpack as unpack
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference.kernel_compare import metrics

    mjm = _model()
    group = (nenv + 127) // 128
    kernel = unpack.build(loader.put_model(mjm), G=group, nrecord=5)
    lanes = np.arange(128 * group) % nenv
    tolerances = metrics.Tolerances.load()
    previous = None
    for step in range(2):
        data, forward, inverse, originals = _frame(mjm, nenv, step)
        reference = fixed_contact_to_dense_record(data, data.efc_address, forward, inverse)
        inputs = [inverse, *(getattr(data, name) for name in NAMES)]
        args = [field[lanes].reshape(shape) for field, shape in zip(inputs, kernel.shapes, strict=True)]
        folder = tmp_path / str(step)
        folder.mkdir()
        count, *fields = _launch(kernel, args, compiled, folder)
        counts = np.asarray([len(row['efc_address']) for row in originals], np.int32)
        np.testing.assert_array_equal(count.ravel(), counts[lanes], strict=True)
        got, want = {}, {}
        for name, output in zip(NAMES, fields, strict=True):
            dense = np.full_like(getattr(data, name), -1 if name in ('contact_dim', 'efc_address') else 0)
            for env, record in enumerate(reference):
                dense[env, :counts[env]] = record[name]
            want[name] = dense[lanes]
            got[name] = output.reshape(want[name].shape)
            np.testing.assert_array_equal(got[name], want[name], strict=True, err_msg=name)
            actual = np.concatenate([row[:size] for row, size in zip(got[name][:nenv], counts, strict=True)])
            original = np.concatenate([row[name] for row in originals])
            limits = (0, 0) if actual.dtype.kind == 'i' else tolerances.lookup('contact_assemble', name, 'kernel')
            result = metrics.check_array(name, actual, original, *limits, np.float32)
            assert result.ok, result.line()
        _testing.assert_kernel_fields('contact_assemble', '*', got, want)
        if previous is not None:
            stale = fixed_contact_to_dense_record(data, data.efc_address, *previous)
            geometry_only = {**stale[0], **{name: reference[0][name] for name in NAMES[:4]}}
            for name in NAMES:
                assert not np.array_equal(stale[0][name], got[name][0, :2]), name
                assert np.array_equal(geometry_only[name], got[name][0, :2]) == (name in NAMES[:4]), name
                if nenv > 1:
                    np.testing.assert_array_equal(stale[1][name], got[name][1, :2])
        previous = forward, inverse


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_exact_integers(compiled, tmp_path):
    from neuron_sim.contact.slots import contact_record_unpack as unpack

    kernel = unpack._build(4, 2, 1)
    args = [np.zeros(shape, dtype) for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True)]
    mapping, pairs, *_, dim, address = args
    mapping[:] = [3, 0]
    pairs[:, :, 3] = [2**24 + 1, 2**27 + 3]
    pairs[:, :, 0] = [11, 12]
    dim[:] = [1, 6, 6, 3]
    address[:] = [2**25 + 1, -7, -9, -1]
    for field in args[2:-2]:
        field[:] = np.arange(field.shape[-2] * field.shape[-1]).reshape(field.shape[-2:]) + 0.5
    for step in range(2):
        if step:
            mapping[0] = [0, 3]
        directory = tmp_path / str(step)
        directory.mkdir()
        count, *outputs = _launch(kernel, args, compiled, directory)
        np.testing.assert_array_equal(count, 2)
        for actual, field in zip(outputs, args[1:], strict=True):
            fixed = field.reshape(128, 4, -1)
            expected = fixed[:, [3, 0]].copy()
            if step:
                expected[0] = fixed[0, [0, 3]]
            np.testing.assert_array_equal(actual.reshape(expected.shape), expected, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('slots,records', [(0, 3), (3, 0)])
def test_zero_capacity(slots, records, compiled, tmp_path):
    from neuron_sim.contact.slots import contact_record_unpack as unpack

    kernel = unpack._build(slots, records, 1)
    args = [np.full(shape, 71, dtype) for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True)]
    outputs = _launch(kernel, args, compiled, tmp_path)
    for name, output in zip(kernel.writes, outputs, strict=True):
        np.testing.assert_array_equal(output, -1 if name in ('dense_dim', 'dense_efc_address') else 0)
