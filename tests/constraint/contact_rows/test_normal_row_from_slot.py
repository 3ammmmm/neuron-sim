"""Run the fixed-slot columns sparse-slot witness through both NKI execution paths."""

import numpy as np
import pytest

from tests.constraint.core.test_efc_jac import compile_program
from tests.constraint.contact_rows.test_frictionless_fixed_slot_columns import _c_rows, _slot_rows
from tests.constraint.contact_rows.test_frictionless_fixed_slot_columns import witness as witness


@pytest.mark.parametrize('witness', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_slot_rows(witness, nenv, compiled, tmp_path, monkeypatch):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.contact_rows import normal_row_from_slot as _normal_row_from_slot
    from tests.support import kernel_contract_checks as _testing

    from tests.support.mujoco_reference import metrics

    mjm, model, sources, data = witness
    cases = []
    for env, source in enumerate(sources):
        rows = _c_rows(mjm, source)
        active = np.flatnonzero(data.contact_cand[env] >= 0)
        assert set(active) == rows.keys() == set(range(3)) - {env}
        numpy_ref = _slot_rows(model, data, source, env, active, active)
        for slot, reference_row in zip(active, numpy_ref, strict=True):
            cases.append((env, slot, reference_row, rows[slot]))
    cases.sort(key=lambda case: (case[1], case[0]))
    group = (nenv + 127) // 128
    indices = np.arange(128 * group) % len(cases)
    envs, slots, numpy_ref, mujoco_reference = (np.stack(column)[indices] for column in zip(*cases, strict=True))
    cdof, com = (np.stack([getattr(source, field) for source in sources]).astype(np.float32)[envs]
                 for field in ('cdof', 'subtree_com'))
    fields = (cdof, com, data.contact_geom[envs], data.contact_pos[envs], data.contact_frame[envs].reshape(
        len(envs), -1, 9), slots.astype(np.int32)[:, None, None])
    args = tuple(field.reshape(128, group, *field.shape[1:]) for field in fields)
    kernel = _normal_row_from_slot.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if compiled:
        tile, seconds, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            tile = nki.simulate(kernel.function)(*args)
    assert tile.shape == (128, group, model.nv, 1) and tile.dtype == np.float32
    actual = tile.reshape(-1, model.nv)[:nenv]
    floor, tol = metrics.Tolerances.load().lookup('constraint_contact_frictionless', 'efc_J', 'kernel')
    for _label, reference in [('reference', numpy_ref[:nenv]), ('MuJoCo', mujoco_reference[:nenv])]:
        np.testing.assert_array_equal(actual != 0, reference != 0, err_msg='DOF columns')
        result = metrics.check_array('efc_J', actual, reference, floor, tol, np.float32)
        assert result.ok, result.line()


@pytest.mark.simulator
@pytest.mark.parametrize('witness', [np.float32], indirect=True)
def test_geom_record_controls_columns(witness):
    """Hold point, normal and slot fixed; change only its runtime geometry pair."""
    import nki

    from neuron_sim.constraint.contact_rows import normal_row_from_slot as _normal_row_from_slot
    from tests.support import kernel_contract_checks as _testing

    mjm, model, sources, data = witness
    source = sources[0]
    active = np.flatnonzero(data.contact_cand[0] >= 0)
    selected, neighbor = active
    fields = (source.cdof.astype(np.float32), source.subtree_com.astype(np.float32), data.contact_geom[0],
              data.contact_pos[0], data.contact_frame[0].reshape(-1, 9), np.array([[selected]], np.int32))
    args = tuple(np.repeat(field[None, None], 128, axis=0) for field in fields)
    args[2][1, 0, selected] = args[2][1, 0, neighbor]
    args[-1][2] = -1
    with _testing.simulator_only():
        tile = nki.simulate(_normal_row_from_slot.build(model).function)(*args)
    rows = _c_rows(mjm, source)
    assert np.any((rows[selected] != 0) != (rows[neighbor] != 0))
    for lane, slot in enumerate(active):
        np.testing.assert_array_equal(tile[lane, 0, :, 0] != 0, rows[slot] != 0)
    np.testing.assert_array_equal(tile[2], 0)
