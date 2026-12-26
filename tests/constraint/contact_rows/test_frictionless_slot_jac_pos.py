# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_constraint.c (MuJoCo 4.1.0).
"""The frictionless slot row's MuJoCo 4.1.0 engine_core_constraint.c row check, with an empty slot between active contacts."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row
from tests.constraint.core.test_efc_jac import compile_program
from tests.constraint.contact_rows.test_frictionless_fixed_slot_columns import witness as witness


def _c_row(mjm, source, slot):
    pair = (mjm.pair_geom1[slot], mjm.pair_geom2[slot])
    contact_id, = np.flatnonzero(np.all(source.contact.geom == pair, axis=1))
    contact = source.contact[contact_id]
    address = contact.efc_address
    assert contact.dim == 1 and 0 <= address < source.nefc
    assert source.efc_type[address] == mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS
    assert source.efc_id[address] == contact_id
    return source.efc_J.reshape(-1, mjm.nv)[address], source.efc_pos[address]


def _inputs(model, sources, contacts, nenv):
    """Read target and neighbor from each of: original, distance-only, and body-only tables."""
    from neuron_sim.constraint.contact_rows import frictionless_slot_jac_pos as slot_row

    np.testing.assert_array_equal(contacts.contact_cand[1], [0, -1, 2])
    case = np.arange(nenv) % 7
    env = (case != 6).astype(np.int32)
    slots = np.array([2, 0, 2, 0, 2, 0, 1], np.int32)[case]
    fields = {name: getattr(contacts, name)[env] for name in slot_row.BINDING.reads if name.startswith('contact_')}
    for name in ('cdof', 'subtree_com'):
        fields[name] = np.stack([getattr(source, name) for source in sources]).astype(np.float32)[env]
    fields['contact_dist'][(case == 2) | (case == 3), 2] -= np.float32(.03125)
    swap = (case == 4) | (case == 5)
    fields['contact_geom'][swap, 2, 1] = fields['contact_geom'][swap, 0, 1]
    data = loader.make_data(model, nenv, np.float32).replace(**fields)
    physical = (case != 2) & (case != 4)
    return data, slots, env, physical


def _pack(data, slots):
    from neuron_sim.constraint.contact_rows import frictionless_slot_jac_pos as slot_row

    nenv = data.nenv
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    args = []
    for name, width in zip(slot_row.BINDING.reads, (6, 3, 2, 3, 9, 1, 1, 1), strict=True):
        field = slots if name == 'slot' else getattr(data, name)
        args.append(field[lanes].reshape(128, group, -1, width))
    return group, args


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('witness', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('compiled', [False, True], ids=['nki', 'trn2'])
def test_same_slot(witness, nenv, compiled, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows import frictionless_slot_jac_pos as slot_row
    from tests.support.mujoco_reference import metrics

    mjm, model, sources, contacts = witness
    data, slots, env, physical = _inputs(model, sources, contacts, nenv)
    numpy_ref = frictionless_slot_row(model, data, slots)[:2]
    group, args = _pack(data, slots)
    kernel = slot_row.build(model, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if compiled:
        result, _, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            result = kernel.simulate_batch(*args)

    jac, pos = result
    assert jac.shape == (128, group, model.nv, 1) and pos.shape == (128, group, 1, 1)
    assert jac.dtype == pos.dtype == np.float32
    jac, pos = jac.reshape(-1, model.nv)[:nenv], pos.reshape(-1)[:nenv]
    c_rows = [_c_row(mjm, sources[index], slot) for index, slot in zip(env[physical], slots[physical], strict=True)]
    references = [('reference', (jac, pos), numpy_ref), ('MuJoCo', (jac[physical], pos[physical]),
                                                   tuple(map(np.stack, zip(*c_rows, strict=True))))]
    for _label, actual, expected in references:
        np.testing.assert_array_equal(actual[0] != 0, expected[0] != 0, err_msg='DOF columns')
        for name, got, want in zip(('efc_J', 'efc_pos'), actual, expected, strict=True):
            floor, tol = metrics.Tolerances.load().lookup('constraint_contact_frictionless', name, 'kernel')
            check = metrics.check_array(name, got, want, floor, tol, np.float32)
            assert check.ok, check.line()
    if nenv >= 7:
        assert pos[2] != pos[0] and pos[4] == pos[0]
        np.testing.assert_array_equal(jac[2], jac[0])
        assert np.any((jac[4] != 0) != (jac[0] != 0))
        for neighbor in (3, 5):
            np.testing.assert_array_equal(jac[neighbor], jac[1])
            assert pos[neighbor] == pos[1]
