"""Check normal rows against dense C constraints at public contact slots.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, layout_contact, loader
from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.constraint_contact_frictionless.static import BINDING, tables
from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import reference as normal
from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import reference as numpy_ref
from neuron_sim.types import ConstraintType
from tests.support import compiled


def _reference_slides(capped=False, margin=0, frictionloss=0):
    cap = '<custom><numeric name="max_contact_points" data="1"/></custom>' if capped else ''
    return mujoco.MjModel.from_xml_string(f'''<mujoco>{cap}
      <default><geom condim="1"/><joint type="slide" axis="0 0 1" frictionloss="{frictionloss}"/></default>
      <worldbody><geom type="plane" size="5 5 .1" margin="{margin}" gap="{margin}"/>
        <body pos="-1 0 0"><joint/><geom size=".125" mass="1"/></body>
        <body pos="1 0 0"><joint/><geom size=".125" mass="2" solref=".04 .8" solimp=".8 .9 .02"/></body>
      </worldbody></mujoco>''')


def _check(mjm, positions, dtype):
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.states(mjm, len(positions))
    for source, position in zip(sources, positions, strict=True):
        source.qpos[:] = np.asarray(position, dtype=dtype)
        source.qvel[:] = 0
    sources = testing.staged(mjm, sources, 'mj_forward')
    data = loader.put_data(mjm, sources, model, dtype)
    layout = layout_constraint.make_constraint_layout(model)
    owned = layout.efc_type == ConstraintType.CONTACT_FRICTIONLESS
    expected = {}
    for name in normal.BINDING.writes:
        field = getattr(data, name)
        field.fill(True if name == 'efc_active' else 23)
        expected[name] = np.zeros(field.shape, bool if name == 'efc_active' else np.float64)
    for env, source in enumerate(sources):
        slots = layout_contact.slot_of_contact(mjm, source, model)
        for contact, slot in zip(source.contact, slots, strict=True):
            address = contact.efc_address
            if slot < 0 or contact.dim != 1 or address < 0:
                continue
            row = layout.contact_efc_address[slot]
            expected['efc_active'][env, row] = True
            expected['efc_J'][env, row] = source.efc_J.reshape(-1, mjm.nv)[address]
            for name in ('efc_pos', 'efc_margin', 'efc_frictionloss'):
                expected[name][env, row] = getattr(source, name)[address]
            expected['efc_pos_imp'][env, row] = contact.dist - contact.includemargin
            expected['efc_invweight'][env, row] = mjm.body_invweight0[mjm.geom_bodyid[contact.geom], 0].sum()
            expected['efc_solref'][env, row] = contact.solref
            expected['efc_solimp'][env, row] = contact.solimp
    result = normal.run(model, data)
    got = {}
    for name in expected:
        fill = True if name == 'efc_active' else 23
        np.testing.assert_array_equal(getattr(data, name), fill)
        field = getattr(result, name)
        np.testing.assert_array_equal(field[:, ~owned], fill)
        np.testing.assert_array_equal(field[:, owned][~expected['efc_active'][:, owned]], 0)
        got[name] = field[:, owned]
    testing.assert_fields(got, {name: value[:, owned] for name, value in expected.items()},
                          normal.BINDING.segment, dtype=dtype)
    return model, sources, data, result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('capped', [False, True])
def test_two_slides(capped, dtype):
    mjm = _reference_slides(capped)
    other = .11 if capped else .5
    model, sources, data, result = _check(mjm, [(.09, other), (other, .09)], dtype)
    addresses = layout_constraint.make_constraint_layout(model).contact_efc_address
    for env, source in enumerate(sources):
        slots = layout_contact.slot_of_contact(mjm, source, model)
        slot = 0 if capped else env
        np.testing.assert_array_equal(slots, ([0, -1], [-1, 0])[env] if capped else [env])
        assert data.contact_cand[env, slot] == env
        row = addresses[slot]
        np.testing.assert_array_equal(np.flatnonzero(result.efc_active[env]), [row])
        address = source.contact[np.flatnonzero(slots == slot)[0]].efc_address
        reference = source.efc_J.reshape(-1, 2)[address]
        np.testing.assert_array_equal(reference, np.eye(2)[env])
        testing.assert_fields({'efc_J': result.efc_J[env, row]}, {'efc_J': reference},
                              normal.BINDING.segment, dtype=dtype)
        if not capped:
            assert data.contact_cand[env, 1 - slot] == -1
            assert not result.efc_active[env, addresses[1 - slot]]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_margin_and_other_rows(dtype):
    mjm = _reference_slides(margin=.0625, frictionloss=.25)
    positions = [(.15625, .5), (.1875, .5), (.21875, .5), (.5, .5)]
    _, _, data, result = _check(mjm, positions, dtype)
    np.testing.assert_array_equal(data.contact_cand[:, 0], [0, 0, 0, -1])
    np.testing.assert_array_equal(result.efc_active[:, 2], [True, False, False, False])


def test_two_moving_bodies():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><default><geom size=".25" condim="1"/></default>
      <worldbody><body><joint axis="0 1 0"/><geom pos="0 0 .125"/></body>
      <body pos=".375 0 .25"><joint type="slide" axis="1 0 0"/><geom/></body></worldbody></mujoco>''')
    _, _, _, result = _check(mjm, [(0, 0)], np.float64)
    assert result.efc_active[0, 0] and np.all(result.efc_J[0, 0] != 0)


def test_same_body_has_no_relative_dof():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint type="slide"/>
      <geom name="left" size=".2"/><geom name="right" pos=".3 0 0" size=".2"/></body></worldbody>
      <contact><pair geom1="left" geom2="right" condim="1"/></contact></mujoco>''')
    _, sources, data, result = _check(mjm, [(0,)], np.float64)
    assert sources[0].ncon == 1 and sources[0].nefc == 0
    assert data.contact_cand[0, 0] == 0 and not result.efc_active[0, 0]


def test_disable_contact():
    mjm = _reference_slides(frictionloss=.25)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    _, _, data, result = _check(mjm, [(.09, .09)], np.float64)
    assert result is data


SEGMENT = BINDING.segment


@pytest.mark.simulator
@pytest.mark.parametrize(('nenv', 'group'), [(128, 1), (256, 1), (256, 4)])
def test_against_reference(nenv, group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import kernel

    assert kernel.BINDING is BINDING is numpy_ref.BINDING
    _testing.check_against_reference(SEGMENT, 'constraints', nenv, group, 19)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, 'constraints')


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import kernel

    model = loader.put_model(testing.model('constraints'))
    for group in (1, 4):
        _testing.check_capacity(SEGMENT, 'constraints', group)
        program = kernel.build(model, group)
        assert program is kernel.build(model, group)
    with pytest.raises(_conv.CapacityError, match='nv=.*exceeds'):
        kernel.build(model, 1024)


@pytest.mark.compiled
def test_compile():
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles(SEGMENT, 'constraints') > 0


@pytest.mark.simulator
def test_no_family():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import kernel

    model, data = _testing.fixture(SEGMENT, 'pendula', 7, 1)
    assert tables(model) is None
    assert kernel.build(model).simulate(data) is data


@pytest.mark.simulator
def test_no_dofs():
    from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import kernel

    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="a" size=".1"/><geom name="b" size=".1"/></worldbody>
      <contact><pair geom1="a" geom2="b" condim="1"/></contact></mujoco>''')
    model = loader.put_model(source)
    states = testing.staged(source, testing.states(source, 2), 'mj_forward')
    data = loader.put_data(source, states, model, np.float32)
    for name in BINDING.writes:
        getattr(data, name).fill(1)
    result = kernel.build(model).simulate(data)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(result, name), 0)


def _slides(capped):
    cap = '<custom><numeric name="max_contact_points" data="1"/></custom>' if capped else ''
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>{cap}
      <default><geom condim="1"/><joint type="slide" frictionloss=".25"/></default>
      <worldbody><geom type="plane" size="5 5 .1" margin=".0625" gap=".0625"/>
        <body pos="-1 0 0"><joint/><geom size=".125" mass="1"/></body>
        <body pos="1 0 0"><joint/><geom size=".125" mass="2" solref=".04 .8"/></body>
      </worldbody></mujoco>''')
    model = loader.put_model(source).cast(np.float32)
    positions = [(.09, .11), (.11, .09), (.15625, .5), (.1875, .5), (.21875, .5), (.5, .5)]
    states = testing.states(source, len(positions))
    for state, position in zip(states, positions, strict=True):
        state.qpos[:] = position
    data = loader.put_data(source, testing.staged(source, states, 'mj_forward'), model, np.float32)
    data.contact_geom[2, 0] = data.contact_geom[2, 0, ::-1].copy()
    data.contact_frame[2, 0, 0] *= -1
    for name in BINDING.writes:
        getattr(data, name).fill(True if name == 'efc_active' else 23)
    return model, data


@pytest.mark.simulator
@pytest.mark.parametrize('capped', [False, True])
def test_margin_empty_and_body_selection(capped):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import kernel

    model, data = _slides(capped)
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model, 2).simulate(data)
    rows = tables(model)[0]
    np.testing.assert_array_equal(actual.efc_active[2:, rows[0]], [True, False, False, False])
    np.testing.assert_array_equal(actual.efc_J[2, rows[0]], [1, 0])
    if capped:
        np.testing.assert_array_equal(data.contact_cand[:2, 0], [0, 1])
        np.testing.assert_array_equal(actual.efc_J[:2, rows[0]], np.eye(2))
        np.testing.assert_array_equal(actual.efc_invweight[:2, rows[0]], [1, .5])
    else:
        np.testing.assert_array_equal(actual.efc_J[0, rows], [[1, 0], [0, 1], [0, 0]])
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(data, name), True if name == 'efc_active' else 23)
    _testing.assert_kernel_fields(SEGMENT, '*', {name: getattr(actual, name) for name in BINDING.writes},
                                 {name: getattr(expected, name) for name in BINDING.writes})


def _boxes():
    source = testing.model('constraints')
    states = testing.states(source, 128, 19)
    address = source.jnt_qposadr[source.body('box_condim1').jntadr[0]]
    for state, height in zip(states, np.linspace(-1., 0., len(states)), strict=True):
        state.qpos[address + 2] = height
    model = loader.put_model(source)
    return model, loader.put_data(source, testing.staged(source, states, 'mj_forward'), model, np.float32)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('capped', [False, True])
def test_compiled_values(capped, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_frictionless import kernel

    model, data = _slides(True) if capped else _boxes()
    program = kernel.build(model)
    args = next(program.batches(data))
    expected = numpy_ref.run(model, data)
    want = {name: getattr(expected, name)[:, program.rows] for name in BINDING.writes}
    assert want['efc_active'].any()
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(program.function, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    for batch in (program.simulate_batch(*args), outputs):
        got = {name: array[:data.nenv].reshape(want[name].shape) for name, array in zip(want, batch, strict=True)}
        np.testing.assert_array_equal(got['efc_active'], want['efc_active'])
        assert got['efc_active'].dtype == np.int32
        got['efc_active'] = got['efc_active'].astype(bool)
        _testing.assert_kernel_fields(SEGMENT, '*' if capped else 'constraints', got, want)
