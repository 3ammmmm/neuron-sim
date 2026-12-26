"""Compare the pyramidal row family to MuJoCo without using other rows as inputs.

The kernel cases cover slot ownership, signed pyramid edges and the complete constraint row ABI.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout, slot_of_contact
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.static import BINDING, STAGES
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as pyramidal
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as numpy_ref
from neuron_sim.types import ConstraintType, DisableBit


def _reference_check(mjm, sources, dtype):
    model = loader.put_model(mjm).cast(dtype)
    before = testing.staged(mjm, sources, *STAGES)
    data = loader.put_data(mjm, before, model, dtype=dtype)
    after = testing.staged(mjm, sources, 'mj_fwdPosition')
    reference = loader.put_data(mjm, after, model)
    layout = make_constraint_layout(model)
    own = layout.efc_type == ConstraintType.CONTACT_PYRAMIDAL
    for name in BINDING.writes:
        getattr(data, name).fill(True if name == 'efc_active' else 57)
    result = pyramidal.run(model, data)
    assert pyramidal.BINDING is BINDING
    if not own.any():
        assert result is data
    for name in BINDING.writes:
        actual = getattr(result, name)
        assert actual.dtype == (bool if name == 'efc_active' else dtype)
        sentinel = True if name == 'efc_active' else 57
        np.testing.assert_array_equal(getattr(data, name), sentinel)
        np.testing.assert_array_equal(actual[:, ~own], sentinel)
        np.testing.assert_array_equal(actual[:, own][~reference.efc_active[:, own]], 0)
    names = ('efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_active')
    testing.assert_fields({name: getattr(result, name)[:, own] for name in names},
                          {name: getattr(reference, name)[:, own] for name in names}, BINDING.segment, dtype=dtype)
    return result, data, layout


@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_edges(dim, dtype):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option impratio="4"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
      <body><freejoint/><geom name="ball" size=".25" mass="2"/></body></worldbody>
      <contact><pair geom1="floor" geom2="ball" condim="{dim}" friction=".5 .75 .25 .125 .0625"
        margin=".03125" gap=".125"/></contact></mujoco>''')
    sources = testing.states(mjm, 4)
    for source, height in zip(sources, [.2, .265625, .28125, 1], strict=True):
        source.qpos[2] = height
    result, data, layout = _reference_check(mjm, sources, dtype)
    assert layout.nefc_max == 2 * (dim - 1)
    assert result.efc_active[:, 0].tolist() == [True, True, False, False]
    np.testing.assert_array_equal(result.efc_invweight[:2], .078125)
    for name in ('solref', 'solimp'):
        expected = np.repeat(getattr(data, 'contact_' + name)[:2], layout.nefc_max, axis=1)
        np.testing.assert_array_equal(getattr(result, 'efc_' + name)[:2], expected)
    np.testing.assert_array_equal(result.efc_pos_imp[:2], result.efc_pos[:2] - result.efc_margin[:2])


@pytest.mark.parametrize('cap', [1, 2])
def test_environment_dependent_candidates(cap):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><custom><numeric name="max_contact_points" data="{cap}"/></custom>
      <worldbody><geom type="plane" size="2 2 .1" contype="1" conaffinity="0"/>
      <body><freejoint/><geom size=".25" mass="1" contype="0" conaffinity="1"/></body>
      <body pos="1 0 0"><freejoint/><geom size=".25" mass="2" contype="0" conaffinity="1"/></body>
      </worldbody></mujoco>''')
    sources = testing.states(mjm, 4)
    for source, heights in zip(sources, [(1, .1), (.1, 1), (.2, .15), (1, 1)], strict=True):
        source.qpos[[2, 9]] = heights
    result, data, layout = _reference_check(mjm, sources, np.float64)
    slots = [cap - 1, 0]
    np.testing.assert_array_equal(data.contact_cand[[0, 1], slots], [1, 0])
    np.testing.assert_array_equal(result.efc_invweight[[0, 1], layout.contact_efc_address[slots]], [2, 4])


def test_constraints_keyframes():
    mjm = testing.model('constraints')
    sources = testing.states(mjm, 3)
    for key, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, key)
    result, _, layout = _reference_check(mjm, sources, np.float64)
    own = layout.efc_type == ConstraintType.CONTACT_PYRAMIDAL
    assert result.efc_active[:, own].any()
    assert (~own).any()


def test_disable_contact():
    mjm = testing.model('constraints')
    mjm.opt.disableflags |= DisableBit.CONTACT
    _, _, layout = _reference_check(mjm, testing.states(mjm, 1), np.float64)
    assert layout.nc == 0 < layout.nefc_max


SEGMENT = BINDING.segment


def _kernel_check(model, data, name='*', group=1):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import kernel

    assert kernel.BINDING is numpy_ref.BINDING is BINDING
    expected = numpy_ref.run(model.cast(np.float32), data)
    with _testing.simulator_only():
        result = kernel.build(model, group).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, name, {key: getattr(result, key) for key in BINDING.writes},
                                  {key: getattr(expected, key) for key in BINDING.writes})
    return result


@pytest.mark.simulator
def test_boxstack_slot_identity():
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('boxstack')
    sources = testing.states(mjm, 4, seed=0)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, sources, *STAGES), model, np.float32)
    layout = make_constraint_layout(model)
    contacts = make_contact_layout(model)
    result = _kernel_check(model, data, 'boxstack')
    present = data.contact_cand >= 0
    assert (present & (~present).cumsum(axis=1).astype(bool)).any()
    assert (present.any(axis=0) & ~present.all(axis=0)).any()
    for dim, candidates in contacts.uncapped_candidates.items():
        slots = np.flatnonzero(contacts.contact_dim == dim)
        expected = np.where(present[:, slots], candidates, -1)
        np.testing.assert_array_equal(data.contact_cand[:, slots], expected)
    pairs = make_contact_params(model).geom[data.contact_cand[present]]
    np.testing.assert_array_equal(np.sort(data.contact_geom[present], axis=1), np.sort(pairs, axis=1))
    for env, source in enumerate(testing.staged(mjm, sources, 'mj_fwdPosition')):
        slots = slot_of_contact(mjm, source, model)
        np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(present[env]))
        np.testing.assert_array_equal(data.contact_geom[env, slots], source.contact.geom)
        for index, slot in enumerate(slots):
            first = layout.contact_efc_address[slot]
            rows = slice(first, first + 4)
            np.testing.assert_array_equal(layout.efc_id[rows], slot)
            address = source.contact.efc_address[index]
            assert address >= 0
            ref = source.efc_J.reshape(-1, model.nv)[address:address + 4].astype(np.float32)
            _testing.assert_kernel_fields(SEGMENT, 'boxstack', {'efc_J': result.efc_J[env, rows]}, {'efc_J': ref})
        for key in BINDING.writes:
            np.testing.assert_array_equal(getattr(result, key)[env, np.repeat(~present[env], 4)], 0)


def _spheres(dim, cap):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option impratio="4"/>
      <custom><numeric name="max_contact_points" data="{cap}"/></custom>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="left" type="plane" size="1 1 .1"/>
        <geom name="right" type="plane" size="1 1 .1"/>
        <body><freejoint/><geom name="small" size=".25" mass="1"/></body>
        <body pos="1 0 0"><freejoint/><geom name="large" size=".25" mass="2"/></body>
      </worldbody><contact>
        <pair geom1="left" geom2="small" condim="{dim}" margin=".03125" gap=".125"/>
        <pair geom1="right" geom2="large" condim="{dim}" margin=".03125" gap=".125"/>
      </contact></mujoco>''')
    sources = [mujoco.MjData(mjm) for _ in range(5)]
    for source, heights in zip(sources, [(1, .125), (.265625, 1), (.25, .0625), (.28125, 1), (1, 1)], strict=True):
        source.qpos[[2, 9]] = heights
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, sources, *STAGES), model, np.float32)
    data.contact_friction[:] = [.5, .75, .25, .125, .0625]
    data.contact_frame[:] = np.eye(3)[[2, 0, 1]]
    data.contact_geom[1] = data.contact_geom[1, :, ::-1].copy()
    data.contact_frame[1] *= -1
    data.contact_dist[4] = -1
    for env, slot in zip(*np.nonzero(data.contact_cand >= 0), strict=True):
        data.contact_pos[env, slot] = data.subtree_com[env, 1 + data.contact_cand[env, slot]]
    return model, data


@pytest.mark.simulator
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('cap', [1, 2])
def test_signed_edges_and_weights(dim, cap):
    model, data = _spheres(dim, cap)
    slots = [cap - 1, 0, cap - 1]
    np.testing.assert_array_equal(data.contact_cand[[0, 1, 2], slots], [1, 0, 1])
    result = _kernel_check(model, data, group=4)
    width = 2 * (dim - 1)
    for env, slot in enumerate(slots):
        rows = slice(slot * width, (slot + 1) * width)
        base = 0 if env == 1 else 6
        expected = np.zeros((width, 12), np.float32)
        expected[:, base + 2] = 1.
        for axis, col in enumerate([0, 1, 5, 3, 4][:dim - 1]):
            expected[2 * axis:2 * axis + 2, base + col] = np.array([1, -1]) * data.contact_friction[env, slot, axis]
        np.testing.assert_array_equal(result.efc_J[env, rows], expected)
        np.testing.assert_array_equal(result.efc_active[env, rows], True)
        np.testing.assert_array_equal(result.efc_invweight[env, rows], .15625 if env == 1 else .078125)
        np.testing.assert_array_equal(result.efc_frictionloss[env, rows], 0)
        np.testing.assert_array_equal(result.efc_pos[env, rows], data.contact_dist[env, slot])
        np.testing.assert_array_equal(result.efc_margin[env, rows], .03125)
        np.testing.assert_array_equal(result.efc_pos_imp[env, rows], data.contact_dist[env, slot] - .03125)
        for field in ('solref', 'solimp'):
            ref = getattr(data, 'contact_' + field)[env, slot]
            np.testing.assert_array_equal(getattr(result, 'efc_' + field)[env, rows], np.tile(ref, (width, 1)))
    for key in BINDING.writes:
        np.testing.assert_array_equal(getattr(result, key)[3:], 0)


@pytest.mark.simulator
def test_capped_global_candidate_ids():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><custom><numeric name="max_contact_points" data="1"/></custom>
      <worldbody><geom type="plane" size="2 2 .1" contype="1" conaffinity="0"/>
        <body><freejoint/><geom size=".25" contype="0" conaffinity="1" condim="6"/></body>
        <body><freejoint/><geom size=".25" contype="0" conaffinity="1" condim="3"/></body>
        <body><freejoint/><geom size=".25" contype="0" conaffinity="1" condim="6"/></body>
      </worldbody></mujoco>''')
    states = [mujoco.MjData(mjm) for _ in range(2)]
    states[0].qpos[[2, 9, 16]] = [.125, .125, .0625]
    states[1].qpos[[2, 9, 16]] = [.0625, .125, .125]
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, states, *STAGES), model, np.float32)
    np.testing.assert_array_equal(data.contact_cand, [[1, 2], [1, 0]])
    result = _kernel_check(model, data)
    for env, base in enumerate((12, 0)):
        np.testing.assert_array_equal(result.efc_J[env, :4, 8], 1.)
        np.testing.assert_array_equal(result.efc_J[env, 4:, base + 2], 1.)
        np.testing.assert_array_equal(result.efc_J[env, 4:, 14 - base], 0.)


@pytest.mark.simulator
def test_mixed_rows():
    mjm = testing.model('constraints')
    states = testing.states(mjm, 3)
    for index, state in enumerate(states):
        mujoco.mj_resetDataKeyframe(mjm, state, index)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, states, *STAGES), model, np.float32)
    own = make_constraint_layout(model).efc_type == ConstraintType.CONTACT_PYRAMIDAL
    assert (~own).any()
    for key in BINDING.writes:
        getattr(data, key).fill(37)
    result = _kernel_check(model, data, 'constraints')
    assert result.efc_active[:, own].any()
    for key in BINDING.writes:
        np.testing.assert_array_equal(getattr(result, key)[:, ~own], True if key == 'efc_active' else 37)
        np.testing.assert_array_equal(getattr(data, key), True if key == 'efc_active' else 37)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['humanoid', 'boxstack', 'constraints'])
def test_batches(name):
    from tests.support import kernel_contract_checks as _testing

    for size in (128, 256):
        _testing.check_against_reference(SEGMENT, name, size, 1, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['humanoid', 'boxstack', 'constraints'])
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, name)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('name', ['humanoid', 'boxstack', 'constraints'])
def test_capacity_and_compile(name):
    from tests.support import kernel_contract_checks as _testing

    for group in (1, 4):
        _testing.check_capacity(SEGMENT, name, group)
    _testing.check_compiles(SEGMENT, name)
