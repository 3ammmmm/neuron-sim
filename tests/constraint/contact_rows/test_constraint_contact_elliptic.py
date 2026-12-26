# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: elliptic rows in batched keyframes.
"""Compare the isolated row writer against MuJoCo, including empty and capped slots.

The kernel cases cover slot identity, full elliptic writes and compiled execution.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic.static import BINDING, STAGES
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as elliptic
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as numpy_ref
from neuron_sim.types import ConstraintType
from tests.constraint.core.test_efc_jac import compile_program


def _check(mjm, sources, dtype):
    model = loader.put_model(mjm).cast(dtype)
    before = testing.staged(mjm, sources, *STAGES)
    data = loader.put_data(mjm, before, model, dtype=dtype)
    after = testing.staged(mjm, sources, "mj_fwdPosition")
    reference = loader.put_data(mjm, after, model, dtype=np.float64)
    owned = data.efc_type == ConstraintType.CONTACT_ELLIPTIC
    for name in BINDING.writes:
        getattr(data, name).fill(True if name == "efc_active" else 23)
    output = elliptic.run(model, data)
    fields = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active")
    testing.assert_fields({name: getattr(output, name)[owned] for name in fields},
                          {name: getattr(reference, name)[owned] for name in fields}, BINDING.segment, dtype=dtype)
    for name in BINDING.writes:
        result = getattr(output, name)
        assert result.dtype == getattr(data, name).dtype
        fill = True if name == "efc_active" else 23
        np.testing.assert_array_equal(getattr(data, name), fill)
        np.testing.assert_array_equal(result[~owned], fill)
        np.testing.assert_array_equal(result[owned & ~reference.efc_active], 0)
    return data, output


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constraints(dtype):
    mjm = testing.model("constraints/constraints.xml")
    mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    sources = testing.states(mjm, mjm.nkey)
    for key, source in enumerate(sources):
        mujoco.mj_resetDataKeyframe(mjm, source, key)
        source.qvel[:] *= 1e-2
    data, result = _check(mjm, sources, dtype)
    assert np.any(result.efc_active & (data.efc_type == ConstraintType.CONTACT_ELLIPTIC))


def _spheres(dim, count=1, capped=False, override=False):
    custom = '<custom><numeric name="max_contact_points" data="1"/></custom>' if capped else ''
    bodies = ''.join(f'<body pos="{body} 0 0.24"><freejoint/><geom name="ball{body}" size=".25" mass="1"/></body>'
                     for body in range(count))
    pairs = ''.join(f'<pair geom1="ground" geom2="ball{body}" condim="{dim}" margin=".015625" '
                    f'solreffriction="{".125 .5" if override else "0 0"}" friction="1 .5 .25 .125 .0625"/>'
                    for body in range(count))
    return mujoco.MjModel.from_xml_string(f'<mujoco>{custom}<option cone="elliptic" impratio="4"/>'
                                          '<default><geom contype="0" conaffinity="0"/></default><worldbody>'
                                          f'<geom name="ground" type="plane" size="2 2 .1"/>{bodies}</worldbody>'
                                          f'<contact>{pairs}</contact></mujoco>')


@pytest.mark.parametrize("dim", [3, 4, 6])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_minimal_and_empty(dim, dtype):
    mjm = _spheres(dim, override=dim != 3)
    sources = testing.states(mjm, 3)
    for source, height in zip(sources, (.22, .265625, 1), strict=True):
        source.qpos[2] = height
    data, result = _check(mjm, sources, dtype)
    np.testing.assert_array_equal(result.efc_active[:, 0], [True, False, False])
    np.testing.assert_array_equal(result.efc_invweight[0], [1, .25, 1, 4, 16, 64][:dim])
    np.testing.assert_array_equal(result.efc_pos_imp[0], data.contact_dist[0, 0] - data.contact_includemargin[0, 0])
    for row in range(dim):
        ref = data.contact_solreffriction if dim != 3 and row else data.contact_solref
        np.testing.assert_array_equal(result.efc_solref[0, row], ref[0, 0])
        np.testing.assert_array_equal(result.efc_solimp[0, row], data.contact_solimp[0, 0])


@pytest.mark.parametrize("capped", [True, False])
def test_reference_different_candidate_per_environment(capped):
    mjm = _spheres(6, count=3, capped=capped)
    sources = testing.states(mjm, 7)
    for index, source in enumerate(sources):
        source.qpos[2::7] = .24 if capped else 1
        source.qpos[2 + 7*(index % 3)] = .20
    data, _ = _check(mjm, sources, np.float32)
    candidates = np.arange(7) % 3
    expected = np.full((7, 1 if capped else 3), -1)
    expected[np.arange(7), 0 if capped else candidates] = candidates
    np.testing.assert_array_equal(data.contact_cand, expected)


def test_reference_no_family():
    mjm = _spheres(1)
    data, output = _check(mjm, testing.states(mjm, 1), np.float64)
    assert output is data


SEGMENT = BINDING.segment
BOX = 'boxstack/boxstack_elliptic.xml'


def _balls(dim, capped, *, extra_rows=False):
    mjm = _spheres(dim, count=3, capped=capped, override=dim != 3)
    if extra_rows:
        mjm.dof_frictionloss[0] = .25
    mjm.body_mass[1:] = (1., 2., 4.)
    mujoco.mj_setConst(mjm, mujoco.MjData(mjm))
    sources = testing.states(mjm, 7)
    for index, source in enumerate(sources):
        source.qpos[2::7] = 1.
        if index < 6:
            if capped and index >= 3:
                source.qpos[2::7] = .24
            source.qpos[2 + 7 * (index % 3)] = .2
    staged = testing.staged(mjm, sources, *STAGES)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, staged, model, np.float32)
    expected = np.full((7, 1 if capped else 3), -1)
    for index, source in enumerate(staged[:6]):
        slot = 0 if capped else index % 3
        expected[index, slot] = index % 3
        np.testing.assert_array_equal(slot_of_contact(mjm, source, model)[source.contact.dist.argmin()], slot)
    np.testing.assert_array_equal(data.contact_cand, expected)
    return model, data


def _compare(model, data, width=1, name='*'):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import kernel

    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = kernel.build(model, width).simulate(data)
    _testing.assert_kernel_fields(SEGMENT, name, {key: getattr(actual, key) for key in BINDING.writes},
                                  {key: getattr(expected, key) for key in BINDING.writes})
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('capped', [False, True])
@pytest.mark.parametrize('dim', [3, 4, 6])
def test_kernel_different_candidate_per_environment(dim, capped):
    from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import kernel

    assert kernel.BINDING is BINDING is numpy_ref.BINDING
    model, data = _balls(dim, capped, extra_rows=True)
    owned = data.efc_type == ConstraintType.CONTACT_ELLIPTIC
    assert np.any(~owned)
    for name in BINDING.writes:
        getattr(data, name).fill(True if name == 'efc_active' else 23)
    result = _compare(model, data, 4)
    for name in BINDING.writes:
        sentinel = True if name == 'efc_active' else 23
        np.testing.assert_array_equal(getattr(data, name), sentinel)
        np.testing.assert_array_equal(getattr(result, name)[~owned], sentinel)
        np.testing.assert_array_equal(getattr(result, name)[owned & ~result.efc_active], 0)
    for index in range(3):
        rows = np.flatnonzero(owned[index] & result.efc_active[index])
        start = np.flatnonzero(owned[index])[0] + (0 if capped else index * dim)
        np.testing.assert_array_equal(rows, start + np.arange(dim))
        normal = np.zeros(model.nv)
        normal[6 * index + 2] = 1.
        np.testing.assert_array_equal(result.efc_J[index, start], normal)
        np.testing.assert_array_equal(result.efc_invweight[index, rows],
                                      np.array([1., .25, 1., 4., 16., 64.])[:dim] / 2**index)
    assert not np.any(result.efc_active[-1, owned[-1]])


@pytest.mark.simulator
def test_nonempty_mismatch_is_not_a_static_hit():
    from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import kernel

    model, data = _balls(6, False)
    data.contact_cand[0, 0] = 2
    result = kernel.build(model).simulate(data)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(result, name)[0], 0)
    assert result.efc_active[2, 12]


@pytest.mark.simulator
def test_margin_and_frame_orientation():
    model, data = _balls(4, True)
    data.contact_dist[0] = data.contact_includemargin[0]
    data.contact_geom[1] = data.contact_geom[1, :, ::-1].copy()
    data.contact_solreffriction[2, :, 0] = 0.
    result = _compare(model, data)
    assert not result.efc_active[0].any()
    assert result.efc_J[1, 0, 8] == -1.
    np.testing.assert_array_equal(result.efc_solref[2, 1], [0., .5])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [128, 256])
def test_boxstack(nenv):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, BOX, nenv, 1, 42)


@pytest.mark.simulator
def test_padding():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, BOX)


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_no_family():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, 'boxstack', 7, 1, 42)
    assert _testing.check_compiles(SEGMENT, 'boxstack') > 0


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import kernel

    for width in (1, 4):
        assert _testing.check_capacity(SEGMENT, BOX, width) > 0
    model = loader.put_model(testing.model(BOX))
    with pytest.raises(_conv.CapacityError, match='G=64'):
        kernel.build(model, 64)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('width', [1, 4])
@pytest.mark.parametrize('case', [BOX, 'fixed', 'capped'])
def test_compiled_rows(tmp_path, case, width):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import kernel

    model, data = _testing.fixture(SEGMENT, BOX, 7, 42) if case == BOX else _balls(6, case == 'capped')
    name = BOX if case == BOX else '*'
    _compare(model, data, width, name)
    program = kernel.build(model, width)
    expected = numpy_ref.run(model, data)
    assert expected.efc_active.any()
    arrays, seconds, counts = compile_program(program, next(program.batches(data)), tmp_path)
    want = {key: getattr(expected, key) for key in BINDING.writes}
    got = {key: array.reshape(-1, *want[key].shape[1:])[:data.nenv].astype(want[key].dtype)
           for key, array in zip(BINDING.writes, arrays, strict=True)}
    _testing.assert_kernel_fields(SEGMENT, name, got, want)
