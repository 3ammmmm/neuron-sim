# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""Replay the second CG return, preserving its contact records and row forces."""
# User wrench adapted from MuJoCo 4.1.0 src/engine/engine_core_smooth.c.

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from tests.runtime.test_boxstack_cg_step import TABLE, metrics
from tests.contact.core.test_boxstack_second_contact_force import handoff  # noqa: F401
from tests.rigid.core.test_boxstack_cg_cacc import second_step  # noqa: F401


def _reference(model, current, mjm):
    ref = mujoco.MjData(mjm)
    ref.qpos[:] = current.qpos[0]
    mujoco.mj_kinematics(mjm, ref)
    mujoco.mj_comPos(mjm, ref)
    for field in ('qvel', 'qacc', 'cdof', 'cdof_dot', 'cinert', 'cvel', 'subtree_com', 'xipos', 'xfrc_applied'):
        getattr(ref, field)[:] = getattr(current, field)[0]

    address = make_constraint_layout(model).contact_efc_address
    slots = np.flatnonzero(current.contact_cand[0] >= 0)
    for slot in slots:
        contact = mujoco.MjContact()
        contact.flex[:] = contact.elem[:] = contact.vert[:] = -1
        contact.dim = current.contact_dim[0, slot]
        contact.dist = current.contact_dist[0, slot]
        for field in ('pos', 'frame', 'geom', 'friction'):
            getattr(contact, field)[:] = getattr(current, 'contact_' + field)[0, slot].ravel()
        assert mujoco.mj_addContact(mjm, ref, contact) == 0
    mujoco.mj_makeConstraint(mjm, ref)
    assert mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    assert ref.nefc == np.count_nonzero(current.efc_active) > 0
    for contact, slot in zip(ref.contact, slots, strict=True):
        width = 2 * (contact.dim - 1)
        start, dest = address[slot], contact.efc_address
        assert start >= 0 and dest >= 0 and current.efc_active[0, start:start + width].all()
        ref.efc_force[dest:dest + width] = current.efc_force[0, start:start + width]
    mujoco.mj_rnePostConstraint(mjm, ref)
    assert not ref.warning.number.any()
    return ref.cfrc_int.copy()


@pytest.fixture(scope='module')
def forces(second_step):  # noqa: F811
    model, current, mjm = second_step
    cacc = post_cacc_from_motion(model, current.cdof, current.cdof_dot, current.qvel, current.qacc)
    contact = postconstraint_contact_wrench(model, current, contact_force(model, current))
    force, torque = np.split(current.xfrc_applied[:, 1:], 2, axis=-1)
    arm = current.xipos[:, 1:] - current.subtree_com[:, model.body_rootid[1:]]
    user = np.zeros_like(contact)
    user[:, 1:] = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    assert mjm.neq == mjm.ntendon == 0
    zero = np.zeros_like(contact)
    result = postconstraint_force_handoff(model, current.replace(cacc=cacc), contact, zero, zero, user)
    local = postconstraint_body_wrench(current.cinert, current.cvel, cacc, result.cfrc_ext)
    return model, local[0], result.cfrc_int[0], _reference(model, current, mjm)


def _check(field, actual, expected):
    limits = TABLE.lookup('rne_postconstraint', 'cfrc_int', actual.dtype.name)
    return metrics.check_array(field, actual, expected, *limits, actual.dtype)


def test_second_internal_force(forces):
    model, _, internal, expected = forces
    assert internal.shape == expected.shape == (model.nbody, 6) and internal.dtype == model.dtype
    for body in range(model.nbody):
        check = _check(f'cfrc_int[{body}]', internal[body], expected[body])
        assert check.ok, check.line()


def test_body_and_parent_contribution(forces):
    model, local, internal, expected = forces
    moving = np.flatnonzero(model.body_dofnum)
    assert np.all(model.body_parentid[moving] == 0)
    for body in moving:
        check = _check(f'local[{body}]', local[body], expected[body])
        assert check.ok, check.line()
    body = moving[np.argmax(np.linalg.norm(local[moving], axis=1))]
    parent = model.body_parentid[body]
    check = _check('parent', internal[parent], expected[parent])
    assert check.ok, check.line()
    omitted = internal[parent] - local[body]
    assert not _check(f'parent without body {body}', omitted, expected[parent]).ok
