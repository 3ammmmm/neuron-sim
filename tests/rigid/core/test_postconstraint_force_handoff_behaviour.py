# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
"""Read acceleration-stage sensors at the second boxstack CG return, before Euler."""
# User wrench adapted from MuJoCo 4.1.0 src/engine/engine_core_smooth.c.

from itertools import permutations

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.rigid.core.post_cacc_from_motion import post_cacc_from_motion
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from tests.support.cases.cases import rebuild
from tests.runtime.test_boxstack_cg_step import CG, RECIPE, TABLE, metrics, mjref
from tests.runtime.test_boxstack_trajectory import SEGMENTS


def _instrumented(dtype):
    original, initial = rebuild(RECIPE)
    spec = mujoco.MjSpec.from_file(str(neuron_sim.asset(RECIPE.xml)))
    spec.option.solver = original.opt.solver
    spec.option.integrator = original.opt.integrator
    site = spec.body('box0').add_site(name='probe', pos=[.08, -.04, .03], euler=[20, 30, -15])
    for kind in ('CLOCK', 'ACCELEROMETER', 'FRAMELINACC', 'FRAMEANGACC', 'CLOCK', 'FORCE', 'TORQUE', 'CLOCK'):
        target = {} if kind == 'CLOCK' else dict(objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site.name)
        spec.add_sensor(type=getattr(mujoco.mjtSensor, 'mjSENS_' + kind), **target)
    mjm = mjref.with_options(spec.compile(), CG.variants['validation'])
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    sig = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(original, sig))
    assert state.size == mujoco.mj_stateSize(mjm, sig)
    mujoco.mj_getState(original, initial, state, sig)
    start = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, start, state, sig)
    if dtype == np.float32:
        mjref.round_data_f32(start)
    return mjm, start


def _body_fields(model, solved):
    cacc = post_cacc_from_motion(model, solved.cdof, solved.cdof_dot, solved.qvel, solved.qacc)
    contact = postconstraint_contact_wrench(model, solved, contact_force(model, solved))
    force, torque = np.split(solved.xfrc_applied, 2, axis=-1)
    arm = solved.xipos - solved.subtree_com[:, model.body_rootid]
    user = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    user[:, 0] = 0
    zero = np.zeros_like(contact)
    return postconstraint_force_handoff(model, solved.replace(cacc=cacc), contact, zero, zero, user)


def _reference(mjm, model, solved):
    ref = mujoco.MjData(mjm)
    ref.qpos[:] = solved.qpos[0]
    mujoco.mj_kinematics(mjm, ref)
    mujoco.mj_comPos(mjm, ref)
    for field in ('geom_xpos', 'geom_xmat', 'qvel', 'qacc', 'cdof', 'cdof_dot', 'cinert', 'cvel',
                  'subtree_com', 'xipos', 'xfrc_applied', 'site_xpos', 'site_xmat'):
        dest = getattr(ref, field)
        dest[:] = getattr(solved, field)[0].reshape(dest.shape)
    mujoco.mj_collision(mjm, ref)
    mujoco.mj_makeConstraint(mjm, ref)
    level = solved.dtype.name
    patches = metrics.face_patches(mjm, ref) if level == 'float32' else {}
    match = metrics.match_contacts(mjm, [mjref.contacts(mjm, ref)], loader.get_data(model, solved),
                                   'contact_assemble', TABLE, level, solved.dtype,
                                   pointwise=level == 'float64', patches=[patches])
    for check in match.results:
        assert check.ok, check.line()
    slots = np.flatnonzero(solved.contact_cand[0] >= 0)
    indices = np.flatnonzero(ref.contact.efc_address >= 0)
    assert len(slots) == len(indices) > 0
    address = make_constraint_layout(model).contact_efc_address
    for pair in np.unique(solved.contact_geom[0, slots], axis=0):
        numpy_refs = slots[(solved.contact_geom[0, slots] == pair).all(axis=1)]
        refs = indices[(ref.contact.geom[indices] == pair).all(axis=1)]
        assert len(numpy_refs) == len(refs)
        positions = solved.contact_pos[0, numpy_refs]
        order = min(permutations(refs), key=lambda ids: np.linalg.norm(positions - ref.contact.pos[list(ids)],
                                                                       axis=1).sum())
        for slot, index in zip(numpy_refs, order, strict=True):
            contact = ref.contact[index]
            assert contact.dim == solved.contact_dim[0, slot] > 1
            patch = patches.get(tuple(pair))
            if patch is not None:
                contact.pos[:] = patch[np.linalg.norm(patch - solved.contact_pos[0, slot], axis=1).argmin()]
            check = metrics.check_array('pos', solved.contact_pos[0, slot], contact.pos,
                                        *TABLE.lookup('contact_assemble', 'contact_pos', level), solved.dtype)
            assert check.ok, check.line()
            frame = solved.contact_frame[0, slot].ravel()
            alt = metrics.seed_frame(contact.frame, frame, level)
            if alt is not None:
                contact.frame[:] = alt
            check = metrics.check_array('frame', frame, contact.frame,
                                        *TABLE.lookup('contact_assemble', 'contact_frame', level), solved.dtype)
            assert check.ok, check.line()
            width = 2 * (contact.dim - 1)
            rows = slice(address[slot], address[slot] + width)
            assert address[slot] >= 0 and solved.efc_active[0, rows].all()
            ref.efc_force[contact.efc_address:contact.efc_address + width] = solved.efc_force[0, rows]
    assert ref.nefc == np.count_nonzero(solved.efc_active) and ref.efc_force.any()
    mujoco.mj_rnePostConstraint(mjm, ref)
    mujoco.mj_sensorAcc(mjm, ref)
    assert not ref.warning.number.any()
    return ref.sensordata.copy()


@pytest.fixture(scope='module', params=[np.float64, np.float32], ids=['float64', 'float32'])
def frames(request):
    mjm, start = _instrumented(request.param)
    assert mjm.neq == mjm.ntendon == 0 and mjm.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    model = loader.put_model(mjm).cast(request.param)
    data = loader.put_data(mjm, [start], model, request.param)
    solved = []
    for segment in (*SEGMENTS, *SEGMENTS[:-1]):
        data = run_segment(model, data, segment, device='reference')
        if segment == 'solve_cg':
            solved.append(data)
    first, second = solved
    return mjm, model, _body_fields(model, first), _body_fields(model, second), _reference(mjm, model, second)


@pytest.mark.parametrize('stale', [False, True], ids=['current', 'previous'])
@pytest.mark.parametrize('field', ['cacc', 'cfrc_int'])
def test_second_frame(frames, field, stale):
    mjm, model, first, second, expected = frames
    entry = second.replace(**{field: getattr(first, field)}) if stale else second
    guard = -(1 + np.arange(mjm.nsensordata, dtype=entry.dtype))[None, :]
    actual = run_segment(model, entry.replace(sensordata=guard.copy()), 'sensor_acc_frame',
                         device='reference').sensordata
    assert actual.shape == guard.shape and actual.dtype == entry.dtype
    rejected = []
    for sensor, kind in enumerate(map(mujoco.mjtSensor, mjm.sensor_type)):
        start = mjm.sensor_adr[sensor]
        span = slice(start, start + mjm.sensor_dim[sensor])
        if kind == mujoco.mjtSensor.mjSENS_CLOCK:
            np.testing.assert_array_equal(actual[:, span], guard[:, span])
            continue
        force = kind in (mujoco.mjtSensor.mjSENS_FORCE, mujoco.mjtSensor.mjSENS_TORQUE)
        target = force == (field == 'cfrc_int')
        if not stale and not target:
            continue
        check = metrics.check_array(kind.name, actual[:, span], expected[None, span],
                                    *TABLE.lookup('sensor_acc_frame', 'sensordata', entry.dtype.name), entry.dtype)
        assert check.n == 3 and np.isfinite(check.err)
        if stale and target:
            rejected.append(not check.ok)
        else:
            assert check.ok, check.line()
    if stale:
        assert any(rejected), f'previous {field} passed for all affected sensors'
