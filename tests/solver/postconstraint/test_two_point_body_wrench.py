"""Compare two solved capsule/box contact wrenches with the same frozen C solve."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from tests.contact.convex_ccd.test_multipoint_candidate_identity import build_witness
from tests.constraint.contact_rows.test_pyramid_same_pair_distinct_lever_arms import _match
from tests.rigid.core.test_postconstraint_multi_adhesion import _compare, _reference


def _solve(witness, dtype, load, kind):
    mjm = witness.mjm
    source = mujoco.MjData(mjm)
    source.qpos[:] = witness.source.qpos.astype(dtype)
    pair = witness.source.contact.geom[0]
    capsule = mjm.geom_bodyid[pair[0]]
    source.qpos[mjm.jnt_qposadr[mjm.body_jntadr[capsule]]] = dtype(.001)
    source.qfrc_applied[mjm.body_dofadr[capsule] + 2] = dtype(load)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 2 and np.all(source.contact.geom == pair)
    assert np.all(source.contact.efc_address >= 0) and np.all(source.efc_type == kind)
    assert not source.xfrc_applied.any() and not source.contact.adhesion.any()
    for field in (source.efc_force, source.subtree_com, source.contact.pos, source.contact.frame,
                  source.contact.dist, source.contact.friction):
        field[:] = field.astype(dtype)
    return source


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('family', ['frictionless', 'pyramidal', 'elliptic'])
@pytest.mark.parametrize('loads', [(-4096,), (-4096, -8192)], ids=['baseline', 'changing'])
def test_two_point_body_wrench(monkeypatch, dtype, family, loads):
    from tests.support.mujoco_reference import metrics

    witness = build_witness(dtype)
    mjm = witness.mjm
    mjm.geom_size[mjm.geom('capsule0').id, 1] = dtype(.08)
    if family == 'frictionless':
        mjm.geom_condim[:] = 1
    elif family == 'elliptic':
        mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    kind = getattr(mujoco.mjtConstraint, 'mjCNSTR_CONTACT_' + family.upper())
    model = loader.put_model(mjm).cast(dtype)
    sources = [_solve(witness, dtype, load, kind) for load in loads]
    data = loader.put_data(mjm, sources, model, dtype)
    mappings = _match(mjm, model, data, sources)
    local = contact_force(model, data)
    assert local.dtype == dtype
    wrong_pos = data.contact_pos.copy()
    slots = []
    for env, mapping in enumerate(mappings):
        assert sorted(mapping.values()) == [0, 1]
        first, second = sorted(mapping, key=mapping.get)
        slots.append((first, second))
        assert np.any(data.contact_pos[env, first] != data.contact_pos[env, second])
        wrong_pos[env, second] = data.contact_pos[env, first]
        forces = local[env, [first, second]]
        check = metrics.check_contact_force(mjm, sources[env], forces, data.dtype.name)
        assert check.ok, check.line()
        assert np.all(forces[:, 0] > 0) and forces[0, 0] != forces[1, 0]

    actual = postconstraint_contact_wrench(model, data, local)
    expected = np.stack([_reference(mjm, source) for source in sources])
    _compare(actual, expected, dtype)
    bodies = mjm.geom_bodyid[sources[0].contact.geom[0]]
    for point in range(2):
        isolated = np.zeros_like(local)
        for env, pair in enumerate(slots):
            isolated[env, pair[point]] = local[env, pair[point]]
        contribution = postconstraint_contact_wrench(model, data, isolated)
        reference = np.stack([_reference(mjm, source, point) for source in sources])
        _compare(contribution, reference, dtype)
        if len(loads) == 2:
            moments = reference[:, bodies, :3]
            assert np.all(np.any(moments[0] != moments[1], axis=-1))

    wrong = postconstraint_contact_wrench(model, data.replace(contact_pos=wrong_pos), local)
    _compare(wrong[..., 3:], expected[..., 3:], dtype)
    for env in range(len(loads)):
        for body in bodies:
            with pytest.raises(AssertionError, match='cfrc_ext:'):
                _compare(wrong[env, body, :3], expected[env, body, :3], dtype)
