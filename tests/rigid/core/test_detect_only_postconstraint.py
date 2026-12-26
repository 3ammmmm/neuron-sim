"""Trace a packed contact with no solver rows through two independent body trees."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.solver.postconstraint.postconstraint_contact_wrench.reference import postconstraint_contact_wrench
from neuron_sim.rigid.core.postconstraint_force_handoff import postconstraint_force_handoff
from tests.support.contact.contact_import_env import _compare, _prepare


def _model(cone, probe):
    branches = ''.join(f'''
      <body name="root{index}">
        <joint type="slide" axis="{axis}"/>
        <inertial pos="0 0 .5" mass="4" diaginertia="1 1 1"/>
        <body name="leaf{index}"><geom name="ball{index}" size=".25" mass="4"/></body>
      </body>''' for index, axis in enumerate(('1 0 0', '0 1 0')))
    pairs = ''.join(f'<pair geom1="base" geom2="ball{index}" condim="3" margin=".0625" '
                    f'gap="{.125 if index == probe else 0}"/>' for index in range(2))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="{cone}" gravity="0 0 0"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="base" size="1"/>{branches}</worldbody>
      <contact>{pairs}</contact></mujoco>''')


def _recover(model, data, source, address):
    spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
    starts = make_constraint_layout(model).contact_efc_address
    active = np.zeros_like(data.efc_active)
    rows = np.full_like(data.efc_force, np.nan)
    for slot, (start, stop) in enumerate(spans[0]):
        if start >= 0:
            target = slice(starts[slot], starts[slot] + stop - start)
            active[0, target] = True
            rows[0, target] = source.efc_force[start:stop]
    current = data.replace(efc_active=active, efc_force=rows)
    local = contact_force(model, current)
    contact = postconstraint_contact_wrench(model, current, local)
    zero = np.zeros_like(contact)
    return local[0], postconstraint_force_handoff(model, current, contact, zero, zero, zero)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('probe', [0, 1], ids=['before', 'after'])
@pytest.mark.parametrize('state', ['detect', 'active', 'separated'])
def test_detect_only_postconstraint(monkeypatch, dtype, cone, probe, state):
    mjm, source, model, data = _prepare(monkeypatch, _model(cone, probe), dtype)
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    neighbor = 1 - probe
    pose = np.full(2, 1.14, dtype=dtype)
    pose[probe] = {'detect': 1.375, 'active': 1.21, 'separated': 1.6}[state]
    source.qpos[:] = pose.astype(np.float64)
    mujoco.mj_forward(mjm, source)
    mujoco.mj_rnePostConstraint(mjm, source)
    records = mjref.contacts(mjm, source)
    slots = np.array([neighbor] if state == 'separated' else [0, 1])
    assert source.ncon == slots.size
    np.testing.assert_array_equal(records['geom'][:, 1], [mjm.geom(f'ball{slot}').id for slot in slots])
    np.testing.assert_array_equal(records['active'], (slots == neighbor) | (state == 'active'))
    np.testing.assert_array_equal(records['efc_address'] >= 0, records['active'])
    assert np.all(source.efc_type >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))

    layout = make_contact_layout(model)
    assert layout.ncon_max == layout.ncand == 2
    to_slot, to_record = single_candidate_slot_map(layout, 3, records['geom'][None], [source.ncon])
    np.testing.assert_array_equal(to_slot[0], slots)
    candidates = np.where(to_record >= 0, np.arange(2, dtype=np.int32), -1)
    motion = {field: getattr(source, field)[None].astype(dtype) for field in ('cinert', 'cvel', 'cacc', 'subtree_com')}
    data, address = contact_import_frame(data.replace(contact_cand=candidates, **motion), [records],
                                         to_record, to_slot, layout.contact_dim)
    ids = np.arange(source.ncon)
    assert data.ncon[0] == source.ncon
    np.testing.assert_array_equal(data.contact_cand, candidates)
    _compare(source, data, address, slots, ids, 'narrowphase_sphere_sphere')
    if state == 'separated':
        assert data.contact_dist[0, probe] == CONTACT_INACTIVE_DIST and address[0, probe] == -1
    if state == 'detect':
        assert mjm.pair_margin[probe] < records['dist'][probe] < mjm.pair_margin[probe] + mjm.pair_gap[probe]
    spans = fixed_slot_force_span(data.contact_dim, address, candidates >= 0, model.opt.cone)
    for record, slot in enumerate(slots):
        start, stop = spans[0, slot]
        np.testing.assert_array_equal(np.arange(start, stop), np.flatnonzero(source.efc_id == record))

    bounds = metrics.Tolerances.load()
    level = data.dtype.name
    replay = None
    if dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    match = metrics.match_contacts(mjm, [records], loader.get_data(model, data), 'contact_assemble',
                                   bounds, level, dtype, params=True, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    assert match.count == 1 + (state == 'active')

    def check_body(result, field, body):
        actual = getattr(result, field)
        assert actual.dtype == dtype and actual.shape == (1, model.nbody, 6)
        return metrics.check_array(f'{field}[{body}]', actual[0, body], getattr(source, field)[body],
                                   *bounds.lookup('rne_postconstraint', field, level), dtype)

    local, result = _recover(model, data, source, address)
    assert local.dtype == dtype and local[neighbor, 0] > 0
    check = metrics.check_contact_force(mjm, source, local[slots], level, ids=ids)
    assert check.ok, check.line()
    for field in ('cfrc_ext', 'cfrc_int'):
        for body in range(model.nbody):
            check = check_body(result, field, body)
            assert check.ok, check.line()

    leaf = mjm.body(f'leaf{probe}').id
    root = mjm.body(f'root{probe}').id
    other = mjm.body(f'leaf{neighbor}').id
    assert mjm.body_parentid[leaf] == root and mjm.body_parentid[root] == 0
    assert result.cfrc_ext[0, other, 3 + neighbor] > 0
    assert np.any(result.cfrc_int[0, mjm.body_parentid[other], :3])
    if state == 'active':
        assert local[probe, 0] > 0 and result.cfrc_ext[0, leaf, 3 + probe] > 0
    else:
        np.testing.assert_array_equal(local[probe], 0)
        np.testing.assert_array_equal(result.cfrc_ext[0, leaf], 0)
        np.testing.assert_array_equal(result.cfrc_int[0, [leaf, root]], 0)
    if state == 'detect':
        borrowed = address.copy()
        borrowed[0, probe] = address[0, neighbor]
        wrong_local, wrong = _recover(model, data, source, borrowed)
        assert not metrics.check_contact_force(mjm, source, wrong_local[slots], level, ids=ids).ok
        assert not check_body(wrong, 'cfrc_ext', leaf).ok
        for body in (leaf, root, 0):
            assert not check_body(wrong, 'cfrc_int', body).ok
        np.testing.assert_array_equal(wrong.cfrc_int[0, other], result.cfrc_int[0, other])
