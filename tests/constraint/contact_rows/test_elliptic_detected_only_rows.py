"""A detected-only pair occupies a geometry slot but no packed elliptic rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as constraint_contact_elliptic
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.constraint.contact_rows.elliptic_slot_finish.reference import elliptic_slot_finish
from neuron_sim.constraint.contact_rows.elliptic_slot_rows import elliptic_slot_rows
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.primitives.support.reference import jac
from tests.support.contact.contact_import_env import _compare, _prepare


def _scene(dim, override):
    bodies, pairs = [], []
    for slot, width in enumerate((3, 3, dim, 6)):
        bodies.append(f'<body pos="{slot} 0 .25"><freejoint/>'
                      f'<geom name="ball{slot}" size=".25" mass="{slot + 1}"/></body>')
        pairs.append(f'<pair geom1="floor" geom2="ball{slot}" condim="{width}" margin=".01" '
                     f'gap="{.1 if slot == 1 else 0}"/>')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option cone="elliptic" jacobian="dense" impratio="2"/>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="5 2 1"/>{''.join(bodies)}</worldbody>
      <contact>{''.join(pairs)}</contact></mujoco>''')
    for slot in range(mjm.npair):
        mjm.pair_friction[slot] = np.array([1., .7, .24, .13, .09]) + .02 * slot
        mjm.pair_solref[slot] = [.027 + .01 * slot, .8 + .1 * slot]
        mjm.pair_solimp[slot] = [.45 + .1 * slot, .78 + .05 * slot, .08, .5, 2]
        if slot != 2 or override:
            mjm.pair_solreffriction[slot] = [.063 + .015 * slot, 1.2]
    return mjm


def _import_frame(mjm, source, model, data):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = mjref.contacts(mjm, source)
    layout = make_contact_layout(model)
    assert layout.ncand == layout.ncon_max == 4
    np.testing.assert_array_equal(layout.contact_dim, mjm.pair_dim)
    by_geom = {mjm.geom(f'ball{slot}').id: slot for slot in range(4)}
    slots = np.array([by_geom[geom] for geom in records['geom'][:, 1]], np.int32)
    inverse = np.full((1, layout.ncon_max), -1, np.int32)
    inverse[0, slots] = np.arange(source.ncon)
    candidates = np.where(inverse >= 0, np.arange(4, dtype=np.int32), -1)
    data, address = contact_import_frame(data.replace(contact_cand=candidates), [records], inverse,
                                         slots[None], layout.contact_dim)
    override = np.zeros_like(data.contact_solreffriction)
    override[0, slots] = records['solreffriction']
    data = data.replace(contact_solreffriction=override)
    assert data.ncon[0] == source.ncon
    np.testing.assert_array_equal(data.contact_cand, candidates)
    np.testing.assert_array_equal(data.contact_dist[inverse < 0], CONTACT_INACTIVE_DIST)
    np.testing.assert_array_equal(address[inverse < 0], -1)
    _compare(source, data, address, slots, np.arange(source.ncon), 'narrowphase_plane_sphere')
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    match = metrics.match_contacts(mjm, [records], loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True,
                                   pointwise=True, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    assert match.count == np.count_nonzero(records['active'])
    return data, address, slots


def _assemble(model, data, source, address, slots):
    layout = make_constraint_layout(model)
    data.efc_type[:] = layout.efc_type
    data.efc_id[:] = layout.efc_id
    for field in ('cdof', 'subtree_com', 'qvel'):
        getattr(data, field)[0] = getattr(source, field)
    rows = constraint_contact_elliptic.run(model, data)
    valid = data.contact_cand >= 0
    spans = fixed_slot_force_span(data.contact_dim, address, valid, model.opt.cone)
    owners = contact_row_id_exchange(source.efc_type[None], source.efc_id[None], slots[None])
    bodies = model.geom_bodyid[data.contact_geom[0]]
    packed = elliptic_slot_rows(np.full((1, source.nefc, model.nv), np.nan, data.dtype), data.contact_frame,
                                data.contact_dim, address, valid, *jac(model, data, data.contact_pos, bodies[:, 0]),
                                *jac(model, data, data.contact_pos, bodies[:, 1]))
    expected_active = np.zeros_like(rows.efc_active)
    np.testing.assert_array_equal(spans[address < 0], -1)
    for record, slot in enumerate(slots):
        contact = source.contact[record]
        indices = np.flatnonzero(source.efc_id == record)
        if contact.efc_address < 0:
            assert not indices.size
            continue
        start, stop = spans[0, slot]
        np.testing.assert_array_equal(indices, contact.efc_address + np.arange(contact.dim))
        np.testing.assert_array_equal(np.arange(start, stop), indices)
        fixed = layout.contact_efc_address[slot] + np.arange(contact.dim)
        expected_active[0, fixed] = True
        np.testing.assert_array_equal(owners[0, indices], slot)
        np.testing.assert_array_equal(rows.efc_id[0, fixed], owners[0, indices])
        np.testing.assert_array_equal(rows.efc_type[0, fixed], source.efc_type[indices])
        testing.assert_fields({'efc_J': rows.efc_J[0, fixed]},
                              {'efc_J': source.efc_J.reshape(-1, model.nv)[indices]},
                              'constraint_contact_elliptic', dtype=data.dtype)
        rows.efc_J[0, fixed] = packed[0, start:stop]
    np.testing.assert_array_equal(rows.efc_active, expected_active)
    rows.efc_solref.fill(0)
    rows.efc_solimp.fill(0)
    return elliptic_slot_finish(model, rows)


def _check_rows(source, model, result, slots):
    starts = make_constraint_layout(model).contact_efc_address
    jacobian = source.efc_J.reshape(-1, model.nv)
    for record, slot in enumerate(slots):
        contact = source.contact[record]
        if contact.efc_address < 0:
            continue
        fixed = starts[slot] + np.arange(contact.dim)
        packed = contact.efc_address + np.arange(contact.dim)
        fields = ('efc_pos', 'efc_margin', 'efc_D', 'efc_aref')
        actual = {key: getattr(result, key)[0, fixed] for key in fields}
        expected = {key: getattr(source, key)[packed] for key in fields}
        testing.assert_fields(dict(actual, efc_J=result.efc_J[0, fixed]), dict(expected, efc_J=jacobian[packed]),
                              'constraint_assemble', dtype=result.dtype)
        solref = np.tile(contact.solref, (contact.dim, 1))
        if np.any(contact.solreffriction):
            solref[1:] = contact.solreffriction
        testing.assert_fields({'efc_solref': result.efc_solref[0, fixed], 'efc_solimp': result.efc_solimp[0, fixed]},
                              {'efc_solref': solref, 'efc_solimp': np.tile(contact.solimp, (contact.dim, 1))},
                              'constraint_contact_elliptic', dtype=result.dtype)
        if slot == 2:
            rotation = packed[3:]
            body = model.geom_bodyid[contact.geom[1]]
            angular = model.body_dofadr[body] + 3
            assert np.linalg.matrix_rank(jacobian[rotation, angular:angular + 3]) == contact.dim - 3
            assert np.all(source.efc_aref[rotation] != 0)
            if source.ncon == 4 and source.contact[1].efc_address < 0:
                wrong = rotation + source.contact[1].dim
                np.testing.assert_array_equal(source.efc_id[wrong], record + 1)
                with pytest.raises(AssertionError, match='efc_J'):
                    testing.assert_fields({'efc_J': result.efc_J[0, fixed[3:]]}, {'efc_J': jacobian[wrong]},
                                          'constraint_assemble', dtype=result.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dim', [4, 6])
@pytest.mark.parametrize('override', [False, True], ids=['fallback', 'override'])
def test_detected_only_rows(monkeypatch, dtype, dim, override):
    mjm, source, model, data = _prepare(monkeypatch, _scene(dim, override), dtype)
    source.qvel[:] = np.linspace(.13, .93, mjm.nv).astype(dtype)
    starts = []
    for height, detected, active in [(.232, True, True), (.31, True, False), (.5, False, False), (.241, True, True)]:
        source.qpos.reshape(-1, 7)[:, 2] = np.asarray([.244, height, .237, .229], dtype=dtype)
        mujoco.mj_forward(mjm, source)
        data, address, slots = _import_frame(mjm, source, model, data)
        np.testing.assert_array_equal(slots, [0, 1, 2, 3] if detected else [0, 2, 3])
        np.testing.assert_array_equal(address >= 0, [[True, active, True, True]])
        assert np.any(data.contact_solreffriction[0, 2]) == override
        if detected and not active:
            assert mjm.pair_margin[1] < source.contact[1].dist < mjm.pair_margin[1] + mjm.pair_gap[1]
        result = _assemble(model, data, source, address, slots)
        _check_rows(source, model, result, slots)
        starts.append(address[0, 2])
    assert starts[0] == starts[3] == starts[1] + mjm.pair_dim[1]
    assert starts[1] == starts[2]
