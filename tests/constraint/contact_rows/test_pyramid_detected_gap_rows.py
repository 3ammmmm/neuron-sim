"""Check pyramid row ownership across a detected but inactive middle pair."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.contact.slots.contact_import_frame import contact_import_frame
from tests.support.contact.contact_row_id_exchange import contact_row_id_exchange
from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model
from tests.constraint.contact_rows.test_pyramid_slot_rows_behaviour_3 import _contact_axes
from tests.support.contact.contact_import_env import _prepare

PYRAMID = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL


def _batch(mjm, model, dim, heights):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    layout = make_contact_layout(model)
    data = loader.make_data(model, len(heights), model.dtype)
    sources, records = [], []
    geom = np.full((data.nenv, 3, 2), -1, np.int32)
    for env, height in enumerate(heights):
        source = mujoco.MjData(mjm)
        source.qpos[2::7] = np.asarray([.137, height, .193], dtype=data.dtype)
        source.qvel[:] = np.asarray((env + 1) * np.arange(1, model.nv + 1) / 71, dtype=data.dtype)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
        records.append(mjref.contacts(mjm, source))
        geom[env, :source.ncon] = source.contact.geom
        data.qvel[env] = source.qvel
        data.cdof[env] = source.cdof
        data.subtree_com[env] = source.subtree_com

    counts = [source.ncon for source in sources]
    to_slot, to_record = single_candidate_slot_map(layout, dim, geom, counts)
    candidates = np.where(to_record >= 0, np.arange(3, dtype=np.int32), -1)
    data, address = contact_import_frame(data.replace(contact_cand=candidates), records, to_record,
                                         to_slot, layout.contact_dim)
    np.testing.assert_array_equal(data.ncon, counts)
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, contact)
                  for source, contact in zip(sources, records, strict=True)]
    match = metrics.match_contacts(mjm, records, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True, replay=replay)
    for report in match.results:
        assert report.ok, report.line()
    assert match.count == sum(np.count_nonzero(contact['active']) for contact in records)
    return data, address, to_slot, sources


def _check(mjm, source, env, rows, address, to_slot, edges, state):
    detected = state != 'separated'
    live = state == 'active'
    slots = [0, 1, 2] if detected else [0, 2]
    assert source.ncon == len(slots)
    np.testing.assert_array_equal(source.contact.geom2, mjm.pair_geom2[slots])
    np.testing.assert_array_equal(to_slot[env, :source.ncon], slots)
    np.testing.assert_array_equal(rows.contact_cand[env] >= 0, [True, detected, True])
    np.testing.assert_array_equal(address[env] >= 0, [True, live, True])
    if not live:
        assert address[env, 1] == -1
    np.testing.assert_array_equal(address[env, slots], source.contact.efc_address)
    np.testing.assert_array_equal(rows.contact_geom[env, slots], source.contact.geom)
    testing.assert_fields({'contact_dist': rows.contact_dist[env, slots]},
                          {'contact_dist': source.contact.dist}, 'contact_assemble', dtype=rows.dtype)
    if state == 'gap':
        middle = source.contact[1]
        assert middle.includemargin < middle.dist < middle.includemargin + mjm.pair_gap[1]
        assert middle.efc_address == -1

    compact = np.flatnonzero(source.efc_type == PYRAMID)
    records = source.efc_id[compact]
    width = 2 * (mjm.pair_dim[0] - 1)
    owners = contact_row_id_exchange(source.efc_type[None], source.efc_id[None], to_slot[env:env + 1])
    active_slots = [0, 1, 2] if live else [0, 2]
    np.testing.assert_array_equal(owners[0, compact], np.repeat(active_slots, width))
    np.testing.assert_array_equal(records, np.repeat([slots.index(slot) for slot in active_slots], width))
    if state == 'gap':
        assert records[width] == 2 and source.contact[2].efc_address == compact[width]
    fixed = np.flatnonzero(rows.efc_active[env] & (rows.efc_type[env] == PYRAMID))
    by_slot = np.flatnonzero(rows.efc_type[env] == PYRAMID).reshape(3, width)
    np.testing.assert_array_equal(fixed, by_slot[active_slots].ravel())
    np.testing.assert_array_equal(rows.efc_id[env, fixed], owners[0, compact])
    reference = source.efc_J.reshape(source.nefc, mjm.nv)[compact]
    for actual in (edges[env, compact], rows.efc_J[env, fixed]):
        row, column = np.nonzero(actual)
        np.testing.assert_array_equal(mjm.dof_bodyid[column], mjm.geom_bodyid[source.contact.geom2[records[row]]])
        testing.assert_fields({'efc_J': actual}, {'efc_J': reference}, 'constraint_assemble', dtype=rows.dtype)
    fields = ('efc_pos', 'efc_D', 'efc_aref')
    testing.assert_fields({name: getattr(rows, name)[env, fixed] for name in fields},
                          {name: getattr(source, name)[compact] for name in fields},
                          'constraint_assemble', dtype=rows.dtype)
    untouched = np.ones(edges.shape[1], bool)
    untouched[compact] = False
    np.testing.assert_array_equal(edges[env, untouched], -23)
    inactive = (rows.efc_type[env] == PYRAMID) & ~rows.efc_active[env]
    assert inactive.sum() == (0 if live else width)
    np.testing.assert_array_equal(rows.efc_J[env, inactive], 0)
    np.testing.assert_array_equal(rows.efc_aref[env, inactive], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('mixed', [False, True], ids=['gap', 'mixed'])
def test_detected_gap_rows(monkeypatch, dtype, dim, mixed):
    mjm = _model((dim,) * 3)
    mjm.pair_margin[1] = .03125
    mjm.pair_gap[1] = .125
    mjm.pair_friction[:] = np.arange(1, 4)[:, None] * np.array([.37, .29, .17, .13, .09])
    mjm.pair_solref[:] = [[.03125, .75], [.046875, 1], [.0625, 1.25]]
    mjm, _, model, _ = _prepare(monkeypatch, mjm, dtype)
    states = {'gap': .345}
    if mixed:
        states.update(active=.268, separated=.47)
    data, address, to_slot, sources = _batch(mjm, model, dim, states.values())
    layout = make_constraint_layout(model)
    data.efc_type[:] = layout.efc_type
    data.efc_id[:] = layout.efc_id
    rows = constraint_assemble.finish(model, constraint_contact_pyramidal.run(model, data))
    initial = np.full((data.nenv, max(source.nefc for source in sources) + 1, model.nv), -23, dtype)
    edges = pyramid_slot_rows(data.contact_dim, address, _contact_axes(model, data), data.contact_friction, initial)
    assert edges.dtype == rows.efc_J.dtype == rows.efc_D.dtype == rows.efc_aref.dtype == dtype
    for env, state in enumerate(states):
        _check(mjm, sources[env], env, rows, address, to_slot, edges, state)
