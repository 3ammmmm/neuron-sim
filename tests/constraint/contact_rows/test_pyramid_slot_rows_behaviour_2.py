"""Compare mixed fixed-slot contact rows with the same frame's compact C rows."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as constraint_contact_pyramidal
from neuron_sim.constraint.core.constraint_friction import reference as constraint_friction
from neuron_sim.contact.slots.fixed_slot_force_span import fixed_slot_force_span
from neuron_sim.constraint.contact_rows.frictionless_slot_finish.reference import frictionless_slot_finish
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row
from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model
from tests.constraint.contact_rows.test_pyramid_slot_rows_behaviour_3 import _contact_axes
from tests.support.contact.contact_import_env import _prepare

NORMAL = mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS
PYRAMID = mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL


def _match(mjm, source, model, data):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    records = mjref.contacts(mjm, source)
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)]
    match = metrics.match_contacts(mjm, [records], loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True, replay=replay)
    for report in match.results:
        assert report.ok, report.line()


def _assemble(model, data, address, nefc):
    layout = make_constraint_layout(model)
    data.efc_type[:] = layout.efc_type
    data.efc_id[:] = layout.efc_id
    rows = constraint_contact_pyramidal.run(model, constraint_friction.run(model, data))
    compact = np.full((1, nefc + 1, model.nv), -23, dtype=data.dtype)
    for slot in np.flatnonzero((address[0] >= 0) & (data.contact_dim[0] == 1)):
        row = layout.contact_efc_address[slot]
        normal, pos, margin = frictionless_slot_row(model, data, slot)
        compact[:, address[0, slot]] = normal
        rows.efc_pos[:, row], rows.efc_margin[:, row] = pos, margin
        rows.efc_pos_imp[:, row] = pos - margin
        bodies = model.geom_bodyid[data.contact_geom[:, slot]]
        rows.efc_invweight[:, row] = model.body_invweight0[bodies, 0].sum(axis=1)
        rows.efc_active[:, row] = True

    edges = pyramid_slot_rows(data.contact_dim, address, _contact_axes(model, data), data.contact_friction, compact)
    spans = fixed_slot_force_span(data.contact_dim, address, data.contact_cand >= 0, model.opt.cone)
    untouched = np.ones(nefc + 1, bool)
    for slot, (start, stop) in enumerate(spans[0]):
        if start < 0:
            continue
        fixed = layout.contact_efc_address[slot] + np.arange(stop - start)
        rows.efc_J[:, fixed] = edges[:, start:stop]
        untouched[start:stop] = False
    np.testing.assert_array_equal(edges[0, untouched], -23)
    return frictionless_slot_finish(model, rows), spans[0]


def _check(mjm, source, rows, address, owners, spans):
    order = np.argsort(mjm.pair_dim, kind='stable')
    pairs = np.column_stack((mjm.pair_geom1, mjm.pair_geom2))[order]
    np.testing.assert_array_equal(rows.contact_dim[0], mjm.pair_dim[order])
    expected = np.full_like(spans, -1)
    prefix = np.flatnonzero(source.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
    np.testing.assert_array_equal(owners[0, prefix], source.efc_id[prefix])
    mapping = np.full(source.nefc, -1)
    mapping[prefix] = prefix
    for record, contact in enumerate(source.contact):
        slot, = np.flatnonzero((pairs == contact.geom).all(axis=1))
        kind = NORMAL if contact.dim == 1 else PYRAMID
        compact = np.flatnonzero((source.efc_type == kind) & (source.efc_id == record))
        fixed = np.flatnonzero((rows.efc_type[0] == kind) & (rows.efc_id[0] == slot))
        assert len(compact) == len(fixed) == (1 if kind == NORMAL else 2 * (contact.dim - 1))
        np.testing.assert_array_equal(compact, contact.efc_address + np.arange(len(fixed)))
        np.testing.assert_array_equal(owners[0, compact], slot)
        np.testing.assert_array_equal(rows.contact_geom[0, slot], contact.geom)
        expected[slot] = compact[0], compact[-1] + 1
        mapping[compact] = fixed
    np.testing.assert_array_equal(address[0], expected[:, 0])
    np.testing.assert_array_equal(spans, expected)
    np.testing.assert_array_equal(rows.contact_cand[0] >= 0, expected[:, 0] >= 0)
    assert np.all(mapping >= 0)
    np.testing.assert_array_equal(np.flatnonzero(rows.efc_active[0]), np.sort(mapping))
    np.testing.assert_array_equal(rows.efc_type[0, mapping], source.efc_type)
    np.testing.assert_array_equal(rows.efc_id[0, mapping], owners[0])
    fields = ('efc_J', 'efc_pos', 'efc_margin', 'efc_D', 'efc_aref')
    got = {name: getattr(rows, name)[0, mapping] for name in fields}
    want = {name: getattr(source, name) for name in fields}
    want['efc_J'] = want['efc_J'].reshape(source.nefc, mjm.nv)
    testing.assert_fields(got, want, 'constraint_assemble', dtype=rows.dtype)
    vacant = ~rows.efc_active
    np.testing.assert_array_equal(rows.efc_J[vacant], 0)
    np.testing.assert_array_equal(rows.efc_aref[vacant], 0)
    np.testing.assert_array_equal(rows.efc_D[vacant], 1 / rows.dtype.type(1e-15))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dim', [3, 4, 6])
@pytest.mark.parametrize('outer_normal', [True, False], ids=['outer-normal', 'inner-normal'])
def test_mixed_rows(monkeypatch, dtype, dim, outer_normal):
    dims = (1, dim, 1) if outer_normal else (dim, 1, dim)
    mjm = _model(dims)
    mjm.pair_margin[:] = [.003, .007, .009]
    mjm.pair_solref[:] = [[.023, .75], [.037, .91], [.049, 1.12]]
    mjm.pair_solimp[:] = [[.5, .88, .15, .5, 2], [.6, .91, .14, .5, 2], [.7, .96, .13, .5, 2]]
    mjm.pair_friction[:] = np.arange(1, 4)[:, None] * np.array([.37, .29, .13, .09, .07])
    mjm, source, model, data = _prepare(monkeypatch, mjm, dtype)
    source.qvel[:] = np.linspace(-.31, .47, model.nv, dtype=dtype)
    for active in ((0, 1), (0, 1, 2), (1, 2), ()):
        source.qpos[2::7] = np.asarray([.19 + .013 * index if index in active else .5 for index in range(3)], dtype)
        mujoco.mj_forward(mjm, source)
        np.testing.assert_array_equal(source.contact.dim, np.asarray(dims)[list(active)])
        for name in ('cdof', 'subtree_com', 'qvel'):
            getattr(data, name)[0] = getattr(source, name)
        data, address, owners = contact_import_env(model, data, source)
        _match(mjm, source, model, data)
        rows, spans = _assemble(model, data, address, source.nefc)
        _check(mjm, source, rows, address, owners, spans)
