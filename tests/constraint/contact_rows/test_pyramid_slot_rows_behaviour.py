"""Check batched imported pyramid rows against the same frames' active C rows."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.contact.contact_row_identity import contact_row_identity
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import reference as pyramid
from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows
from tests.contact.slots.test_capped_contact_import import _model
from tests.contact.slots.test_mixed_group_forward_records import _frame


def _rows(model, data, address, nefc):
    axes = np.empty((*address.shape, 6, model.nv), dtype=data.dtype)
    for _, slots, candidates, _, geoms, bodies, weight in pyramid.tables(model):
        frame, linear, angular, _ = pyramid._directions(model, data, slots, candidates, geoms, bodies, weight)
        axes[:, slots, :3] = frame @ linear
        axes[:, slots, 3:] = frame @ angular
    initial = np.full((data.nenv, nefc + 1, model.nv), -23, dtype=data.dtype)
    return pyramid_slot_rows(data.contact_dim, address, axes, data.contact_friction, initial)


def _check_contacts(mjm, model, data, sources, packed):
    from tests.support.mujoco_reference import metrics

    level = np.dtype(data.dtype).name
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(mjm, source.geom_xpos, source.geom_xmat, records)
                  for source, records in zip(sources, packed, strict=True)]
    match = metrics.match_contacts(mjm, packed, loader.get_data(model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), level, level, replay=replay)
    assert all(result.ok for result in match.results), [result.line() for result in match.results if not result.ok]
    assert match.count == sum(source.ncon for source in sources)


def _compare(actual, expected):
    testing.assert_fields({'efc_J': actual}, {'efc_J': expected}, pyramid.BINDING.segment, dtype=actual.dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fixed,capped,tie', [(3, 6, False), (6, 3, False), (3, 6, True)],
                         ids=['fixed-first', 'fixed-last', 'equal-depth'])
def test_batch_pyramid_rows(monkeypatch, dtype, fixed, capped, tie):
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    mjm.pair_dim[:] = [fixed, fixed, capped, capped, capped]
    mjm.dof_frictionloss[[0, 2]] = .5
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    layout = make_contact_layout(model)
    candidate = {key: start for key, ((_, start, width),) in layout.candidates.items() if width == 1}
    poses = [(1.08, 1.5, 1.12 if tie else 1.03 + env / 10000, 1.12, 1.5) for env in range(129)]
    poses[127] = (1.08, 1.5, 1.5, 1.12, 1.05)
    poses.append((1.5, 1.08, *poses[-1][2:]))
    frames, records, candidates = _frame(mjm, model, poses, dtype, candidate)
    data = loader.make_data(model, 129, dtype)
    batches, supports = [], []
    for tail in (128, 129):
        order = [*range(128), tail]
        sources = [frames[index] for index in order]
        packed = [records[index] for index in order]
        types = np.stack([source.efc_type for source in sources])
        raw_ids = np.stack([source.efc_id for source in sources])
        data.cdof[:] = np.stack([source.cdof for source in sources])
        data.subtree_com[:] = np.stack([source.subtree_com for source in sources])
        data, address, ids = contact_row_identity(data, layout, fixed, capped,
                                                  {key: value[order] for key, value in candidates.items()},
                                                  packed, types, raw_ids)
        _check_contacts(mjm, model, data, sources, packed)
        active = types == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
        env, row = np.nonzero(active)
        slots = ids[env, row]
        assert np.all((slots >= 0) & (slots < address.shape[1]))
        contact = raw_ids[env, row]
        geoms = np.stack([source.contact.geom for source in sources])
        starts = np.stack([source.contact.efc_address for source in sources])
        np.testing.assert_array_equal(data.contact_geom[env, slots], geoms[env, contact])
        np.testing.assert_array_equal(address[env, slots], starts[env, contact])
        np.testing.assert_array_equal(address >= 0, data.contact_cand >= 0)
        ranked = np.flatnonzero(layout.contact_dim == capped)
        depths = np.stack([source.contact.dist[source.contact.dim == capped] for source in sources])
        assert (depths[-1, 0] == depths[-1, 1]) == tie
        ranked_ids = np.take_along_axis(raw_ids, address[:, ranked], axis=1)
        ranked_depths = np.take_along_axis(np.stack([source.contact.dist for source in sources]), ranked_ids, axis=1)
        np.testing.assert_array_equal(ranked_depths, np.sort(depths, axis=1))
        if dtype == np.float64:
            tied = depths[:, 0] == depths[:, 1]
            assert np.all(ranked_ids[tied, 0] < ranked_ids[tied, 1])

        expected = np.stack([source.efc_J.reshape(source.nefc, model.nv) for source in sources])
        actual = _rows(model, data, address, types.shape[1])
        assert actual.dtype == dtype
        _compare(actual[:, :-1][active], expected[active])
        np.testing.assert_array_equal(actual[:, :-1][~active], -23)
        np.testing.assert_array_equal(actual[:, -1], -23)
        support = np.any(expected[-1, active[-1]] != 0, axis=0)
        np.testing.assert_array_equal(np.any(actual[-1, :-1][active[-1]] != 0, axis=0), support)
        supports.append(support)
        batches.append(actual)

    before, after = batches
    np.testing.assert_array_equal(before[:-1], after[:-1])
    assert np.any(supports[0] != supports[1])
    fixed_slots = np.flatnonzero(layout.contact_dim == fixed)
    assert address[-1, fixed_slots[0]] == -1 and address[-1, fixed_slots[1]] >= 0
    wrong_order = [*range(128), 0]
    wrong = data.replace(**{name: getattr(data, name)[wrong_order] for name in (
        'contact_geom', 'contact_cand', 'contact_pos', 'contact_frame', 'contact_dim', 'contact_friction')})
    corrupted = _rows(model, wrong, address[wrong_order], types.shape[1])
    np.testing.assert_array_equal(corrupted[:-1], after[:-1])
    with pytest.raises(AssertionError, match='efc_J'):
        _compare(corrupted[-1, :-1][active[-1]], expected[-1, active[-1]])
