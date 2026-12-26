"""A single condim budget selects across height-field sphere and box contacts."""

from dataclasses import replace

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.core.contact_compact.reference import assemble
from tests.contact.hfield.test_hfield_candidate_scatter_behaviour import _scene, _write
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _prism, _solid


def _records(mjm, state, ref, layout, ranges):
    """Map C records to prisms by box overlap or incidence at the ball's grid vertex."""
    records = {}
    box = _solid(mjm, state, 'box')
    for geoms, interval in zip(layout.pair_geom, ranges, strict=True):
        contacts = [contact for contact in ref.contact if np.array_equal(contact.geom, geoms)]
        assert contacts
        slots = []
        for index, slot in enumerate(interval):
            prism = _prism(mjm, state, index)
            if geoms[1] == mjm.geom('ball').id:
                active = np.any(np.all(prism[3:, :2] == state.geom_xpos[geoms[1], :2], axis=1))
            else:
                active = _overlap(prism, box)
            if active:
                slots.append(slot)
        records.update(zip(slots, contacts, strict=True))
    assert len(records) == ref.ncon
    return records


def _check(result, env, records, limit, dtype):
    order = sorted(records, key=lambda slot: (records[slot].dist, slot))
    count = min(limit, len(order))
    row = {name: value[env] for name, value in result.items()}
    testing.assert_fields(row, dict(ncon=count, contact_overflow=len(order) - count), 'contact_assemble', dtype=dtype)
    active = np.flatnonzero(row['contact_cand'] != -1)
    selected = set(row['contact_cand'][active])
    assert len(active) == len(selected) == count
    if dtype == np.float32 and count < len(order):
        cutoff = records[order[count - 1]].dist
        band = 16 * np.finfo(np.float32).eps * abs(cutoff)
        assert {slot for slot in order if records[slot].dist < cutoff - band} <= selected
        assert selected <= {slot for slot in order if records[slot].dist <= cutoff + band}
    else:
        assert selected == set(order[:count])
    for slot in active:
        contact = records[row['contact_cand'][slot]]
        expected = dict(contact_geom=contact.geom, contact_dim=contact.dim, contact_dist=contact.dist,
                        contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3))
        testing.assert_fields({name: row[name][slot] for name in expected}, expected, 'contact_assemble', dtype=dtype)
    return {records[slot].geom[1] for slot in selected}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 2])
@pytest.mark.parametrize('capacity', [2, None], ids=['capped', 'uncapped'])
def test_shared_depth_budget(dtype, nenv, capacity, monkeypatch):
    mjm, _, tables, base, ranges = _scene(dtype)
    mjm.pair_dim[:] = 3
    model = put_model(mjm).cast(dtype)
    limit = base.ncand if capacity is None else capacity
    candidates = {(first, second, 3): entries for (first, second, _), entries in base.candidates.items()}
    layout = replace(base, pair_dim=mjm.pair_dim[base.pair_id], contact_dim=np.full(limit, 3, np.int32),
                     candidates=candidates)
    monkeypatch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
    params = contact_params.make_contact_params(model)
    for heights in ((.02, .12), (.12, .02)):
        states = [_state(mjm, (.03, .04, .23, .95, .19, -.23, .11, .5, .5, height, 1, 0, 0, 0), dtype)
                  for height in heights[:nenv]]
        xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
        xmat = np.stack([state.geom_xmat for state in states]).reshape(nenv, -1, 3, 3).astype(dtype)
        fields = {name: np.full((nenv, layout.ncand, *tail), np.nan, dtype) for name, tail in
                  [('cand_dist', ()), ('cand_pos', (3,)), ('cand_frame', (3, 3))]}
        for pair, interval in enumerate(ranges):
            fields = _write(model, tables, layout, pair, interval, xpos, xmat, fields)
        result = assemble(layout, params, **fields, pair_hit=np.ones((nenv, layout.npair), bool))
        for env, ref in enumerate(testing.staged(mjm, states, 'mj_collision')):
            records = _records(mjm, states[env], ref, layout, ranges)
            assert (len(records) > limit) == (capacity is not None)
            solids = _check(result, env, records, limit, dtype)
            assert mjm.geom('box').id in solids
            assert (mjm.geom('ball').id in solids) == (capacity is None or heights[env] == .02)
