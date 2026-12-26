"""Two height-field pairs refresh disjoint prism ranges in one candidate table."""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_box_interval import write_interval
from neuron_sim.contact.hfield.hfield_candidate_scatter import scatter
from neuron_sim.contact.hfield.hfield_sphere_pair.reference import hfield_sphere_pair
from tests.contact.hfield.test_hfield_sphere_second_pair import check_record
from tests.contact.hfield.test_hfield_box_interval import _check_world, _state
from tests.support.cases.hfield_convex_c_cases import PENETRATING, SEPARATED
from tests.contact.hfield.test_hfield_convex_pair import _prism


def _scene(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <hfield name="flat" nrow="5" ncol="5" size="1 1 1 .1"/></asset>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="ground" type="hfield" hfield="flat"/>
      <body><freejoint/><geom name="box" type="box" size=".3 .28 .16"/></body>
      <body><freejoint/><geom name="ball" type="sphere" size=".125"/></body></worldbody><contact>
      <pair geom1="ground" geom2="box" condim="6"/><pair geom1="ground" geom2="ball"/></contact></mujoco>''')
    for sizes in (mjm.geom_size, mjm.geom_rbound, mjm.hfield_size):
        sizes[:] = sizes.astype(dtype)
    model = put_model(mjm).cast(dtype)
    tables = make_convex(model)
    base = make_contact_layout(model)
    ranges, count = hfield_sphere_slot_ranges(tables.hfields, model.geom_dataid[base.pair_geom[:, 0]])
    families = tuple(replace(family, slots=slice(ranges[family.pairs.start].start,
                                                 ranges[family.pairs.stop - 1].stop)) for family in base.families)
    layout = replace(base, ncand=count, families=families, contact_dim=np.repeat(base.pair_dim, list(map(len, ranges))),
                     candidates={key: ((pair, ranges[pair].start, len(ranges[pair])),)
                                 for key, ((pair, _, _),) in base.candidates.items()})
    return mjm, model, tables, layout, ranges


def _write(model, tables, layout, pair, interval, xpos, xmat, fields):
    ground, solid = layout.pair_geom[pair]
    terrain = tables.hfields[model.geom_dataid[ground]]
    if layout.families[layout.pair_family[pair]].name == 'hfield_convex':
        return write_interval(layout, pair, terrain, tables.hulls[tables.geom_convex[solid]], xpos[:, ground],
                              xmat[:, ground], xpos[:, solid], xmat[:, solid], **fields)
    records = hfield_sphere_pair(terrain, xpos[:, ground], xmat[:, ground], xpos[:, solid], model.geom_size[solid, 0])
    env, index = np.nonzero(records.valid)
    return scatter(**fields, intervals=[(slot, 1) for slot in interval], env=env, prism=records.prism_id[index],
                   offset=np.zeros_like(index), dist=records.dist[env, index], pos=records.pos[env, index],
                   frame=records.frame[env, index])


def _check_ball(mjm, state, geoms, interval, contacts, params, fields, env, dtype):
    """Above a grid vertex, only incident prisms lie within this sphere's radius."""
    center = state.geom_xpos[geoms[1]]
    radius = mjm.geom_size[geoms[1], 0]
    active = np.array([np.any(np.linalg.norm(_prism(mjm, state, prism)[3:] - center, axis=1) < radius)
                       for prism in range(len(interval))])
    target = slice(interval.start, interval.stop)
    np.testing.assert_array_equal(fields['cand_dist'][env, target] != CONTACT_INACTIVE_DIST, active)
    for name in ('cand_pos', 'cand_frame'):
        np.testing.assert_array_equal(fields[name][env, target][~active], 0)
    for prism, contact in zip(np.flatnonzero(active), contacts, strict=True):
        check_record(fields, params, env, interval[prism], contact, dtype)
    return active


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 2])
@pytest.mark.parametrize('first_lift', ['ball', 'box'])
def test_shared_heightfield(dtype, nenv, first_lift, monkeypatch):
    mjm, model, tables, layout, ranges = _scene(dtype)
    monkeypatch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
    params = contact_params.make_contact_params(model)
    names = [mjm.geom(solid).name for ground, solid in layout.pair_geom]
    assert sorted(names) == ['ball', 'box']
    fields = {name: np.full((nenv, layout.ncand, *tail), np.nan, dtype) for name, tail in
              [('cand_dist', ()), ('cand_pos', (3,)), ('cand_frame', (3, 3))]}
    other = 'ball' if first_lift == 'box' else 'box'
    previous = None
    previous_lifts = (None,) * nenv
    for step, lifts in enumerate(((None, None), (first_lift, other), (None, None), (other, first_lift))):
        lifts = lifts[:nenv]
        states = [_state(mjm, (*(SEPARATED if lift == 'box' else PENETRATING), .5, .5 - env,
                               .75 if lift == 'ball' else .0625, 1, 0, 0, 0), dtype) for env, lift in enumerate(lifts)]
        xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
        xmat = np.stack([state.geom_xmat for state in states]).reshape(nenv, -1, 3, 3).astype(dtype)
        for pair in (range(layout.npair) if step % 2 else reversed(range(layout.npair))):
            interval = ranges[pair]
            before = {name: values[:, ranges[1 - pair]].copy() for name, values in fields.items()}
            fields = _write(model, tables, layout, pair, interval, xpos, xmat, fields)
            for name, saved in before.items():
                assert fields[name].dtype == dtype
                np.testing.assert_array_equal(fields[name][:, ranges[1 - pair]], saved, strict=True)
        for env, ref in enumerate(testing.staged(mjm, states, 'mj_collision')):
            for pair, interval in enumerate(ranges):
                geoms = layout.pair_geom[pair]
                contacts = [contact for contact in ref.contact if np.array_equal(contact.geom, geoms)]
                target = slice(interval.start, interval.stop)
                row = {key: values[env, target] for key, values in fields.items()}
                if names[pair] == 'box':
                    active = _check_world(mjm, states[env], SimpleNamespace(ncon=len(contacts), contact=contacts),
                                          geoms, interval, row, dtype)
                    np.testing.assert_array_equal(params.geom[target][active], np.tile(geoms, (len(contacts), 1)))
                else:
                    active = _check_ball(mjm, states[env], geoms, interval, contacts, params, fields, env, dtype)
                assert bool(active.any()) == (names[pair] != lifts[env])
                if previous is not None and names[pair] not in (lifts[env], previous_lifts[env]):
                    for key, values in row.items():
                        np.testing.assert_array_equal(values, previous[key][env, target], strict=True)
        previous = {key: values.copy() for key, values in fields.items()}
        previous_lifts = lifts
