"""Exchange packed C parameters across unequal, uncompressed prism intervals."""

from dataclasses import replace
from itertools import product

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime.loader import put_model
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.slots.contact_margin_to_slots import contact_margin_to_slots
from neuron_sim.contact.slots.contact_slot_solver_params import scatter_contact_solver_params
from neuron_sim.contact.hfield.hfield_capsule_pair_slots import pair_slots
from neuron_sim.contact.slots.multirecord_slot_map import multirecord_slot_map
from neuron_sim.contact.slots.scatter_contact_friction import scatter_contact_friction
from tests.support.contact.hfield_capsule_exchange import hfield_capsule_exchange
from tests.support.contact.hfield_convex_exchange import hfield_convex_exchange
from tests.contact.hfield.test_hfield_candidate_scatter_behaviour import _write
from tests.contact.hfield.test_hfield_candidate_scatter_behaviour_2 import _ball_source, _intervals
from tests.contact.hfield.test_hfield_mesh_pair_slots import _tilted
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.contact.hfield.test_hfield_capsule_retained_origin import _by_prism
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def _scene(kind, dtype):
    from tests.support.mujoco_reference import mjref

    size = '.1 .125' if kind == 'capsule' else '.3 .28 .16'
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <hfield name="flat" nrow="5" ncol="5" size="1 1 1 .125"/>
      <hfield name="wide" nrow="5" ncol="6" size="1.25 1 1 .125"/></asset>
      <default><geom contype="0" conaffinity="0"/></default><worldbody>
      <geom name="ground" type="hfield" hfield="flat"/>
      <geom name="left" type="hfield" hfield="wide" pos="-3 0 0"/>
      <body><freejoint/><geom name="solid" type="{kind}" size="{size}"/></body>
      <body><freejoint/><geom name="ball" type="sphere" size=".0625"/></body></worldbody>
      <contact><pair geom1="left" geom2="ball" condim="3" margin=".003" gap="-.003"
        friction=".61 .72 .03 .004 .005" solref=".017 .83" solimp=".7 .87 .003 .4 2"/>
      <pair geom1="ground" geom2="solid" condim="6" margin=".009" gap="-.009"
        friction="1.1 1.2 .06 .007 .008" solref=".031 1.2" solimp=".8 .94 .005 .6 3"/>
      </contact></mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = put_model(mjm).cast(dtype)
    tables = make_convex(model)
    base = make_contact_layout(model)
    np.testing.assert_array_equal(base.pair_dim, [3, 6])
    spans, count = hfield_sphere_slot_ranges(tables.hfields, model.geom_dataid[base.pair_geom[:, 0]])
    assert spans == (range(40), range(40, 72))
    families = tuple(replace(family, slots=slice(span.start, span.stop))
                     for family, span in zip(base.families, spans, strict=True))
    entries = {key: ((pair, spans[pair].start, len(spans[pair])),)
               for key, ((pair, _, _),) in base.candidates.items()}
    layout = replace(base, families=families, candidates=entries, ncand=count,
                     contact_dim=np.repeat(base.pair_dim, list(map(len, spans))))
    return mjm, model, tables, layout, spans


def _recover(scene, state, records, kind):
    mjm, model, tables, layout, spans = scene
    xpos = state.geom_xpos.astype(model.dtype)[None]
    xmat = state.geom_xmat.astype(model.dtype).reshape(1, -1, 3, 3)
    shape = (1, layout.ncand)
    buffers = dict(cand_dist=np.full(shape, CONTACT_INACTIVE_DIST, model.dtype),
                   cand_pos=np.zeros((*shape, 3), model.dtype), cand_frame=np.zeros((*shape, 3, 3), model.dtype))
    buffers = _write(model, tables, layout, 0, spans[0], xpos, xmat, buffers)
    ground, solid = layout.pair_geom[1]
    terrain = tables.hfields[model.geom_dataid[ground]]
    reference = {name: values.copy() for name, values in records.items()}
    if kind == 'capsule':
        args = (terrain, xpos[:, ground], xmat[:, ground], xpos[:, solid], xmat[:, solid],
                model.geom_size[solid], (ground, solid), _intervals(spans[1]))
        buffers = pair_slots(*args, **buffers)
        forward, reverse = hfield_capsule_exchange(*args, layout.ncand, [records])
        sources = sorted(_by_prism(terrain, mjm.geom_size[solid, 0], state.geom_xpos[solid]))
    else:
        buffers = _write(model, tables, layout, 1, spans[1], xpos, xmat, buffers)
        forward, reverse = hfield_convex_exchange(layout, 6, buffers, [records])
        corners = np.array(list(product((-1, 1), repeat=3))) * mjm.geom_size[solid]
        vertices = corners @ state.geom_xmat[solid].reshape(3, 3).T + state.geom_xpos[solid]
        prisms = [_prism(mjm, state, index) for index in range(len(spans[1]))]
        sources = np.flatnonzero([_overlap(prism, vertices) for prism in prisms])
        if model.dtype == np.float32:
            for row, index in zip(np.flatnonzero(records['dim'] == 6), sources, strict=True):
                legal = _parallel_candidates(prisms[index], vertices, state.contact[row])
                point = buffers['cand_pos'][0, spans[1][index]]
                reference['pos'][row] = legal[np.argmin(np.linalg.norm(legal - point, axis=1))]

    fields = {key.removeprefix('cand_'): value[0] for key, value in buffers.items()}
    fields['active'] = fields['dist'] < 0
    ball_forward, ball_reverse = multirecord_slot_map(layout, 3, fields, records)
    assert not np.any((forward >= 0) & (ball_forward >= 0))
    assert not np.any((reverse >= 0) & (ball_reverse >= 0))
    forward = np.maximum(forward, ball_forward)
    reverse = np.maximum(reverse, ball_reverse)
    left, ball = layout.pair_geom[0]
    center = state.geom_xpos[ball] - state.geom_xpos[left]
    radius = mjm.geom_size[ball, 0]
    sphere = [_ball_source(tables.hfields[model.geom_dataid[left]], center, radius)] if center[2] < radius else []
    expected = np.full(state.ncon, -1)
    for pair, origins in enumerate((sphere, sources)):
        rows = np.flatnonzero((records['geom'] == layout.pair_geom[pair]).all(axis=1))
        assert len(rows) == len(origins)
        expected[rows] = np.asarray(origins, int) + spans[pair].start
    assert len(sources) and np.all(expected >= 0)
    inverse = np.full(layout.ncand, -1)
    inverse[expected] = np.arange(state.ncon)
    np.testing.assert_array_equal(forward[0], expected)
    np.testing.assert_array_equal(reverse[0], inverse)
    np.testing.assert_array_equal(fields['active'], inverse >= 0)
    for pair, family in enumerate(('sphere', kind)):
        rows = np.flatnonzero(records['dim'] == layout.pair_dim[pair])
        for name in ('dist', 'pos', 'frame'):
            key = 'contact_' + name
            values = fields[name][expected[rows]]
            testing.assert_fields({key: values}, {key: reference[name][rows].reshape(values.shape)},
                                  'narrowphase_hfield_' + family, dtype=model.dtype)
    return forward, reverse, expected, buffers, reference


def _exchange(records, forward, reverse, dtype):
    friction, solref, solimp, margin = (records[key].astype(dtype)[None]
                                       for key in ('friction', 'solref', 'solimp', 'includemargin'))
    template = np.full((*reverse.shape, 5), -1, dtype)
    ref, imp = scatter_contact_solver_params(solref, solimp, forward, template[..., :2], template.copy())
    return dict(contact_friction=scatter_contact_friction(friction, forward, template),
                contact_solref=ref, contact_solimp=imp, contact_includemargin=contact_margin_to_slots(margin, reverse))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['capsule', 'box'])
@pytest.mark.parametrize('case', ['move-ball', 'move-solid', 'empty-first'])
def test_current_prism_parameters(monkeypatch, dtype, kind, case):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    scene = _scene(kind, dtype)
    mjm, model, _, layout, spans = scene
    with monkeypatch.context() as patch:
        patch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
        params = contact_params.make_contact_params(model)
    np.testing.assert_array_equal(params.margin + params.gap, 0)
    moved = int(case != 'move-ball')
    for step in (0, 1):
        shift = .5 * step
        horizontal = shift if moved else 0
        solid = ((.18 + horizontal, .21, .19, 1, 0, 0, 0) if kind == 'capsule'
                 else (horizontal, .48, .35, *_tilted(horizontal)[3:]))
        ball = (-3.59 if moved else -3.59 + shift, -.62, .6 if case == 'empty-first' else .041, 1, 0, 0, 0)
        state = _state(mjm, (*solid, *ball), dtype)
        mujoco.mj_collision(mjm, state)
        records = mjref.contacts(mjm, state)
        forward, reverse, expected, buffers, reference = _recover(scene, state, records, kind)
        assert np.count_nonzero(records['dim'] == 3) == int(case != 'empty-first')
        actual = _exchange(records, forward, reverse, dtype)
        want = {}
        for key, values in actual.items():
            field = key.removeprefix('contact_')
            packed = getattr(state.contact, field)
            testing.assert_fields({key: getattr(params, field)[expected]}, {key: packed},
                                  'contact_assemble', dtype=dtype)
            if case != 'empty-first':
                assert np.all(packed[records['dim'] == 3] != packed[records['dim'] == 6])
            want[key] = np.full(values.shape, 0. if key == 'contact_includemargin' else -1.)
            want[key][0, expected] = packed
        testing.assert_fields(actual, want, 'contact_assemble', dtype=dtype)
        got = {'contact_' + key.removeprefix('cand_'): value for key, value in buffers.items()}
        got['contact_geom'] = params.geom[None]
        got.update(actual)
        replay = None
        if dtype == np.float32:
            replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, records)]
        match = metrics.match_contacts(mjm, [reference], got, 'contact_assemble', metrics.Tolerances.load(),
                                       np.dtype(dtype).name, dtype, pointwise=True, replay=replay)
        errors = [result.line() for result in match.results if not result.ok]
        assert not errors, errors
        if not step:
            previous = expected.copy()
            continue
        moving = records['dim'] == layout.pair_dim[moved]
        np.testing.assert_array_equal(previous[~moving], expected[~moving])
        assert not np.intersect1d(previous[moving] // 2, expected[moving] // 2).size
        uniform = expected.copy()
        uniform[records['dim'] == 6] += layout.ncand // layout.npair - spans[1].start
        for wrong in (previous, uniform):
            assert len(np.unique(wrong)) == state.ncon and np.all((0 <= wrong) & (wrong < layout.ncand))
            inverse = np.full_like(reverse, -1)
            inverse[0, wrong] = np.arange(state.ncon)
            bad = _exchange(records, wrong[None], inverse, dtype)
            for key in want:
                with pytest.raises(AssertionError, match=key):
                    testing.assert_fields(bad, {key: want[key]}, 'contact_assemble', dtype=dtype)
