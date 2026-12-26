"""Recover both families' absolute slots from a single MuJoCo collision pass."""

from dataclasses import replace
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core import contact_params
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_box_interval import write_interval
from neuron_sim.contact.hfield.hfield_capsule_pair_slots import pair_slots as capsule_slots
from neuron_sim.contact.hfield.hfield_mesh_pair_slots import pair_slots as mesh_slots
from tests.support.contact.hfield_capsule_exchange import hfield_capsule_exchange
from tests.support.contact.hfield_convex_exchange import hfield_convex_exchange
from tests.runtime.test_hfield_convex_entry_fixture import _seed, _witness, _world_vertices
from tests.contact.hfield.test_hfield_capsule_entry_reference import _source_rows
from tests.contact.hfield.test_hfield_mesh_pair_slots import _tilted
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.support.cases.hfield_convex_c_cases import BOX_XML, PENETRATING, SEPARATED, TETRA_XML
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def shared_scene(kind, dtype):
    """One terrain, two independently movable bodies, one uncapped condim group."""
    root = ElementTree.fromstring(BOX_XML if kind == 'box' else TETRA_XML)
    world = root.find('worldbody')
    world.find('body/geom').attrib.update(name=kind, contype='0')
    body = ElementTree.SubElement(world, 'body')
    ElementTree.SubElement(body, 'freejoint')
    ElementTree.SubElement(body, 'geom', name='capsule', type='capsule', size='.1 .2', contype='0')
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(root, encoding='unicode'))
    for values in (model.geom_size, model.geom_rbound, model.hfield_size):
        values[:] = values.astype(dtype)
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    numpy_ref = loader.put_model(model).cast(dtype)
    layout = make_contact_layout(numpy_ref)
    pairs = [(model.geom('ground').id, model.geom(name).id) for name in ('capsule', kind)]
    np.testing.assert_array_equal(layout.pair_geom, pairs)
    count = 2 * (model.hfield_nrow[0] - 1) * (model.hfield_ncol[0] - 1)
    widths = 1 + np.arange(count) % 3
    intervals = np.column_stack((np.cumsum(widths) - widths, widths))
    split = widths.sum()
    stop = split + count
    families = tuple(replace(family, slots=slots) for family, slots in zip(
        layout.families, (slice(0, split), slice(split, stop)), strict=True))
    candidates = {(*pairs[0], 3): ((0, 0, split),), (*pairs[1], 3): ((1, split, count),)}
    layout = replace(layout, families=families, candidates=candidates, ncand=stop,
                     contact_dim=np.full(stop, 3, np.int32))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(contact_params, 'make_contact_layout', lambda _: layout)
        params = contact_params._build(numpy_ref)
    return model, layout, make_convex(numpy_ref), intervals, params


def _frame(model, kind, dtype, action, step):
    horizontal = .24 if step and action in ('convex', 'both') else 0.
    convex = list(_tilted(horizontal))
    convex[2] = .35 if kind == 'box' else .41
    if action == 'capsule':
        convex = PENETRATING
    if step and action == 'lift-convex':
        convex = SEPARATED
    center = -.51 if action == 'convex' else -.68
    if step and action in ('capsule', 'both'):
        center += .5
    height = 1. if step and action == 'lift-capsule' else .29
    capsule = (center, -.86, height, 1., 0., 0., 0.)
    return _state(model, (*convex, *capsule), dtype)


def recover_frame(scene, states, buffers):
    """Write both intervals and return the shared table, packed rows and separate maps."""
    from tests.support.mujoco_reference import mjref

    model, layout, tables, intervals, params = scene
    dtype = params.margin.dtype
    xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
    xmat = np.stack([state.geom_xmat for state in states]).astype(dtype).reshape(len(states), -1, 3, 3)
    packed = []
    for state in states:
        mujoco.mj_collision(model, state)
        packed.append(mjref.contacts(model, state))
    ground, capsule = layout.pair_geom[0]
    terrain = tables.hfields[model.geom_dataid[ground]]
    args = (terrain, xpos[:, ground], xmat[:, ground], xpos[:, capsule], xmat[:, capsule],
            model.geom_size[capsule].astype(dtype), (ground, capsule), intervals)
    buffers = capsule_slots(*args, **buffers)
    solid = layout.pair_geom[1, 1]
    hull = tables.hulls[tables.geom_convex[solid]]
    if model.geom_type[solid] == mujoco.mjtGeom.mjGEOM_BOX:
        buffers = write_interval(layout, 1, terrain, hull, xpos[:, ground], xmat[:, ground],
                                 xpos[:, solid], xmat[:, solid], **buffers)
    else:
        buffers = mesh_slots(layout, 1, terrain, hull, xpos, xmat, **buffers)
    return buffers, packed, (hfield_capsule_exchange(*args, layout.ncand, packed),
                             hfield_convex_exchange(layout, 3, buffers, packed))


def _assert_map(mapping, env, rows, slots, nslot):
    forward, inverse = mapping
    assert forward.dtype == inverse.dtype == np.int32
    expected = np.full(forward.shape[1], -1, np.int32)
    expected[rows] = slots
    np.testing.assert_array_equal(forward[env], expected, err_msg='C row source')
    reverse = np.full(nslot, -1, np.int32)
    reverse[slots] = rows
    np.testing.assert_array_equal(inverse[env], reverse, err_msg='slot owner')


def check_frame(scene, states, buffers, packed, maps):
    """Derive source prisms independently of both writers and exchange routines."""
    from tests.support.mujoco_reference import metrics

    model, layout, _, intervals, params = scene
    dtype = params.margin.dtype
    for forward, inverse in maps:
        assert forward.shape == (len(states), max(state.ncon for state in states))
        assert inverse.shape == (len(states), layout.ncand)
    history = []
    for env, (state, records) in enumerate(zip(states, packed, strict=True)):
        sources = {}
        for pair, (ground, solid) in enumerate(layout.pair_geom):
            kind = model.geom(solid).name
            segment = 'narrowphase_hfield_' + kind
            rows = np.flatnonzero((records['geom'] == (ground, solid)).all(axis=1))
            original = {key: value[rows] for key, value in records.items()}
            ref = original
            (_, start, width), = layout.candidates[ground, solid, 3]
            region = slice(start, start + width)
            np.testing.assert_array_equal(params.geom[region], np.tile((ground, solid), (width, 1)))
            if kind == 'capsule':
                local = _source_rows(model, state.geom_xpos, state.geom_xmat.reshape(-1, 3, 3), (ground, solid))
                prisms = np.array(sorted(local), dtype=int)
                slots = intervals[prisms, 0]
            else:
                vertices = _world_vertices(model, state, kind)
                prisms = np.flatnonzero([_overlap(_prism(model, state, index), vertices) for index in range(width)])
                slots = start + prisms
                if dtype == np.float32:
                    ref = dict(original, pos=original['pos'].copy())
                    for index, row in enumerate(rows):
                        legal = _parallel_candidates(_prism(model, state, prisms[index]), vertices, state.contact[row])
                        ref['pos'][index] = _witness(buffers['cand_pos'][env, slots[index]], legal, segment, dtype)
            assert len(rows) == len(slots)
            sources[kind] = prisms
            _assert_map(maps[pair], env, rows, slots, layout.ncand)
            active = buffers['cand_dist'][env, region] != CONTACT_INACTIVE_DIST
            np.testing.assert_array_equal(np.flatnonzero(active) + start, slots)
            got = {'contact_geom': params.geom[None, region],
                   'contact_includemargin': params.includemargin[None, region]}
            for name in ('dist', 'pos', 'frame'):
                values = buffers['cand_' + name][env, region]
                assert values.dtype == dtype
                np.testing.assert_array_equal(values[~active], CONTACT_INACTIVE_DIST if name == 'dist' else 0)
                field = 'contact_' + name
                if len(rows):
                    testing.assert_fields({field: values[active]}, {field: ref[name].reshape(values[active].shape)},
                                          segment, dtype=dtype)
                got[field] = values[None]
            match = metrics.match_contacts(model, [ref], got, segment, metrics.Tolerances.load(), dtype.name,
                                           dtype, pointwise=True, replay=[metrics.replay32_source(
                                               model, state.geom_xpos, state.geom_xmat, original)])
            failures = [result.line() for result in match.results if not result.ok]
            assert not failures, '\n'.join(failures)
        assert sum(map(len, sources.values())) == state.ncon
        history.append(sources)
    return history


def _reject_wrong_sources(scene, states, buffers, packed, maps, previous):
    """Keep both directions mutually consistent and leave every contact field intact."""
    _, layout, _, _, _ = scene
    rows = [np.flatnonzero((packed[0]['geom'] == geoms).all(axis=1)).item() for geoms in layout.pair_geom]
    capsule, convex = [mapping[0][0, row] for mapping, row in zip(maps, rows, strict=True)]
    stride = layout.ncand // layout.npair
    wrong_start = stride + convex - layout.families[1].slots.start
    assert capsule != wrong_start != convex
    for targets in ((convex, capsule), (capsule, wrong_start), previous):
        wrong = []
        for (forward, inverse), row, target in zip(maps, rows, targets, strict=True):
            bad = forward.copy()
            bad[0, row] = target
            reverse = np.full_like(inverse, -1)
            reverse[0, target] = row
            wrong.append((bad, reverse))
        with pytest.raises(AssertionError, match='C row source'):
            check_frame(scene, states, buffers, packed, wrong)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('kind', ['box', 'mesh'])
@pytest.mark.parametrize('action', ['capsule', 'convex', 'both', 'lift-capsule', 'lift-convex'])
def test_shared_sources(monkeypatch, dtype, kind, action):
    scene = shared_scene(kind, dtype)
    model, layout, _, _, _ = scene
    nenv = 2 if action == 'both' else 1
    buffers = {key: np.repeat(value, nenv, axis=0) for key, value in _seed(layout.ncand, dtype).items()}
    history = []
    for step in range(2):
        states = [_frame(model, kind, dtype, action, step)]
        if nenv == 2:
            states.append(_state(model, SEPARATED * 2, dtype))
        buffers, packed, maps = recover_frame(scene, states, buffers)
        history.append(check_frame(scene, states, buffers, packed, maps)[0])
        if nenv == 2:
            assert states[1].ncon == 0
            if step == 0:
                previous = tuple(forward[0].max() for forward, _ in maps)
            else:
                _reject_wrong_sources(scene, states, buffers, packed, maps, previous)
    before, after = history
    for name, role in (('capsule', 'capsule'), (kind, 'convex')):
        assert len(before[name])
        if action == 'lift-' + role:
            assert not len(after[name])
        elif action in (role, 'both'):
            assert len(before[name]) == len(after[name]) == 1
            assert before[name][0] // 2 != after[name][0] // 2
        else:
            np.testing.assert_array_equal(before[name], after[name])
            if action in ('capsule', 'convex'):
                assert len(after[name]) > 1


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_same_prism_tie(monkeypatch, dtype):
    scene = shared_scene('box', dtype)
    model, layout, _, _, _ = scene
    state = _frame(model, 'box', dtype, 'capsule', 0)
    buffers, packed, maps = recover_frame(scene, [state], _seed(layout.ncand, dtype))
    check_frame(scene, [state], buffers, packed, maps)
    vertices = _world_vertices(model, state, 'box')
    for row, slot in enumerate(maps[1][0][0]):
        if slot >= 0:
            prism = _prism(model, state, slot - layout.families[1].slots.start)
            contact = state.contact[row]
            legal = _parallel_candidates(prism, vertices, contact)
            buffers['cand_pos'][0, slot] = legal[np.argmax(np.linalg.norm(legal - contact.pos, axis=1))]
    if dtype == np.float32:
        check_frame(scene, [state], buffers, packed, maps)
    else:
        with pytest.raises(AssertionError, match='contact_pos'):
            check_frame(scene, [state], buffers, packed, maps)
