"""Same-frame C reference for the two uncapped height-field intervals."""

from itertools import product

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from tests.contact.hfield.test_hfield_box_interval_behaviour_2 import _scene
from tests.contact.hfield.test_hfield_convex_exchange import _write
from tests.contact.hfield.test_hfield_mesh_pair_slots import _tilted
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.support.cases.hfield_convex_c_cases import PENETRATING
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def _seed(nslot, dtype):
    tags = np.arange(1, nslot + 1, dtype=dtype)[None, :]
    return dict(cand_dist=-tags, cand_pos=tags[..., None] + np.arange(3, dtype=dtype),
                cand_frame=tags[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))


def entry_inputs(dtype, moving, stationary_face):
    """Return C model, writer layout/tables, initial candidates and two world-pose snapshots."""
    assert moving in ('box', 'mesh')
    model, layout, tables = _scene(dtype)
    states = []
    for horizontal in (0., .24):
        poses = []
        for kind, height in [('box', .35), ('mesh', .41)]:
            pose = list(_tilted(horizontal if kind == moving else 0.))
            pose[2] = height
            poses.extend(PENETRATING if kind != moving and stationary_face else pose)
        states.append(_state(model, poses, dtype))
    return model, layout, tables, _seed(layout.ncand, dtype), states


def _world_vertices(model, state, kind):
    solid = model.geom(kind).id
    vertices = (np.array(list(product((-1, 1), repeat=3))) * model.geom_size[solid] if kind == 'box'
                else model.mesh_vert.astype(np.float64))
    return vertices @ state.geom_xmat[solid].reshape(3, 3).T + state.geom_xpos[solid]


def _witness(actual, legal, segment, dtype):
    for attempt, index in enumerate(np.argsort(np.linalg.norm(legal - actual, axis=1)), 1):
        try:
            testing.assert_fields({'cand_pos': actual}, {'cand_pos': legal[index]}, segment, dtype=dtype)
        except AssertionError:
            if attempt == len(legal):
                raise
        else:
            return legal[index]


def check_entry(model, qpos, dtype, candidates):
    """Check one uncompressed table; return absolute C source slots for each pair."""
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    state = _state(model, qpos, dtype)
    mujoco.mj_collision(model, state)
    records = mjref.contacts(model, state)
    width = 2 * (model.hfield_nrow[0] - 1) * (model.hfield_ncol[0] - 1)
    prisms = [_prism(model, state, index) for index in range(width)]
    for name, seed in _seed(3 * width, dtype).items():
        assert candidates[name].shape == seed.shape and candidates[name].dtype == seed.dtype, name
        np.testing.assert_array_equal(candidates[name][:, 2 * width:], seed[:, 2 * width:], err_msg='guard ' + name)

    sources = {}
    for pair, kind in enumerate(('box', 'mesh')):
        solid = model.geom(kind).id
        geoms = (model.geom('ground').id, solid)
        rows = np.flatnonzero(np.all(records['geom'] == geoms, axis=1))
        ref = {key: value[rows] for key, value in records.items()}
        vertices = _world_vertices(model, state, kind)
        active = np.array([_overlap(prism, vertices) for prism in prisms])
        sources[kind] = pair * width + np.flatnonzero(active)
        interval = slice(pair * width, (pair + 1) * width)
        fields = {name: candidates[name][0, interval] for name in ('cand_dist', 'cand_pos', 'cand_frame')}
        np.testing.assert_array_equal(fields['cand_dist'] < 0, active, err_msg=kind + ' source slots')
        for name, values in fields.items():
            np.testing.assert_array_equal(values[~active], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)

        segment = 'narrowphase_hfield_' + kind
        testing.assert_fields({name: values[active] for name, values in fields.items()},
                              dict(cand_dist=ref['dist'], cand_frame=ref['frame'].reshape(-1, 3, 3)),
                              segment, dtype=dtype)
        for local, (source, row) in enumerate(zip(np.flatnonzero(active), rows, strict=True)):
            contact = state.contact[row]
            legal = (_parallel_candidates(prisms[source], vertices, contact) if dtype == np.float32
                     else contact.pos[None, :])
            ref['pos'][local] = _witness(fields['cand_pos'][source], legal, segment, dtype)

        got = {'contact_' + name[5:]: values[None] for name, values in fields.items()}
        got.update(contact_geom=np.tile(geoms, (1, width, 1)), contact_includemargin=np.zeros((1, width), dtype))
        match = metrics.match_contacts(model, [ref], got, segment, metrics.Tolerances.load(), np.dtype(dtype).name,
                                       dtype, pointwise=True, replay=[metrics.replay32_source(
                                           model, state.geom_xpos, state.geom_xmat, records)])
        assert all(result.ok for result in match.results), [result.line() for result in match.results if not result.ok]
    assert sum(map(len, sources.values())) == state.ncon
    return sources


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('moving', ['box', 'mesh'])
@pytest.mark.parametrize('stationary_face', [False, True], ids=['single', 'face'])
def test_entry(monkeypatch, dtype, moving, stationary_face):
    model, layout, tables, candidates, states = entry_inputs(dtype, moving, stationary_face)
    history = []
    for state in states:
        candidates = _write(layout, tables, candidates, [state], dtype)
        history.append(check_entry(model, state.qpos, dtype, candidates))

    before, after = history
    old_slot, = before[moving]
    new_slot, = after[moving]
    assert old_slot // 2 != new_slot // 2
    still = 'mesh' if moving == 'box' else 'box'
    np.testing.assert_array_equal(before[still], after[still])
    assert len(after[still]) > 1 if stationary_face else len(after[still]) == 1

    wrong = {name: values.copy() for name, values in candidates.items()}
    for values in wrong.values():
        values[:, [old_slot, new_slot]] = values[:, [new_slot, old_slot]]
    with pytest.raises(AssertionError, match=moving + ' source slots'):
        check_entry(model, states[1].qpos, dtype, wrong)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_parallel_box_witness(monkeypatch, dtype):
    model, layout, tables, seed, states = entry_inputs(dtype, 'mesh', True)
    state = states[0]
    candidates = _write(layout, tables, seed, [state], dtype)
    slots = check_entry(model, state.qpos, dtype, candidates)['box']
    mujoco.mj_collision(model, state)
    solid = model.geom('box').id
    vertices = _world_vertices(model, state, 'box')
    contacts = [contact for contact in state.contact if tuple(contact.geom) == (model.geom('ground').id, solid)]
    for slot, contact in zip(slots, contacts, strict=True):
        legal = _parallel_candidates(_prism(model, state, slot), vertices, contact)
        candidates['cand_pos'][0, slot] = legal[np.argmax(np.linalg.norm(legal - contact.pos, axis=1))]
    if dtype == np.float32:
        check_entry(model, state.qpos, dtype, candidates)
    else:
        with pytest.raises(AssertionError, match='cand_pos'):
            check_entry(model, state.qpos, dtype, candidates)
