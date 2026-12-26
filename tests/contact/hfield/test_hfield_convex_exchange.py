from dataclasses import replace
from itertools import product

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_box_interval import write_interval
from neuron_sim.contact.hfield.hfield_mesh_pair_slots import pair_slots
from tests.support.contact.hfield_convex_exchange import hfield_convex_exchange
from tests.contact.hfield.test_hfield_box_interval_behaviour_2 import _scene
from tests.contact.hfield.test_hfield_mesh_pair_slots import _tilted
from tests.contact.hfield.test_hfield_box_interval import _state
from tests.support.cases.hfield_convex_c_cases import PENETRATING, SEPARATED
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def _write(layout, tables, buffers, states, dtype):
    xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
    xmat = np.stack([state.geom_xmat for state in states]).astype(dtype).reshape(len(states), -1, 3, 3)
    for pair, (ground, solid) in enumerate(layout.pair_geom[:2]):
        hull = tables.hulls[tables.geom_convex[solid]]
        if pair == 0:
            buffers = write_interval(layout, pair, tables.hfields[0], hull, xpos[:, ground], xmat[:, ground],
                                     xpos[:, solid], xmat[:, solid], **buffers)
        else:
            buffers = pair_slots(layout, pair, tables.hfields[0], hull, xpos, xmat, **buffers)
    return buffers


def _check(model, state, kind, buffers, env, records, order, to_slot, group_start, dtype):
    from tests.support.mujoco_reference import metrics

    solid = model.geom(kind).id
    width = 2 * (model.hfield_nrow[0] - 1) * (model.hfield_ncol[0] - 1)
    start = 0 if kind == 'box' else width
    vertices = (np.array(list(product((-1, 1), repeat=3))) * model.geom_size[solid] if kind == 'box'
                else model.mesh_vert.astype(np.float64))
    vertices = vertices @ state.geom_xmat[solid].reshape(3, 3).T + state.geom_xpos[solid]
    prisms = [_prism(model, state, prism) for prism in range(width)]
    sources = [index for index, prism in enumerate(prisms) if _overlap(prism, vertices)]
    rows = np.flatnonzero(records['geom'][:, 1] == solid)
    slots = to_slot[rows]
    np.testing.assert_array_equal(np.sort(slots), np.asarray(sources) + start + group_start)
    if not len(rows):
        return slots

    ref = {field: values[rows] for field, values in records.items()}
    if dtype == np.float32:
        for local, prism in enumerate(sources):
            legal = _parallel_candidates(prisms[prism], vertices, state.contact[order[rows[local]]])
            actual = buffers['cand_pos'][env, start + prism]
            ref['pos'][local] = legal[np.argmin(np.linalg.norm(legal - actual, axis=-1))]

    got = {'contact_' + field: buffers['cand_' + field][env, slots - group_start] for field in ('dist', 'pos', 'frame')}
    got['contact_geom'] = np.tile([model.geom('ground').id, solid], (len(slots), 1))
    segment = 'narrowphase_hfield_' + kind
    testing.assert_fields(got, {key: ref[key.removeprefix('contact_')].reshape(value.shape)
                                for key, value in got.items()}, segment, dtype=dtype)
    table = {'contact_' + field: buffers['cand_' + field][env:env + 1, start:start + width]
             for field in ('dist', 'pos', 'frame')}
    table['contact_geom'] = np.tile([model.geom('ground').id, solid], (1, width, 1))
    table['contact_includemargin'] = np.zeros((1, width), dtype=dtype)
    match = metrics.match_contacts(model, [ref], table, segment,
                                   metrics.Tolerances.load(), np.dtype(dtype).name, dtype, pointwise=True)
    assert all(result.ok for result in match.results), [result.line() for result in match.results if not result.ok]
    return slots


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('moving', ['box', 'mesh'])
@pytest.mark.parametrize('shared', [False, True], ids=['alone', 'shared'])
def test_cross_cell_exchange(monkeypatch, dtype, moving, shared):
    from tests.support.mujoco_reference import mjref

    model, layout, tables = _scene(dtype)
    group_start = 0
    if shared:
        dims = layout.pair_dim.copy()
        dims[-1] = 1
        intervals = {(*key[:2], dims[entries[0][0]]): entries for key, entries in layout.candidates.items()}
        group_start = next(entries[0][2] for key, entries in intervals.items() if key[2] == 1)
        layout = replace(layout, pair_dim=dims, candidates=intervals,
                         contact_dim=np.where(np.arange(layout.ncand) < group_start, 1, 3))
    nenv = 2 if shared else 1
    shape = (nenv, layout.ncand)
    buffers = dict(cand_dist=np.full(shape, CONTACT_INACTIVE_DIST, dtype), cand_pos=np.zeros((*shape, 3), dtype),
                   cand_frame=np.zeros((*shape, 3, 3), dtype))
    history = []
    for step, horizontal in enumerate((0., .24)):
        pose = list(_tilted(horizontal))
        pose[2] = .35 if moving == 'box' else .41
        poses = [pose if kind == moving else PENETRATING if shared else SEPARATED for kind in ('box', 'mesh')]
        states = [_state(model, np.concatenate(poses), dtype)]
        if shared:
            states.append(_state(model, SEPARATED * 2, dtype))
        buffers = _write(layout, tables, buffers, states, dtype)
        packed, orders = [], []
        for state in states:
            mujoco.mj_collision(model, state)
            records = mjref.contacts(model, state)
            order = np.arange(state.ncon) if step else np.argsort(-records['geom'][:, 1], kind='stable')
            packed.append({key: value[order] for key, value in records.items()})
            orders.append(order)
        to_slot, to_row = hfield_convex_exchange(layout, 3, buffers, packed)
        assert to_slot.dtype == to_row.dtype == np.int32
        assert to_slot.shape == (nenv, states[0].ncon) and to_row.shape == (nenv, layout.ncon_max)
        for env, state in enumerate(states):
            rows = np.arange(state.ncon)
            slots = to_slot[env, rows]
            np.testing.assert_array_equal(to_row[env, slots], rows)
            np.testing.assert_array_equal(np.flatnonzero(to_row[env] != -1), np.sort(slots))
            np.testing.assert_array_equal(to_slot[env, state.ncon:], -1)
            pairs = {kind: _check(model, state, kind, buffers, env, packed[env], orders[env], to_slot[env],
                                  group_start, dtype) for kind in ('box', 'mesh')}
            if env == 0:
                history.append(pairs)
            else:
                assert state.ncon == 0

    before, after = history
    assert len(before[moving]) == len(after[moving]) == 1
    assert before[moving][0] // 2 != after[moving][0] // 2
    assert to_row[0, before[moving][0]] == -1
    still = 'mesh' if moving == 'box' else 'box'
    np.testing.assert_array_equal(np.sort(before[still]), np.sort(after[still]))
    assert len(after[still]) > 1 if shared else len(after[still]) == 0


def test_reject_capped_or_incomplete_group():
    model, layout, _ = _scene(np.float64)
    buffers = {'cand_dist': np.full((1, layout.ncand), CONTACT_INACTIVE_DIST)}
    records = [dict(dim=np.array([3]), geom=np.array([[model.geom('ground').id, model.geom('mesh').id]]),
                    active=np.array([True]))]
    with pytest.raises(ValueError, match='not uncapped'):
        hfield_convex_exchange(replace(layout, contact_dim=layout.contact_dim[:-1]), 3, buffers, records)
    with pytest.raises(ValueError, match='0 active candidates for 1 C records'):
        hfield_convex_exchange(layout, 3, buffers, records)
