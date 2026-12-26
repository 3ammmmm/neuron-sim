"""Compare uncompressed box candidates to C, with independent prism occupancy."""

from itertools import product

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_box_interval import write_interval
from tests.contact.hfield.test_hfield_convex_transition import _scene
from tests.support.cases.hfield_convex_c_cases import BOX_XML, PENETRATING, SEPARATED
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def _state(model, qpos, dtype):
    state = mujoco.MjData(model)
    state.qpos[:] = np.asarray(qpos, dtype=dtype)
    mujoco.mj_kinematics(model, state)
    state.geom_xpos[:] = state.geom_xpos.astype(dtype)
    state.geom_xmat[:] = state.geom_xmat.astype(dtype)
    return state


def _check_world(model, state, ref, geoms, interval, fields, dtype):
    segment = 'narrowphase_hfield_box'
    solid = geoms[1]
    vertices = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[solid]
    vertices = vertices @ state.geom_xmat[solid].reshape(3, 3).T + state.geom_xpos[solid]
    prisms = [_prism(model, state, index) for index in range(len(interval))]
    active = np.array([_overlap(prism, vertices) for prism in prisms])
    assert active.sum() == ref.ncon
    testing.assert_fields({'valid': fields['cand_dist'] < 0}, {'valid': active}, segment, dtype=dtype)
    for name, value in fields.items():
        np.testing.assert_array_equal(value[~active], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)
    for prism, contact in zip(np.flatnonzero(active), ref.contact, strict=True):
        np.testing.assert_array_equal(contact.geom, geoms)
        positions = (_parallel_candidates(prisms[prism], vertices, contact) if dtype == np.float32
                     else [contact.pos])
        expected = dict(cand_dist=contact.dist, cand_frame=contact.frame.reshape(3, 3))
        actual = {name: value[prism] for name, value in fields.items()}
        for index, pos in enumerate(positions):
            try:
                testing.assert_fields(actual, dict(**expected, cand_pos=pos), segment, dtype=dtype)
            except AssertionError as error:
                if index + 1 == len(positions):
                    error.add_note(f'source prism {prism}, candidate slot {interval[prism]}')
                    raise
            else:
                break
    return active


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
def test_box_interval(dtype, nenv):
    model, layout, pair, interval, terrain, hull = _scene(BOX_XML, dtype)
    geoms = layout.pair_geom[pair]
    ground, solid = geoms
    quat = np.array([.94, .19, -.23, .11])
    single = (-.5, .48, .35, *(quat / np.linalg.norm(quat)))
    tag = np.arange(1, nenv * layout.ncand + 1, dtype=dtype).reshape(nenv, -1)
    seeds = dict(cand_dist=-tag, cand_pos=tag[..., None] + np.arange(3, dtype=dtype),
                 cand_frame=tag[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))
    buffers = {name: value.copy() for name, value in seeds.items()}
    history = []
    for poses in [(single, PENETRATING, PENETRATING), (PENETRATING, PENETRATING, SEPARATED)]:
        states = [_state(model, pose, dtype) for pose in poses[:nenv]]
        xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
        xmat = np.stack([state.geom_xmat for state in states]).reshape(nenv, -1, 3, 3).astype(dtype)
        buffers = write_interval(layout, pair, terrain, hull, xpos[:, ground], xmat[:, ground],
                                 xpos[:, solid], xmat[:, solid], **buffers)
        for name, value in buffers.items():
            assert value.dtype == dtype
            np.testing.assert_array_equal(value[:, :interval.start], seeds[name][:, :interval.start])
            np.testing.assert_array_equal(value[:, interval.stop:], seeds[name][:, interval.stop:])
        masks = []
        for env, ref in enumerate(testing.staged(model, states, 'mj_collision')):
            fields = {name: value[env, interval.start:interval.stop] for name, value in buffers.items()}
            masks.append(_check_world(model, states[env], ref, geoms, interval, fields, dtype))
        history.append(masks)
    before, after = history
    assert before[0].sum() == 1 and np.any(before[0] & ~after[0])
    assert len(np.unique(np.flatnonzero(after[0]) // 2)) > 1
    if nenv > 1:
        np.testing.assert_array_equal(before[1], after[1])
        assert before[2].any() and not after[2].any()
