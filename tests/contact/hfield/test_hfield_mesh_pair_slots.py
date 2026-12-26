"""Compare pose-to-slot writes with independent prism geometry and MuJoCo C."""

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.hfield.hfield_mesh_pair_slots import pair_slots
from tests.contact.hfield.test_hfield_convex_transition import _scene
from tests.support.cases.hfield_convex_c_cases import PENETRATING, SEPARATED, TETRA_XML
from tests.contact.hfield.test_hfield_convex_pair import _overlap, _parallel_candidates, _prism


def _tilted(horizontal):
    quat = np.array([.94, .19, -.23, .11])
    return (horizontal, .48, .41, *(quat / np.linalg.norm(quat)))


def _state(model, pose, dtype):
    state = mujoco.MjData(model)
    state.qpos[:] = np.asarray(pose, dtype=dtype)
    mujoco.mj_kinematics(model, state)
    state.geom_xpos[:] = state.geom_xpos.astype(dtype)
    state.geom_xmat[:] = state.geom_xmat.astype(dtype)
    return state


def _check_env(model, state, ref, buffers, env, interval, pair_geom, dtype):
    ground, mesh = pair_geom
    solid = model.mesh_vert.astype(np.float64) @ state.geom_xmat[mesh].reshape(3, 3).T + state.geom_xpos[mesh]
    prisms = [_prism(model, state, prism) for prism in range(len(interval))]
    active = np.array([_overlap(prism, solid) for prism in prisms])
    assert active.sum() == ref.ncon
    target = slice(interval.start, interval.stop)
    np.testing.assert_array_equal(buffers['cand_dist'][env, target] < 0, active)
    for name, value in buffers.items():
        np.testing.assert_array_equal(value[env, target][~active], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0)
    segment = 'narrowphase_hfield_mesh'
    for prism, contact in zip(np.flatnonzero(active), ref.contact, strict=True):
        np.testing.assert_array_equal(contact.geom, [ground, mesh])
        actual = {name: value[env, interval[prism]] for name, value in buffers.items()}
        testing.assert_fields(actual, dict(cand_dist=contact.dist, cand_frame=contact.frame.reshape(3, 3)),
                              segment, dtype=dtype)
        positions = (_parallel_candidates(prisms[prism], solid, contact) if dtype == np.float32 else [contact.pos])
        for index, pos in enumerate(positions):
            try:
                testing.assert_fields(actual, dict(cand_pos=pos), segment, dtype=dtype)
            except AssertionError:
                if index + 1 == len(positions):
                    raise
            else:
                break
    return set(np.flatnonzero(active))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mixed', [False, True], ids=['across_cells', 'different_poses_in_batch'])
def test_pair_slots(dtype, mixed):
    model, layout, pair, interval, terrain, hull = _scene(TETRA_XML, dtype)
    frames = [(_tilted(0.),), (_tilted(.24),)]
    if mixed:
        frames = [(*frames[0], PENETRATING, SEPARATED), (*frames[1], SEPARATED, PENETRATING)]
    nenv = len(frames[0])
    tags = np.arange(1, nenv * layout.ncand + 1, dtype=dtype).reshape(nenv, -1)
    seeds = dict(cand_dist=-tags, cand_pos=tags[..., None] + np.arange(3, dtype=dtype),
                 cand_frame=tags[..., None, None] + np.arange(9, dtype=dtype).reshape(3, 3))
    buffers = {name: value.copy() for name, value in seeds.items()}
    history = []
    for poses in frames:
        states = [_state(model, pose, dtype) for pose in poses]
        xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
        xmat = np.stack([state.geom_xmat for state in states]).reshape(nenv, -1, 3, 3).astype(dtype)
        buffers = pair_slots(layout, pair, terrain, hull, xpos, xmat, **buffers)
        refs = testing.staged(model, states, 'mj_collision')
        history.append([_check_env(model, state, ref, buffers, env, interval, layout.pair_geom[pair], dtype)
                        for env, (state, ref) in enumerate(zip(states, refs, strict=True))])
        for name, value in buffers.items():
            np.testing.assert_array_equal(value[:, :interval.start], seeds[name][:, :interval.start])
            np.testing.assert_array_equal(value[:, interval.stop:], seeds[name][:, interval.stop:])
    before, after = history
    assert before[0] == {19} and after[0] == {20}
    if mixed:
        assert len(before[1]) > 1 and before[1] == after[2]
        assert not before[2] and not after[1]
