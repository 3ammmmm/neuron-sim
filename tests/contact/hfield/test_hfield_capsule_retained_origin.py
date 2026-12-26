# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
"""Label precontacts with isolated C heightfield cells, before checking the sparse output."""
# Adapted from MuJoCo 4.1.0 engine_collision_driver.c: check retained prism identities, including ties.

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_pair


def _model(rows, cols, size, radius):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <asset><hfield name="h" nrow="{rows}" ncol="{cols}" size="{' '.join(map(str, size))}"/></asset>
      <worldbody><geom type="hfield" hfield="h"/><body><freejoint/>
      <geom type="capsule" size="{radius} .125"/></body></worldbody></mujoco>''')


def _collide(model, terrain, capsule):
    data = mujoco.MjData(model)
    data.qpos[:3] = capsule
    mujoco.mj_kinematics(model, data)
    data.geom_xpos[0] = terrain
    mujoco.mj_collision(model, data)
    return data


def _by_prism(hfield, radius, capsule):
    """Rebuild each cell from the grid, preserving C's two-triangle traversal."""
    heights = hfield.hfield_data
    rows, cols = heights.shape
    size = hfield.hfield_size.astype(np.float64)
    half = size[:2] / [cols - 1, rows - 1]
    cell = _model(2, 2, [*half, *size[2:]], radius)
    contacts = {}
    for row, col in np.ndindex(rows - 1, cols - 1):
        center = (2 * np.array([col, row]) + 1) * half - size[:2]
        cell.hfield_data[:] = heights[row:row + 2, col:col + 2].ravel()
        data = _collide(cell, [*center, 0], capsule)
        for tri, con in enumerate(data.contact):
            if data.ncon == 1:
                witness = con.pos[:2] - .5 * con.dist * con.frame[:2]
                local = (witness - center) / half
                assert local[0] != local[1], 'a lone contact must be off the shared diagonal'
                tri = int(local[0] > local[1])
            origin = 2 * (row * (cols - 1) + col) + tri
            contacts[origin] = dict(contact_geom=con.geom.copy(), contact_dist=con.dist,
                                    contact_pos=con.pos.copy(), contact_frame=con.frame.reshape(3, 3).copy())
    return contacts


def _legal_selection(records, slots, dtype):
    """Can C's deepest-then-farthest traversal produce precisely these original slots?

    In float32 two scores tie when they differ by less than rounding can make them: 16 eps of the score and, for
    the squared distances, the change from rounding the positions themselves (16 eps of the largest coordinate,
    times 2 * sqrt(score)). Two prisms that share a contact (an end of their common edge) store it rounded apart
    by an ulp of the coordinate, about 1e-8 at 0.1, so their squared distances to a point 4e-3 away differ by
    about 5e-6 of the score, above 16 eps.
    """
    origins = np.array(list(records))
    available = np.isin(origins, slots)
    if len(origins) <= mujoco.mjMAXCONPAIR:
        return available.all()
    points = np.stack([record['contact_pos'] for record in records.values()])
    delta = points[:, None] - points
    squared = np.sum(delta * delta, axis=-1)
    epsilon = 16 * np.finfo(np.float32).eps
    rounding = epsilon * float(abs(points).max())

    def visit(score, remaining, nearest, spread):
        best = np.argmax(score)
        slack = epsilon * abs(score[best]) + 2 * np.sqrt(max(score[best], 0.)) * spread
        choices = [best] if dtype == np.float64 else np.flatnonzero(score >= score[best] - slack)
        for index in choices:
            if not remaining[index]:
                continue
            rest = remaining.copy()
            rest[index] = False
            if not rest.any():
                return True
            distances = np.minimum(nearest, squared[index])
            distances[index] = -np.inf
            if visit(distances, rest, distances, rounding):
                return True
        return False

    return visit(np.array([-record['contact_dist'] for record in records.values()]), available, np.inf, 0.)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('filtered', [False, True], ids=['sparse', 'filtered'])
def test_retained_origins(dtype, filtered):
    rows, cols = 9, 13
    radius = float(dtype(.87 if filtered else .19))
    mjm = _model(rows, cols, [1.5, 1, .25, .5], radius)
    row, col = np.indices((rows, cols))
    mjm.hfield_data[:] = ((3 * row + 5 * col + row * col) % 17 / 32).ravel()
    model = loader.put_model(mjm).cast(dtype)
    hfield = make_convex(model).hfields[model.geom_dataid[0]]
    moved = [.418, .243, .32] if filtered else [.62, .566, .383]
    positions = np.array([[-.393, -.213, .32], moved], dtype=dtype)
    rotations = np.broadcast_to(np.eye(3, dtype=dtype), (len(positions), 3, 3))
    result = hfield_capsule_pair(hfield, np.zeros_like(positions), rotations, positions, rotations,
                                 model.geom_size[1], (0, 1))
    assert result.valid.shape == (len(positions), 2 * (rows - 1) * (cols - 1))
    assert result.valid.dtype == np.bool_
    first = []
    for env, capsule in enumerate(positions):
        ref = _collide(mjm, np.zeros(3), capsule)
        records = _by_prism(hfield, float(model.geom_size[1, 0]), capsule)
        slots = np.flatnonzero(result.valid[env])
        assert len(slots) == ref.ncon > 0
        assert set(slots) <= records.keys()
        assert (len(records) > ref.ncon) == filtered
        assert _legal_selection(records, slots, dtype)
        assert slots[0] > 0 and np.any(np.diff(slots) > 1)
        if not filtered and env == 1:
            assert len(records) == len({slot // 2 for slot in records}) == 2
        first.append(slots[0])
        want = {name: np.stack([records[slot][name] for slot in slots]) for name in records[slots[0]]}
        got = {name: getattr(result, name.removeprefix('contact_'))[env, slots] for name in want}
        testing.assert_fields(got, want, 'narrowphase_hfield_capsule', dtype=dtype)
        if dtype == np.float64 or len(records) == ref.ncon:
            want = dict(contact_geom=ref.contact.geom, contact_dist=ref.contact.dist, contact_pos=ref.contact.pos,
                        contact_frame=ref.contact.frame.reshape(-1, 3, 3))
            testing.assert_fields(got, want, 'narrowphase_hfield_capsule', dtype=dtype)
    assert first[0] != first[1]
