from itertools import combinations, product

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield import hfield_convex_pair as _hfield_convex_pair
from neuron_sim.primitives.vector_math import reference as _math
from tests.support.cases.hfield_convex_c_cases import CASES


def _scene(kind):
    shape = 'type="box" size=".44 .38 .22"' if kind == 'box' else 'mesh="rock" type="mesh"'
    return mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <hfield name="land" nrow="3" ncol="4" size="1.125 .75 .25 .5"
              elevation=".2 .7 .3 .9  .4 .1 1 .5  .3 .6 .8 0"/>
      <mesh name="rock" vertex="-.49 -.32 -.21  .45 -.4 -.24  .52 .39 -.16
                                 -.38 .46 -.19  -.24 -.25 .28  .33 .28 .31"/>
      </asset><worldbody><geom type="hfield" hfield="land" pos=".125 -.0625 .03125" euler="5 -7 12"/>
      <body><freejoint/><geom {shape} euler="11 17 23"/></body></worldbody></mujoco>''')


def _prism(mjm, state, slot):
    row, col = divmod(slot // 2, mjm.hfield_ncol[0] - 1)
    tri = slot % 2
    grid = np.array([(col, row + 1 - tri), (col + tri, row), (col + 1, row + 1)])
    size = mjm.hfield_size[0]
    xy = grid * (2 * size[:2] / (np.array([mjm.hfield_ncol[0], mjm.hfield_nrow[0]]) - 1)) - size[:2]
    heights = mjm.hfield_data.reshape(mjm.hfield_nrow[0], -1)[grid[:, 1], grid[:, 0]] * size[2]
    local = np.column_stack((np.tile(xy, (2, 1)), np.r_[np.full(3, -size[3]), heights]))
    return local @ state.geom_xmat[0].reshape(3, 3).T + state.geom_xpos[0]


def _solid(mjm, state, kind):
    local = (np.array(list(product((-1, 1), repeat=3))) * mjm.geom_size[1] if kind == 'box'
             else mjm.mesh_vert.astype(np.float64))
    return local @ state.geom_xmat[1].reshape(3, 3).T + state.geom_xpos[1]


def _overlap(first, second):
    """SAT without hull tables: enumerate all face triples and all edge pairs."""
    def axes(vertices):
        start, end = np.array(list(combinations(range(len(vertices)), 2))).T
        base, side, tip = np.array(list(combinations(range(len(vertices)), 3))).T
        faces = np.cross(vertices[side] - vertices[base], vertices[tip] - vertices[base])
        return vertices[end] - vertices[start], faces

    edges_a, faces_a = axes(first)
    edges_b, faces_b = axes(second)
    directions = np.vstack((faces_a, faces_b, np.cross(edges_a[:, None], edges_b).reshape(-1, 3)))
    directions = directions[np.any(directions != 0, axis=1)]
    proj_a, proj_b = first @ directions.T, second @ directions.T
    return np.all(proj_a.min(0) < proj_b.max(0)) and np.all(proj_b.min(0) < proj_a.max(0))


def _parallel_candidates(prism, solid, contact):
    """Enumerate support triangles attaining the reference penetration depth."""
    direction = contact.frame[:3]
    score = (solid @ direction)[None, :] - (prism @ direction)[:, None]
    band = 16 * np.finfo(np.float32).eps * abs(contact.dist)
    first, second = np.nonzero(abs(score - contact.dist) <= band)
    delta = prism[first] - solid[second]
    tangent = np.arange(3) != abs(direction).argmax()
    system = np.column_stack((delta[:, tangent], np.ones(len(delta))))
    target = np.append(-contact.dist * direction[tangent], 1.)
    candidates = [contact.pos]
    for triple in combinations(range(len(delta)), 3):
        indices = list(triple)
        matrix = system[indices].T
        if np.linalg.matrix_rank(matrix) < 3:
            continue
        weights = np.linalg.solve(matrix, target)
        if np.all(weights >= 0):
            candidates.append(weights @ ((prism[first[indices]] + solid[second[indices]]) / 2))
    return np.array(candidates)


def _check(kind, locations, dtype, mjm=None, flat=False):
    mjm = _scene(kind) if mjm is None else mjm
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    mjm.hfield_size[:] = mjm.hfield_size.astype(dtype)
    model = loader.put_model(mjm).cast(dtype)
    sources = [mujoco.MjData(mjm) for _ in locations]
    for source, location in zip(sources, locations, strict=True):
        source.qpos[:3] = location
    states = testing.staged(mjm, sources, 'mj_kinematics')
    for state in states:
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
    refs = testing.staged(mjm, states, 'mj_collision')
    xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
    xmat = np.stack([state.geom_xmat for state in states]).reshape(-1, 2, 3, 3).astype(dtype)
    tables = make_convex(model)
    valid, dist, pos, normal = _hfield_convex_pair.contacts(
        tables.hfields[model.geom_dataid[0]], tables.hulls[tables.geom_convex[1]],
        xpos[:, 0], xmat[:, 0], xpos[:, 1], xmat[:, 1])
    nprism = 2 * (mjm.hfield_nrow[0] - 1) * (mjm.hfield_ncol[0] - 1)
    assert valid.shape == dist.shape == (len(states), nprism)
    assert pos.shape == normal.shape == valid.shape + (3,)
    assert valid.dtype == bool and dist.dtype == pos.dtype == normal.dtype == dtype
    np.testing.assert_array_equal(valid.sum(axis=1), [ref.ncon for ref in refs])
    for env, ref in enumerate(refs):
        solid = _solid(mjm, states[env], kind)
        prisms = [_prism(mjm, states[env], slot) for slot in range(nprism)]
        np.testing.assert_array_equal(valid[env], [_overlap(prism, solid) for prism in prisms])
        np.testing.assert_array_equal(ref.contact.geom, np.tile([0, 1], (ref.ncon, 1)))
        for slot, contact in zip(np.flatnonzero(valid[env]), ref.contact, strict=True):
            frame = _math.make_frame(normal[env, slot])
            frame[0] = normal[env, slot]
            segment = f'narrowphase_hfield_{kind}'
            testing.assert_fields(
                dict(contact_dist=dist[env, slot], contact_frame=frame),
                dict(contact_dist=contact.dist, contact_frame=contact.frame.reshape(3, 3)), segment, dtype=dtype)
            candidates = (_parallel_candidates(prisms[slot], solid, contact) if flat and dtype == np.float32
                          else contact.pos[None, :])
            order = np.argsort(np.linalg.norm(candidates - pos[env, slot], axis=1))
            for index in order:
                try:
                    testing.assert_fields(dict(contact_pos=pos[env, slot]), dict(contact_pos=candidates[index]),
                                          segment, dtype=dtype)
                except AssertionError as error:
                    if index == order[-1]:
                        error.add_note(f'env {env}, prism {slot}: no matching witness among {len(order)} candidates')
                        raise
                else:
                    break
    return valid


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_box_across_cells(dtype):
    valid = _check('box', [(.125, -.0625, .22)], dtype)
    assert valid.sum() > 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mesh_across_cells(dtype):
    valid = _check('mesh', [(.21, -.03, .2)], dtype)
    assert valid.sum() > 2


def test_separated():
    assert not _check('mesh', [(0, 0, 2), (3, 1, .1), (0, 0, -2)], np.float64).any()


def test_different_poses_in_batch():
    valid = _check('box', [(.125, -.0625, .22), (.58, .16, .28), (0, 0, 2)], np.float32)
    assert valid[0].any() and valid[1].any() and not valid[2].any()
    assert not np.array_equal(valid[0], valid[1])


def _flat_box(size):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <hfield name="land" size="1 1 1 1" nrow="3" ncol="3"/></asset><worldbody>
      <geom type="hfield" hfield="land"/><body><freejoint/>
      <geom type="box" size="{size}"/></body></worldbody></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_parallel_support_faces(dtype):
    valid = _check('box', [(.125, -.1875, .125)], dtype, _flat_box('.5 .375 .25'), flat=True)
    assert valid.sum() > 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_parallel_support_faces_translated(dtype):
    valid = _check('box', [(.1, -.2, .125)], dtype, _flat_box('.5 .375 .25'), flat=True)
    np.testing.assert_array_equal(np.flatnonzero(valid[0]), [0, 1, 2, 3, 5, 6, 7])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_parallel_support_faces_mixed_batch(dtype):
    locations = np.random.default_rng(615).uniform([-.4, -.4, .04], [.4, .4, .22], size=(19, 3))
    _check('box', locations, dtype, _flat_box('.5 .375 .25'), flat=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', CASES, ids=lambda case: case.name)
def test_calibration(case, dtype):
    kind = 'box' if case.name.startswith('box') else 'mesh'
    model = mujoco.MjModel.from_xml_string(case.xml)
    _check(kind, [case.qpos[:3]], dtype, model, flat=True)


def test_prism_numbering():
    locations = [(col - 1 + dx, row - 1 + dy, .0625) for row in range(2) for col in range(2)
                 for dx, dy in ((.25, .75), (.75, .25))]
    valid = _check('box', locations, np.float64, _flat_box('.03125 .03125 .09375'))
    np.testing.assert_array_equal(valid, np.eye(8, dtype=bool))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['box', 'mesh'])
def test_prism_subset(kind, dtype):
    mjm = _scene(kind)
    model = loader.put_model(mjm).cast(dtype)
    sources = [mujoco.MjData(mjm) for _ in range(3)]
    for source, location in zip(sources, [(.125, -.0625, .22), (.58, .16, .28), (0, 0, 2)], strict=True):
        source.qpos[:3] = location
    states = testing.staged(mjm, sources, 'mj_kinematics')
    xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
    xmat = np.stack([state.geom_xmat for state in states]).reshape(-1, 2, 3, 3).astype(dtype)
    tables = make_convex(model)
    args = (tables.hfields[model.geom_dataid[0]], tables.hulls[tables.geom_convex[1]],
            xpos[:, 0], xmat[:, 0], xpos[:, 1], xmat[:, 1])
    whole = _hfield_convex_pair.contacts(*args)
    assert whole[0].any()
    ids = np.array([11, 0, 5, 5, 7, 2])
    for full, part in zip(whole, _hfield_convex_pair.contacts(*args, prisms=ids), strict=True):
        np.testing.assert_array_equal(part, full[:, ids])
