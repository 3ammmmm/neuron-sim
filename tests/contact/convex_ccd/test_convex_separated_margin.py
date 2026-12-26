"""Positive detection margins use surface witnesses, not a separating projection."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as segment

MARGIN = 1 / 32
AXIAL = (1 / 64, None)
DIAGONAL = (1 / 64, 5 / 256)
OUTSIDE = (5 / 256, 13 / 512)


def _scene(mesh=False, tied=False, vertices=None):
    if vertices is None:
        vertices = ('-1 0 -1  -1 0 1  1 -1 0  1 1 0' if tied else
                    '-1 -1 -1  -1 1 1  1 -1 1  1 1 -1')
    cube = ' '.join(str(value) for corner in np.ndindex(2, 2, 2) for value in (2 * np.array(corner) - 1))
    fixed = 'type="mesh" mesh="cube"' if mesh else 'type="box" size="1 1 1"'
    return mujoco.MjModel.from_xml_string(f'''<mujoco><asset><mesh name="tetra" vertex="{vertices}"/>
      <mesh name="cube" vertex="{cube}"/></asset><worldbody><geom {fixed} margin="{MARGIN}"/>
      <body><freejoint/><geom type="mesh" mesh="tetra"/></body></worldbody></mujoco>''')


def _inputs(mjm, gaps, dtype, tied=False, quaternion=None):
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    model = loader.put_model(mjm)
    refs = []
    for gap_x, gap_y in gaps:
        ref = mujoco.MjData(mjm)
        ref.qpos[:3] = [2 + gap_x, 0 if gap_y is None else (1 if tied else 2) + gap_y, 0]
        if quaternion is not None:
            ref.qpos[3:7] = quaternion
        mujoco.mj_kinematics(mjm, ref)
        ref.geom_xpos[:] = ref.geom_xpos.astype(dtype)
        ref.geom_xmat[:] = ref.geom_xmat.astype(dtype)
        mujoco.mj_collision(mjm, ref)
        refs.append(ref)
    data = loader.make_data(model, len(refs), dtype).replace(
        geom_xpos=np.stack([ref.geom_xpos for ref in refs]).astype(dtype),
        geom_xmat=np.stack([ref.geom_xmat.reshape(-1, 3, 3) for ref in refs]).astype(dtype))
    return model, data, refs


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('gap,mesh,tied,count', [
    (AXIAL, False, False, 2), (DIAGONAL, False, False, 1), (OUTSIDE, False, False, 0),
    (DIAGONAL, True, False, 1), (DIAGONAL, False, True, 1), ((MARGIN, None), False, False, 0),
], ids=['axis', 'diagonal', 'outside', 'mesh-mesh', 'parallel-edges', 'exact-margin'])
def test_margin_witness(dtype, gap, mesh, tied, count):
    mjm = _scene(mesh, tied)
    model, data, (ref,) = _inputs(mjm, [gap], dtype, tied)
    result = segment.run(model, data)
    assert ref.ncon == count == result.ncon.item()
    family = next(fam for fam in make_contact_layout(model).families if fam.name == 'convex_convex')
    slots = np.arange(family.slots.start, family.slots.stop)
    key = 'narrowphase_mesh_mesh' if mesh else 'narrowphase_box_mesh'
    exact = mujoco.mj_geomDistance(mjm, ref, 0, 1, 1, None)
    testing.assert_fields({'contact_dist': result.cand_dist[0, slots].min()}, {'contact_dist': exact}, key,
                          'convex', dtype)
    active = slots[result.cand_dist[0, slots] < MARGIN]
    selected = result.contact_cand[0] >= 0
    np.testing.assert_array_equal(np.sort(result.contact_cand[0, selected]), active)
    if not count:
        np.testing.assert_array_equal(result.cand_dist[0, slots[1:]], 1)
        for field in ('cand_pos', 'cand_frame'):
            values = getattr(result, field)[0, slots]
            np.testing.assert_array_equal(values, np.broadcast_to(values[0], values.shape))
        return
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(getattr(result, 'contact_' + field)[0, selected],
                                      getattr(result, 'cand_' + field)[0, result.contact_cand[0, selected]])
    pos = result.contact_pos[0, selected]
    indices = np.linalg.norm(pos[:, None] - ref.contact.pos, axis=-1).argmin(-1)
    np.testing.assert_array_equal(np.sort(indices), np.arange(count))
    expected_pos = ref.contact.pos[indices].copy()
    if tied and dtype == np.float32:
        expected_pos[:, 2] = np.clip(pos[:, 2], -1, 1)
    testing.assert_fields({'contact_dist': result.contact_dist[0, selected], 'contact_pos': pos,
                           'contact_frame': result.contact_frame[0, selected, 0]},
                          {'contact_dist': ref.contact.dist[indices], 'contact_pos': expected_pos,
                           'contact_frame': ref.contact.frame[indices, :3]}, key, 'convex', dtype)
    np.testing.assert_array_equal(result.contact_geom[0, selected], ref.contact.geom[indices])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotated_vertex_witness(dtype):
    quaternion = np.array([512., 3., 2., 1.])
    model, data, (ref,) = _inputs(_scene(), [(1 / 128, 1 / 128)], dtype,
                                  quaternion=quaternion / np.linalg.norm(quaternion))
    result = segment.run(model, data)
    assert ref.ncon == result.ncon.item() == 1
    slot = result.contact_cand[0, result.contact_cand[0] >= 0].item()
    expected = {'contact_dist': ref.contact.dist[0], 'contact_pos': ref.contact.pos[0],
                'contact_frame': ref.contact.frame[0, :3]}
    for prefix, index in [('cand', slot), ('contact', np.flatnonzero(result.contact_cand[0] >= 0).item())]:
        actual = {f'contact_{field}': getattr(result, f'{prefix}_{field}')[0, index] for field in ('dist', 'pos')}
        actual['contact_frame'] = getattr(result, f'{prefix}_frame')[0, index, 0]
        testing.assert_fields(actual, expected, 'narrowphase_box_mesh', 'convex', dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_mesh_graph_support(dtype):
    angle = np.arange(10) * (2 * np.pi / 10)
    ring = np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), -1)
    vertices = np.vstack((ring, [0, 0, .6], [0, 0, -.6]))
    mjm = _scene(mesh=True, vertices=' '.join(map(str, vertices.ravel())))
    model, data, (ref,) = _inputs(mjm, [AXIAL], dtype)
    result = segment.run(model, data)
    assert ref.ncon == result.ncon.item() == 1
    active = result.contact_cand[0] >= 0
    testing.assert_fields({'contact_pos': result.contact_pos[0, active], 'contact_dist': result.contact_dist[0, active],
                           'contact_frame': result.contact_frame[0, active, 0]},
                          {'contact_pos': ref.contact.pos, 'contact_dist': ref.contact.dist,
                           'contact_frame': ref.contact.frame[:, :3]}, 'narrowphase_mesh_mesh', 'convex', dtype)


def test_margin_batch_tail():
    mjm = _scene()
    model, data, _ = _inputs(mjm, [OUTSIDE] * 129, np.float32)
    _, tail, _ = _inputs(mjm, [DIAGONAL], np.float32)
    before = segment.run(model, data)
    xpos = data.geom_xpos.copy()
    xpos[-1] = tail.geom_xpos[0]
    after = segment.run(model, data.replace(geom_xpos=xpos))
    standalone = segment.run(model, tail)
    assert before.ncon[-1] == 0 and after.ncon[-1] == 1
    for field in segment.BINDING.writes:
        np.testing.assert_array_equal(getattr(after, field)[:-1], getattr(before, field)[:-1], err_msg=field)
        np.testing.assert_array_equal(getattr(after, field)[-1:], getattr(standalone, field), err_msg=field)
