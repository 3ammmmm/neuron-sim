import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.convex_ccd.convex_segment_witness import segment_witness


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('start,weight', [(-1, .25), (2, 0), (-6, 1)], ids=['interior', 'left', 'right'])
def test_oblique_segment(dtype, start, weight):
    # The line passes through (2, 3, -2), perpendicular to its (1, 0, 1) direction there.
    support2 = np.array([[4, -2, 3], [0, 6, 7]], dtype=dtype)
    offsets = np.array([[start], [start + 4]], dtype=dtype)
    support1 = support2 + np.array([2, 3, -2], dtype=dtype) + offsets * np.array([1, 0, 1], dtype=dtype)
    want2 = np.array([4 - 4 * weight, -2 + 8 * weight, 3 + 4 * weight], dtype=dtype)
    nearest = start + weight * 4
    want1 = want2 + np.array([2 + nearest, 3, -2 + nearest], dtype=dtype)
    points = segment_witness(np.stack([support1, support1[::-1]]), np.stack([support2, support2[::-1]]))
    for actual, expected in zip(points, (want1, want2), strict=True):
        np.testing.assert_array_equal(actual, np.stack([expected, expected]), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_coincident_difference_endpoints(dtype):
    support2 = np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    support1 = support2 + np.array([1, -1, 0], dtype=dtype)
    with np.errstate(all='raise'):
        actual = np.stack(segment_witness(support1, support2))
    pairs = np.stack([support1, support2], axis=1)
    legal = pairs if dtype == np.float32 else pairs[1:]
    assert actual.dtype == dtype and any(np.array_equal(actual, pair) for pair in legal)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mesh_vertex_box_edge(dtype):
    tip = np.array([1.042, .213, 1.023], dtype=dtype)
    center = tip.astype(np.float64) + [1, 0, 0]
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      <mesh name="oct" vertex="-1 0 0  1 0 0  0 -1 0  0 1 0  0 0 -1  0 0 1"/>
      </asset><worldbody><geom type="box" size="1 1 1" margin=".1"/>
      <body pos="{' '.join(map(str, center))}"><freejoint/><geom type="mesh" mesh="oct"/></body>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 1 and 0 < data.contact[0].dist < .1
    edge = np.array([[1, -1, 1], [1, 1, 1]], dtype=dtype)
    box, mesh = segment_witness(edge, np.stack([tip, tip]))
    got = dict(contact_dist=np.linalg.norm(box - mesh), contact_pos=(box + mesh) / 2)
    want = dict(contact_dist=data.contact[0].dist, contact_pos=data.contact[0].pos)
    assert_fields(got, want, 'narrowphase_box_mesh', dtype=dtype)
