"""A box corner and a tetrahedron tip separated along all three coordinates."""

from itertools import combinations, product

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields


def _world(dtype, margin):
    size = np.array([.5, .4, .3], dtype=dtype)
    tip = np.array([.74, .50, .36], dtype=dtype)
    verts = np.array([[0, 0, 0], [.5, 0, 0], [0, .6, 0], [0, 0, .7]], dtype=dtype)

    def text(values):
        return ' '.join(str(float(value)) for value in values.flat)

    model = mujoco.MjModel.from_xml_string(f'''
      <mujoco><asset><mesh name="tet" vertex="{text(verts)}"/></asset>
      <worldbody><geom name="box" type="box" size="{text(size)}"/>
        <body pos="{text(tip)}"><freejoint/><geom name="tetra" type="mesh" mesh="tet"/></body>
      </worldbody><contact><pair geom1="box" geom2="tetra" margin="{float(dtype(margin))}" gap="0"/></contact>
      </mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    data.geom_xpos[:] = data.geom_xpos.astype(dtype)
    data.geom_xmat[:] = data.geom_xmat.astype(dtype)
    np.testing.assert_array_equal(model.pair_geom1, [model.geom('box').id])
    np.testing.assert_array_equal(model.pair_geom2, [model.geom('tetra').id])
    assert not model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_OVERRIDE
    np.testing.assert_array_equal(model.pair_gap, [0])
    np.testing.assert_array_equal(model.pair_margin, [dtype(margin)])
    mujoco.mj_collision(model, data)
    return model, data, size, tip, verts


def _axis_gap(size, tip, verts):
    box_axes = np.eye(3, dtype=size.dtype)
    edges = np.stack([end - start for start, end in combinations(verts, 2)])
    normals = [np.cross(middle - start, end - start) for start, middle, end in combinations(verts, 3)]
    axes = np.vstack((box_axes, normals, np.cross(box_axes[:, None], edges).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 0] / lengths[lengths > 0, None]
    box = (size * np.array(list(product((-1, 1), repeat=3)), dtype=size.dtype)) @ axes.T
    tetra = (tip + verts) @ axes.T
    return max((tetra.min(0) - box.max(0)).max(), (box.min(0) - tetra.max(0)).max())


@pytest.fixture(params=[np.float32, np.float64])
def bracket(request):
    return tuple(_world(request.param, margin) for margin in (.257, .31))


def test_retained_witness(bracket):
    _, (model, data, size, tip, _) = bracket
    assert data.ncon == 1
    contact = data.contact[0]
    np.testing.assert_array_equal(contact.geom, [model.geom('box').id, model.geom('tetra').id])
    assert 0 < contact.dist < contact.includemargin == model.pair_margin[0]

    offset = tip - size
    distance = np.linalg.norm(offset)
    normal = offset / distance
    lateral = np.cross(normal, np.array([0, 1, 0], dtype=size.dtype))
    lateral /= np.linalg.norm(lateral)
    frame = np.stack((normal, np.cross(lateral, normal), lateral))
    assert_fields({'contact_dist': distance, 'contact_pos': (size + tip) / 2, 'contact_frame': frame.ravel()},
                  {'contact_dist': contact.dist, 'contact_pos': contact.pos, 'contact_frame': contact.frame},
                  'narrowphase_box_mesh', dtype=size.dtype)


def test_reject_axis_gap(bracket):
    (small, rejected, size, tip, verts), (large, retained, *_) = bracket
    np.testing.assert_array_equal(rejected.geom_xpos, retained.geom_xpos)
    np.testing.assert_array_equal(rejected.geom_xmat, retained.geom_xmat)
    np.testing.assert_array_equal(small.geom_size, large.geom_size)
    np.testing.assert_array_equal(small.mesh_vert, large.mesh_vert)
    assert retained.ncon == 1
    assert 0 < _axis_gap(size, tip, verts) < small.pair_margin[0] < retained.contact[0].dist < large.pair_margin[0]
    assert rejected.ncon == 0
    assert rejected.contact.geom.shape == (0, 2)
