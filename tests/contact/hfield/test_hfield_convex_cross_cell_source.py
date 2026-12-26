"""Cross-cell witnesses from MuJoCo 4.1.0 mjc_ConvexHField and prism records."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield import hfield_convex_pair as _hfield_convex_pair
from neuron_sim.primitives.vector_math import reference as _math
from tests.support.cases.hfield_convex_c_cases import BOX_XML, TETRA_XML


def _run(kind, dtype, locations):
    model = mujoco.MjModel.from_xml_string(BOX_XML if kind == 'box' else TETRA_XML)
    model.geom_size[:] = model.geom_size.astype(dtype)
    model.hfield_size[:] = model.hfield_size.astype(dtype)
    numpy_ref = loader.put_model(model).cast(dtype)
    tables = make_convex(numpy_ref)
    states = []
    for location in locations:
        state = mujoco.MjData(model)
        state.qpos[:3] = np.asarray(location, dtype=dtype)
        quat = np.array([.94, .19, -.23, .11])
        state.qpos[3:] = (quat / np.linalg.norm(quat)).astype(dtype)
        mujoco.mj_kinematics(model, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        states.append(state)
    xpos = np.stack([state.geom_xpos for state in states]).astype(dtype)
    xmat = np.stack([state.geom_xmat for state in states]).astype(dtype).reshape(-1, 2, 3, 3)
    records = _hfield_convex_pair.contacts(
        tables.hfields[numpy_ref.geom_dataid[0]], tables.hulls[tables.geom_convex[1]],
        xpos[:, 0], xmat[:, 0], xpos[:, 1], xmat[:, 1])
    return model, testing.staged(model, states, 'mj_collision'), records


def _source(model, contact):
    """Locate the terrain endpoint of the C witness on the identity-pose heightfield."""
    surface = contact.pos - .5 * contact.dist * contact.frame[:3]
    half = model.hfield_size[0, :2]
    cells = np.array([model.hfield_ncol[0], model.hfield_nrow[0]]) - 1
    grid = (surface[:2] + half) * cells / (2 * half)
    col, row = np.floor(grid).astype(int)
    dx, dy = grid - [col, row]
    assert 0 <= col < cells[0] and 0 <= row < cells[1]
    assert min(dx, dy, 1 - dx, 1 - dy, abs(dx - dy)) > .03, 'ambiguous C witness'
    return row, col, int(dx > dy)


@pytest.mark.parametrize('kind,height', [('box', .35), ('mesh', .41)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cross_cell(kind, height, dtype):
    model, refs, (valid, dist, pos, normal) = _run(kind, dtype, [(0., .48, height), (.24, .48, height)])
    cols = model.hfield_ncol[0] - 1
    assert valid.shape == (2, 2 * cols * (model.hfield_nrow[0] - 1))
    assert valid.dtype == np.bool_
    for env, ref in enumerate(refs):
        assert ref.ncon == 1
        contact = ref.contact[0]
        np.testing.assert_array_equal(contact.geom, [0, 1])
        assert contact.dist < 0
        row, col, triangle = _source(model, contact)
        assert (row, col, triangle) == (2, 1 + env, 1 - env)
        slot = 2 * (row * cols + col) + triangle
        np.testing.assert_array_equal(np.flatnonzero(valid[env]), [slot])
        frame = _math.make_frame(normal[env, slot])
        frame[0] = normal[env, slot]
        testing.assert_fields(
            dict(contact_dist=dist[env, slot], contact_pos=pos[env, slot], contact_frame=frame),
            dict(contact_dist=contact.dist, contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3)),
            f'narrowphase_hfield_{kind}', dtype=dtype)


@pytest.mark.parametrize('kind', ['box', 'mesh'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_separated(kind, dtype):
    model, (ref,), (valid, _, _, _) = _run(kind, dtype, [(.24, .48, .9)])
    assert ref.ncon == 0
    assert valid.shape == (1, 2 * (model.hfield_nrow[0] - 1) * (model.hfield_ncol[0] - 1))
    assert not valid.any()
