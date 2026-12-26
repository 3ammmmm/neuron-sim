"""shape_query on a model with decomposed meshes takes and reports source geom IDs, as contacts do."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.convex_ccd.shape_query.host import shape_query
from neuron_sim.contact.convex_ccd.shape_query.static import resolve

pytest.importorskip('scipy')

from neuron_sim.contact.core.nonconvex_mesh.host import load  # noqa: E402
from tests.contact.core.test_nonconvex_mesh import scene  # noqa: E402

MESH, BALL = 0, 1
# The groove is a U of unit cells with its open channel at x in (1, 2). A ball of radius .25 swept down the
# channel meets cell (1, 0) at y = 1.25; a ball at x = 1.2 overlaps the wall at x = 1.
STARTS = [(1.5, 4, .5), (1.2, 2, .5)]
MOVES = [(0, -4, 0), (0, 0, 0)]


def _setup(dtype=np.float64):
    expanded, model = load(scene('groove'))
    np.testing.assert_array_equal(model.geom_source, [0, 0, 0, 1])
    state = mujoco.MjData(expanded)
    mujoco.mj_kinematics(expanded, state)
    data = SimpleNamespace(geom_xpos=np.tile(state.geom_xpos.astype(dtype), (len(STARTS), 1, 1)),
                           geom_xmat=np.tile(state.geom_xmat.astype(dtype), (len(STARTS), 1, 1)))
    return model.cast(dtype), data


@pytest.mark.parametrize('candidates', [None, [MESH], [MESH, BALL]])
def test_source_ids(candidates):
    model, data = _setup()
    result = shape_query(model, data, BALL, STARTS, np.eye(3), MOVES, candidates=candidates)
    assert result.overlaps.shape == (len(STARTS), model.nsourcegeom)
    np.testing.assert_array_equal(result.hit, [True, True])
    np.testing.assert_array_equal(result.geom, [MESH, MESH])
    np.testing.assert_allclose(result.fraction, [(4 - 1.25) / 4, 0], atol=1e-6)
    np.testing.assert_array_equal(result.overlaps, [[-1, -1], [MESH, -1]])
    np.testing.assert_array_equal(result.count, [0, 1])


def test_empty_candidates():
    model, data = _setup()
    result = shape_query(model, data, BALL, STARTS, np.eye(3), MOVES, candidates=[BALL])
    assert not result.hit.any() and not result.count.any()
    np.testing.assert_array_equal(result.overlaps, -1)


def test_decomposed_mesh_cannot_move():
    model, data = _setup()
    with pytest.raises(ValueError, match='decomposed into 3 convex pieces'):
        shape_query(model, data, MESH, STARTS, np.eye(3), MOVES)


@pytest.mark.parametrize('invalid', [-1, 2])
def test_source_id_out_of_range(invalid):
    model, data = _setup()
    with pytest.raises(IndexError):
        shape_query(model, data, BALL, STARTS, np.eye(3), MOVES, candidates=[invalid])


def test_step_extension_is_refused():
    model, _ = _setup()
    with pytest.raises(NotImplementedError, match='decomposed meshes'):
        resolve(model)


@pytest.mark.simulator
def test_simulator_matches_cpu():
    model, data = _setup(np.float32)
    want = shape_query(model, data, BALL, STARTS, np.eye(3), MOVES)
    got = shape_query(model, data, BALL, STARTS, np.eye(3), MOVES, device='simulator')
    for name in ('hit', 'geom', 'overlaps', 'count'):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)
    np.testing.assert_allclose(got.fraction, want.fraction, atol=1e-5)
