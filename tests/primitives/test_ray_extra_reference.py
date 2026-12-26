"""Independent MuJoCo C references for batched local cylinder/heightfield rays.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.ray_extra.reference import ray_cylinder, ray_hfield
from neuron_sim.primitives.ray_extra.static import CELL_CORNERS
from neuron_sim.runtime import loader
from neuron_sim.types import Model, Option
from tests.support import fixtures as testing


def check(got, want, dtype):
    got, want = np.asarray(got), np.asarray(want, dtype=np.float64)
    testing.assert_fields({"hit": np.isfinite(got)}, {"hit": np.isfinite(want)}, "ray", dtype=dtype)
    testing.assert_fields({"ray_dist": np.where(np.isfinite(got), got, -1)},
                          {"ray_dist": np.where(np.isfinite(want), want, -1)}, "ray", dtype=dtype)


def cylinder_reference(size, pnt, vec):
    shape = np.broadcast_shapes(size.shape[:-1], pnt.shape[:-1], vec.shape[:-1])
    size, pnt, vec = (np.broadcast_to(value, (*shape, 3)).astype(np.float64).reshape(-1, 3)
                      for value in (size, pnt, vec))
    result = [mujoco.mju_rayGeom(np.zeros(3), np.eye(3).ravel(), extent, point, direction,
                               mujoco.mjtGeom.mjGEOM_CYLINDER)
              for extent, point, direction in zip(size, pnt, vec, strict=True)]
    result = np.asarray(result).reshape(shape)
    return np.where(result >= 0, result, np.inf)


def terrain(nrow=16, ncol=16, flat=False):
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco>
      <asset><hfield name="unused" nrow="2" ncol="3" size="1 1 1 .1"/>
        <hfield name="terrain" nrow="{nrow}" ncol="{ncol}" size="2 1.5 1.25 .4"/></asset>
      <worldbody><geom type="hfield" hfield="terrain"/></worldbody></mujoco>""")
    row, col = np.meshgrid(np.arange(nrow), np.arange(ncol), indexing="ij")
    height = np.full((nrow, ncol), .5) if flat else .5 + .24 * np.sin(col * 1.7) + .2 * np.cos(row * 1.3)
    mjm.hfield_data[mjm.hfield_adr[1]:] = height.ravel()
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    return mjm, mjd, loader.put_model(mjm)


def hfield_reference(mjm, mjd, pnt, vec):
    pnt, vec = np.broadcast_arrays(pnt, vec)
    result = [mujoco.mj_rayHfield(mjm, mjd, 0, point, direction)
              for point, direction in zip(pnt.astype(np.float64).reshape(-1, 3),
                                          vec.astype(np.float64).reshape(-1, 3), strict=True)]
    result = np.asarray(result).reshape(pnt.shape[:-1])
    return np.where(result >= 0, result, np.inf)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("pnt,vec", [
    ([3, 0, .2], [-1, 0, 0]),
    ([.1, .2, 3], [0, 0, -2]),
    ([.1, .2, -3], [0, 0, 1]),
    ([0, 0, 0], [2, 0, .1]),
    ([0, 0, 0], [0, 0, 1]),
    ([-2, 1, 0], [1, 0, 0]),
    ([-2, 1.01, 0], [1, 0, 0]),
    ([1, 0, 0], [-1, 0, 0]),
    ([0, 0, 1.5], [0, 0, 1]),
    ([3, 0, 2], [-1, 0, 0]),
    ([0, 0, 0], [0, 0, 0]),
    ([2, 0, 0], [0, 0, 1]),
])
def test_cylinder_boundaries(dtype, pnt, vec):
    size = np.array([1, 1.5, 0], dtype=dtype)
    pnt, vec = np.asarray(pnt, dtype=dtype), np.asarray(vec, dtype=dtype)
    check(ray_cylinder(size, pnt, vec), cylinder_reference(size, pnt, vec), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_cylinder_batch(dtype, nenv):
    rng = np.random.default_rng(314)
    pnt = rng.uniform(-3, 3, (nenv, 1, 3)).astype(dtype)
    vec = rng.normal(size=(1, 31, 3)).astype(dtype)
    size = rng.uniform(.3, 2, (nenv, 1, 3)).astype(dtype)
    check(ray_cylinder(size, pnt, vec), cylinder_reference(size, pnt, vec), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("pnt,vec", [
    ([.13, -.27, 3], [0, 0, -1]),
    ([-3, -.2, .24], [1, .13, .02]),
    ([-3, .25, -.2], [1, 0, 0]),
    ([3, .25, -.2], [-1, 0, 0]),
    ([.25, -3, -.2], [0, 1, 0]),
    ([.25, 3, -.2], [0, -1, 0]),
    ([.1, .2, -2], [0, 0, 2]),
    ([-3, 1.6, .5], [1, 0, 0]),
    ([.13, -.27, 1.1], [.2, .1, -1]),
    ([.13, -.27, .1], [0, 0, 1]),
    ([.13, -.27, .1], [0, 0, -1]),
    ([.13, -.27, -.2], [0, 0, 1]),
    ([-3, .2, .2], [1, 0, 0]),
    ([3, .2, .2], [-1, 0, 0]),
    ([.2, -3, .2], [0, 1, 0]),
    ([.2, 3, .2], [0, -1, 0]),
    ([0, 0, 2], [0, 0, 0]),
    ([0, 0, .5], [0, 0, 0]),
])
def test_hfield_cases(dtype, pnt, vec):
    mjm, mjd, model = terrain()
    pnt, vec = np.asarray(pnt, dtype=dtype), np.asarray(vec, dtype=dtype)
    check(ray_hfield(model, 1, model.hfield_size[1], pnt, vec),
          hfield_reference(mjm, mjd, pnt, vec), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_hfield_batch(dtype, nenv):
    mjm, mjd, model = terrain()
    rng = np.random.default_rng(215)
    pnt = rng.uniform([-3, -2, -.6], [3, 2, 2], (nenv, 1, 3)).astype(dtype)
    vec = rng.normal(size=(1, 37, 3)).astype(dtype)
    check(ray_hfield(model, 1, model.hfield_size[1], pnt, vec),
          hfield_reference(mjm, mjd, pnt, vec), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nrow,ncol", [(17, 17), (3, 17), (17, 2)])
def test_hfield_grid_and_long_traversal(dtype, nrow, ncol):
    mjm, mjd, model = terrain(nrow, ncol, flat=True)
    grid_x = np.linspace(-2, 2, ncol, dtype=dtype)
    grid_y = np.linspace(-1.5, 1.5, nrow, dtype=dtype)
    pos_x, pos_y = np.meshgrid(grid_x, grid_y)
    pnt = np.stack((pos_x, pos_y, np.full_like(pos_x, 2)), axis=-1)
    vec = np.array([0, 0, -1], dtype=dtype)
    check(ray_hfield(model, 1, model.hfield_size[1], pnt, vec), hfield_reference(mjm, mjd, pnt, vec), dtype)
    pnt = np.asarray([[-3, -1.5, 1], [3, 1.5, 1], [-3, 0, 1], [0, -3, 1]], dtype=dtype)
    vec = np.asarray([[1, .5, -.09], [-1, -.5, -.09], [1, 0, -.09], [0, 1, -.09]], dtype=dtype)
    check(ray_hfield(model, 1, model.hfield_size[1], pnt, vec), hfield_reference(mjm, mjd, pnt, vec), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nrow,ncol", [(16, 16), (3, 19), (23, 2)])
def test_hfield_random_rectangles(dtype, nrow, ncol):
    mjm, mjd, model = terrain(nrow, ncol)
    rng = np.random.default_rng(381)
    pnt = rng.uniform([-3, -2, -.6], [3, 2, 2], (10000, 3)).astype(dtype)
    vec = rng.normal(size=(10000, 3)).astype(dtype)
    check(ray_hfield(model, 1, model.hfield_size[1], pnt, vec), hfield_reference(mjm, mjd, pnt, vec), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_hfield_rounded_cell_entry(dtype):
    mjm, mjd, model = terrain(flat=True)
    pnt = np.asarray([[.4, .3, 2], [.13333334, .3, 2], [.6666667, .3, 2], [0, .3, 2]], dtype=dtype)
    vec = np.array([0, 0, -1], dtype=dtype)
    check(ray_hfield(model, 1, model.hfield_size[1], pnt, vec), hfield_reference(mjm, mjd, pnt, vec), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_hfield_size_broadcast_and_invalid_id(dtype):
    mjm, mjd, model = terrain()
    pnt = np.asarray([.1, .2, 2], dtype=dtype)
    vec = np.asarray([[0, 0, -2], [1, 0, 0]], dtype=dtype)
    size = np.broadcast_to(model.hfield_size[1], (7, 1, 4))
    want = np.broadcast_to(hfield_reference(mjm, mjd, pnt, vec), (7, 2))
    check(ray_hfield(model, 1, size, pnt, vec), want, dtype)
    for hfield_id in (-1, model.nhfield):
        with pytest.raises(IndexError, match="hfield_id"):
            ray_hfield(model, hfield_id, size, pnt, vec)
    assert not CELL_CORNERS.flags.writeable


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_hfield_degenerate_dimensions(dtype):
    model = Model(Option(), {"nhfield": 1},
                  {"hfield_nrow": np.array([1]), "hfield_ncol": np.array([1]),
                   "hfield_adr": np.array([0]), "hfield_data": np.zeros(1)}, {}, dtype)
    pnt = np.asarray([[0, 0, 1], [0, 0, -.2], [2, 0, -.2]], dtype=dtype)
    vec = np.asarray([[0, 0, -1], [0, 0, -1], [-1, 0, 0]], dtype=dtype)
    check(ray_hfield(model, 0, [1, 1, 1, .5], pnt, vec), [1, .3, 1], dtype)
