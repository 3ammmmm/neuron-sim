"""Terrains as MuJoCo height fields: normalisation, MJCF text, model specs, orientation and the contact table."""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.errors import InvalidArgumentError
from neuron_sim.terrain import terrain_grid as tg
from neuron_sim.terrain import terrain_heights as th
from neuron_sim.terrain import terrain_hfield as hf

ROWS, COLS, SCALE = 41, 61, 0.1
POS = (0.7, -1.2, 0.35)
DEVICES = ("cpu", "simulator", "trainium")


def _asymmetric():
    """A slope rising along +X plus stairs climbing along +Y, on a grid that is not square."""
    heights = th.slope(ROWS, COLS, SCALE, grade=0.3) + th.stairs(ROWS, COLS, SCALE, step_width=0.5,
                                                                 step_height=0.08, direction="y")
    return tg.from_heights(heights - 0.25, SCALE)


def _from_mjcf(terrain, **options):
    return mujoco.MjModel.from_xml_string(hf.to_mjcf(terrain, **options))


def _from_spec(terrain, **options):
    spec = mujoco.MjSpec()
    hf.add_to_spec(spec, terrain, **options)
    return spec.compile()


BUILDERS = pytest.mark.parametrize("build", [_from_mjcf, _from_spec], ids=["mjcf", "spec"])


def test_hfield_arrays_normalisation():
    terrain = _asymmetric()
    field = hf.hfield_arrays(terrain, base=0.5)
    lo, hi = terrain.heights.min(), terrain.heights.max()
    assert (field.nrow, field.ncol) == (ROWS, COLS)
    assert field.data.dtype == np.float32 and field.data.shape == (ROWS * COLS,)
    assert field.data.min() == 0.0 and field.data.max() == 1.0
    assert field.size == pytest.approx(((COLS - 1) * SCALE / 2, (ROWS - 1) * SCALE / 2, hi - lo, 0.5))
    assert field.offset == pytest.approx(lo)
    rebuilt = field.data.reshape(ROWS, COLS).astype(np.float64) * field.size[2] + field.offset
    np.testing.assert_allclose(rebuilt, terrain.heights, rtol=0, atol=1e-6)


def test_hfield_arrays_flat_terrain():
    field = hf.hfield_arrays(np.full((5, 7), 0.25), 0.2)
    np.testing.assert_array_equal(field.data, 0.0)
    assert field.size == pytest.approx((0.6, 0.4, 1e-3, 1.0))
    assert field.offset == pytest.approx(0.25)


def test_hfield_arrays_arguments():
    terrain = _asymmetric()
    with pytest.raises(InvalidArgumentError):
        hf.hfield_arrays(np.zeros((3, 3)))
    with pytest.raises(InvalidArgumentError):
        hf.hfield_arrays(terrain, 0.1)
    with pytest.raises(InvalidArgumentError):
        hf.hfield_arrays(terrain, base=0.0)
    with pytest.raises(InvalidArgumentError):
        hf.hfield_arrays(np.zeros(4), 0.1)
    array = hf.hfield_arrays(terrain.heights, SCALE)
    np.testing.assert_array_equal(array.data, hf.hfield_arrays(terrain).data)


@BUILDERS
def test_model_holds_the_normalised_data(build):
    terrain = _asymmetric()
    field = hf.hfield_arrays(terrain, base=0.4)
    model = build(terrain, name="ground", pos=POS, base=0.4)
    assert model.nhfield == 1
    assert (model.hfield_nrow[0], model.hfield_ncol[0]) == (ROWS, COLS)
    np.testing.assert_allclose(model.hfield_size[0], field.size, rtol=1e-12)
    np.testing.assert_allclose(model.hfield_data, field.data, rtol=0, atol=1e-6)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    assert geom >= 0
    assert model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_HFIELD
    np.testing.assert_allclose(model.geom_pos[geom], (POS[0], POS[1], POS[2] + field.offset), atol=1e-12)


@BUILDERS
def test_flat_terrain_compiles(build):
    model = build(tg.generate("flat", size=(2.0, 1.0)), pos=(0, 0, 0.1))
    np.testing.assert_array_equal(model.hfield_data, 0.0)
    assert model.hfield_size[0][2] == pytest.approx(1e-3)
    assert model.geom_pos[0][2] == pytest.approx(0.1)


@BUILDERS
def test_rays_straight_down_hit_the_terrain_height(build):
    terrain = _asymmetric()
    model = build(terrain, pos=POS)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    h, xs, ys = terrain.heights, terrain.xs, terrain.ys
    start = POS[2] + h.max() + 1.0
    checked = []
    for i in (2, 12, 21, 27, 37):
        for j in (3, 30, 55):
            # Inside a planar cell the triangles of the height field and the bilinear height agree.
            assert h[i, j] + h[i + 1, j + 1] == pytest.approx(h[i, j + 1] + h[i + 1, j], abs=1e-12)
            x, y = xs[j] + 0.43 * SCALE, ys[i] + 0.71 * SCALE
            hit = np.zeros(1, dtype=np.int32)
            distance = mujoco.mj_ray(model, data, np.array([POS[0] + x, POS[1] + y, start]),
                                     np.array([0.0, 0.0, -1.0]), None, 1, -1, hit)
            assert hit[0] == 0
            assert start - distance == pytest.approx(POS[2] + terrain.height_at(x, y), abs=1e-4)
            checked.append(terrain.height_at(x, y))
    assert len(set(np.round(checked, 6))) == len(checked)


@BUILDERS
def test_friction_and_colour(build):
    terrain = _asymmetric()
    model = build(terrain, friction=0.8, rgba=(0.1, 0.2, 0.3, 1.0))
    np.testing.assert_allclose(model.geom_friction[0], (0.8, 0.005, 0.0001))
    np.testing.assert_allclose(model.geom_rgba[0], (0.1, 0.2, 0.3, 1.0), atol=1e-6)
    full = build(terrain, friction=(0.6, 0.01, 0.002))
    np.testing.assert_allclose(full.geom_friction[0], (0.6, 0.01, 0.002))


def test_to_mjcf_text():
    text = hf.to_mjcf(tg.from_heights([[0.0, 1.0], [2.0, 4.0]], 0.5), name="patch")
    assert text.startswith('<mujoco model="terrain">')
    assert '<hfield name="patch" nrow="2" ncol="2"' in text
    # last row (largest y) first: MuJoCo reads the attribute top row first and flips it into hfield_data
    assert 'elevation="0.5 1 0 0.25"' in text
    np.testing.assert_array_equal(mujoco.MjModel.from_xml_string(text).hfield_data, [0, 0.25, 0.5, 1])
    assert '<geom name="patch" type="hfield" hfield="patch" pos="0.0 0.0 0.0"' in text


def test_add_to_spec_returns_the_geom_and_leaves_the_spec_alone_on_errors():
    terrain = _asymmetric()
    spec = mujoco.MjSpec()
    geom = hf.add_to_spec(spec, terrain, name="floor")
    assert geom.name == "floor" and geom.hfieldname == "floor"
    for options in ({"rgba": (2, 0, 0, 1)}, {"pos": (0, 0)}, {"friction": -1.0}, {"name": ""}, {"base": -1.0}):
        clean = mujoco.MjSpec()
        with pytest.raises(InvalidArgumentError):
            hf.add_to_spec(clean, terrain, **options)
        assert clean.compile().nhfield == 0


def test_contact_shapes_table():
    table = hf.contact_shapes()
    assert list(table) == ["sphere", "capsule", "box", "mesh", "ellipsoid", "cylinder", "plane"]
    expected = {"chip": DEVICES, "simulator": DEVICES[:2], "reference": DEVICES[:1]}
    for shape, operator in (("sphere", "narrowphase_hfield_sphere"), ("capsule", "narrowphase_hfield_capsule"),
                            ("box", "narrowphase_hfield_convex"), ("mesh", "narrowphase_hfield_convex")):
        assert table[shape] == expected[ops.get(operator).status]
        assert "cpu" in table[shape]
    assert table["box"] == table["mesh"]
    for shape in ("ellipsoid", "cylinder", "plane"):
        assert table[shape] == ()
