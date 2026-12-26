"""ns.randomize.apply_material: per-environment contact material tables installed on a Sim for the step."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import randomize
from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, NotAttachedError, OptionsError, ShapeError

TWO_GEOMS = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1" friction="1 0.005 0.0001"/>
    <body name="box" pos="0 0 0.1">
      <freejoint/>
      <geom name="box_geom" type="box" size="0.1 0.1 0.1" mass="1" friction="0.8 0.01 0.001"/>
    </body>
  </worldbody>
</mujoco>
"""

NENV = 4
TABLES = ("geom_friction", "geom_solref", "geom_solimp")


def _sim(**options):
    """A cpu Sim whose randomize switch carries material tables without drawing any of its own."""
    options = options or {"friction": (0, 0), "on_reset": False}
    return ns.Sim(TWO_GEOMS, NENV, "cpu", np.float64, options=[randomize.Options(**options)])


def _read(sim):
    return sim.solver("randomize").read(*TABLES)


def _tables(sim, env_ids=None):
    return randomize.material(sim, friction=(-0.2, 0.2), solref=[[0.0, 0.01], [0.0, 0.0]],
                              solimp=np.full((5, 2), (-0.05, 0.05)), env_ids=env_ids, seed=7)


def test_every_row_reads_back_the_tables_it_was_given():
    sim = _sim()
    tables = _tables(sim)
    assert randomize.apply_material(sim, tables) is None
    after = _read(sim)
    for name in TABLES:
        assert after[name].dtype == np.float64
        np.testing.assert_array_equal(after[name], tables[name])


def test_only_the_given_rows_and_tables_change():
    sim = _sim()
    before = _read(sim)
    tables = _tables(sim, env_ids=[1, 3])
    randomize.apply_material(sim, {"geom_friction": tables["geom_friction"]}, env_ids=[1, 3])
    after = _read(sim)
    np.testing.assert_array_equal(after["geom_friction"][[1, 3]], tables["geom_friction"])
    np.testing.assert_array_equal(after["geom_friction"][[0, 2]], before["geom_friction"][[0, 2]])
    for name in ("geom_solref", "geom_solimp"):
        np.testing.assert_array_equal(after[name], before[name])


def test_rows_follow_the_order_of_env_ids():
    sim = _sim()
    friction = np.stack([np.full((2, 3), 0.25), np.full((2, 3), 0.75)])
    randomize.apply_material(sim, {"geom_friction": friction}, env_ids=[2, 0])
    after = _read(sim)["geom_friction"]
    np.testing.assert_array_equal(after[2], friction[0])
    np.testing.assert_array_equal(after[0], friction[1])


def test_tables_are_cast_to_the_sim_dtype():
    sim = ns.Sim(TWO_GEOMS, NENV, "cpu", np.float32,
                 options=[randomize.Options(friction=(0, 0), on_reset=False)])
    friction = np.full((NENV, 2, 3), 0.3, np.float64)
    randomize.apply_material(sim, {"geom_friction": friction})
    after = _read(sim)["geom_friction"]
    assert after.dtype == np.float32
    np.testing.assert_array_equal(after, friction.astype(np.float32))


def test_the_step_keeps_the_installed_tables():
    sim = _sim()
    tables = _tables(sim)
    randomize.apply_material(sim, tables)
    sim.step()
    sim.step()
    after = _read(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name], tables[name])


def test_persist_survives_a_reset_of_those_rows():
    sim = _sim()
    tables = _tables(sim, env_ids=[0, 2])
    randomize.apply_material(sim, tables, env_ids=[0, 2])
    sim.step()
    sim.reset([0, 2])
    after = _read(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][[0, 2]], tables[name])


def test_without_persist_a_reset_restores_the_attach_values():
    sim = _sim()
    before = _read(sim)
    tables = _tables(sim)
    randomize.apply_material(sim, tables, persist=False)
    sim.reset([1])
    after = _read(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][1], before[name][1])
        np.testing.assert_array_equal(after[name][[0, 2, 3]], tables[name][[0, 2, 3]])


def test_persist_leaves_the_reset_values_of_other_rows():
    sim = _sim()
    before = _read(sim)
    randomize.apply_material(sim, _tables(sim, env_ids=[0]), env_ids=[0])
    sim.reset()
    after = _read(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name][1:], before[name][1:])


def test_a_reset_that_draws_replaces_the_installed_rows():
    sim = _sim(friction=(-0.2, 0.2), on_reset=True, seed=3)
    friction = np.full((NENV, 2, 3), 0.5)
    randomize.apply_material(sim, {"geom_friction": friction})
    sim.reset([1])
    after = _read(sim)["geom_friction"]
    assert not np.array_equal(after[1], friction[1])
    np.testing.assert_array_equal(after[[0, 2, 3]], friction[[0, 2, 3]])


def test_without_randomize_options_it_is_not_attached():
    sim = ns.Sim(TWO_GEOMS, NENV, "cpu", np.float64)
    with pytest.raises(NotAttachedError, match="randomize"):
        randomize.apply_material(sim, {"geom_friction": np.zeros((NENV, 2, 3))})


def test_options_without_a_material_range_are_refused():
    sim = _sim(mass=(0.9, 1.1))
    with pytest.raises(OptionsError, match=r"friction=\(0, 0\), on_reset=False"):
        randomize.apply_material(sim, {"geom_friction": np.zeros((NENV, 2, 3))})


@pytest.mark.parametrize("name, shape", [
    ("geom_friction", (NENV, 2, 2)),
    ("geom_friction", (2, 3)),
    ("geom_solref", (NENV, 3, 2)),
    ("geom_solimp", (NENV - 1, 2, 5)),
])
def test_a_wrong_shape_is_refused_and_nothing_is_written(name, shape):
    sim = _sim()
    before = _read(sim)
    with pytest.raises(ShapeError, match=name):
        randomize.apply_material(sim, {"geom_friction": np.full((NENV, 2, 3), 0.4), name: np.zeros(shape)})
    after = _read(sim)
    for table in TABLES:
        np.testing.assert_array_equal(after[table], before[table])


def test_the_shape_follows_env_ids():
    sim = _sim()
    with pytest.raises(ShapeError, match=r"\(2, 2, 3\)"):
        randomize.apply_material(sim, {"geom_friction": np.zeros((NENV, 2, 3))}, env_ids=[0, 1])


def test_an_unknown_table_name_is_refused_with_the_known_names():
    sim = _sim()
    with pytest.raises(InvalidArgumentError, match="geom_friction, geom_solref, geom_solimp"):
        randomize.apply_material(sim, {"friction": np.zeros((NENV, 2, 3))})


def test_bad_values_are_refused():
    sim = _sim()
    before = _read(sim)
    friction = np.full((NENV, 2, 3), 0.4)
    friction[2, 1, 0] = np.nan
    with pytest.raises(InvalidArgumentError, match="finite"):
        randomize.apply_material(sim, {"geom_friction": friction})
    with pytest.raises(InvalidArgumentError, match="numeric"):
        randomize.apply_material(sim, {"geom_friction": [["a"]]})
    with pytest.raises(InvalidArgumentError, match="at least one"):
        randomize.apply_material(sim, {})
    with pytest.raises(InvalidTypeError):
        randomize.apply_material(sim, [np.zeros((NENV, 2, 3))])
    with pytest.raises(InvalidArgumentError, match="repeat"):
        randomize.apply_material(sim, {"geom_friction": np.zeros((2, 2, 3))}, env_ids=[1, 1])
    after = _read(sim)
    for name in TABLES:
        np.testing.assert_array_equal(after[name], before[name])


def test_it_is_public():
    assert ns.randomize.apply_material is randomize.apply_material
    assert "apply_material" in randomize.__all__
