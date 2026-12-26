"""The contact-pair device table: its keys, its routing and its agreement with the height-field table."""

from itertools import combinations_with_replacement

import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.contact import solver
from neuron_sim.errors import InvalidArgumentError
from neuron_sim.runtime.layout_contact import PAIR_SHAPES, pair_family
from neuron_sim.types import GeomType

DEVICES = ("cpu", "simulator", "trainium")
EXPECTED = {"chip": DEVICES, "simulator": DEVICES[:2], "reference": DEVICES[:1]}


def _devices(operator):
    return EXPECTED[ops.get(operator).status]


def test_keys_are_every_pair_in_engine_order():
    table = solver.pair_devices()
    assert len(table) == 36
    assert list(table) == list(combinations_with_replacement(PAIR_SHAPES, 2))
    for first, second in table:
        assert first in PAIR_SHAPES and second in PAIR_SHAPES
        assert GeomType[first.upper()] <= GeomType[second.upper()]


def test_values_are_device_tuples_with_cpu_first():
    for pair, devices in solver.pair_devices().items():
        assert devices in ((), *EXPECTED.values()), pair


def test_plane_never_touches_plane_or_height_field():
    table = solver.pair_devices()
    assert table["plane", "plane"] == ()
    assert table["plane", "hfield"] == ()


def test_sphere_sphere_follows_its_operator():
    assert solver.pair_devices()["sphere", "sphere"] == _devices("narrowphase_sphere_sphere")


def test_box_and_mesh_routing():
    table = solver.pair_devices()
    assert table["box", "box"] == _devices("narrowphase_box_box")
    assert table["box", "mesh"] == _devices("narrowphase_convex_convex")
    assert table["mesh", "mesh"] == _devices("narrowphase_convex_convex")
    assert table["sphere", "box"] == table["sphere", "mesh"] == _devices("narrowphase_sphere_convex")
    assert table["plane", "box"] == _devices("narrowphase_plane_convex")


def test_pairs_without_a_routine_are_empty():
    table = solver.pair_devices()
    for pair in (("hfield", "hfield"), ("ellipsoid", "box"), ("cylinder", "mesh")):
        assert table[pair] == ()


def test_every_listed_pair_names_a_narrowphase_operator():
    for (first, second), devices in solver.pair_devices().items():
        family = pair_family(first, second)
        assert (family is None) == (devices == ()), (first, second)
        if family is not None:
            assert devices == _devices("narrowphase_" + family)


def test_height_field_rows_match_terrain_table():
    table = solver.pair_devices()
    terrain = ns.terrain.contact_shapes()
    for shape in ("sphere", "capsule", "box", "mesh", "ellipsoid", "cylinder"):
        assert table["hfield", shape] == terrain[shape], shape
    assert table["plane", "hfield"] == terrain["plane"]


def test_pair_family_ignores_argument_order():
    for first, second in combinations_with_replacement(PAIR_SHAPES, 2):
        assert pair_family(first, second) == pair_family(second, first)
    assert pair_family("box", "sphere") == "sphere_convex"
    assert pair_family("box", "box") == "box_box"
    assert pair_family("hfield", "plane") is None
    assert pair_family("sphere", "sdf") is None


def test_pair_family_refuses_unknown_shapes():
    with pytest.raises(InvalidArgumentError):
        pair_family("sphere", "torus")
    with pytest.raises(InvalidArgumentError):
        pair_family(2, "sphere")


def test_public_name():
    assert "pair_devices" in ns.contact.__all__
    assert ns.contact.pair_devices is solver.pair_devices


def test_one_status_table_for_contact_and_terrain():
    from neuron_sim.ops.operator import STATUS_DEVICES, STATUSES
    from neuron_sim.terrain import terrain_hfield

    assert set(STATUS_DEVICES) == set(STATUSES)
    assert {status: STATUS_DEVICES[status] for status in EXPECTED} == EXPECTED
    assert solver.STATUS_DEVICES is terrain_hfield.STATUS_DEVICES is STATUS_DEVICES
