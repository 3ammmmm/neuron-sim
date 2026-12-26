import importlib
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import ModuleType

import numpy as np
import pytest

from neuron_sim import runtime
from neuron_sim.runtime import flags, layout
from neuron_sim.types import make_data_class


@pytest.fixture
def extension(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "EXTENSION_MODULES", ())
    monkeypatch.setattr(runtime, "__path__", [str(tmp_path)])

    def add(suffix, bits=None, counts=()):
        attribute = f"layout_{suffix}"
        monkeypatch.setattr(layout, "EXTENSION_MODULES", tuple(sorted((*layout.EXTENSION_MODULES, attribute))))
        (tmp_path / f"{attribute}.py").write_text(
            f"FIELDS = ()\nFLAG_BITS = {bits or {}!r}\nCOUNTERS = {counts!r}\n"
        )
        module = ModuleType(f"neuron_sim.runtime.{attribute}")
        module.FIELDS = ()
        module.FLAG_BITS = bits or {}
        module.COUNTERS = counts
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(runtime, attribute, module, raising=False)
        importlib.invalidate_caches()

    return add


def data(values, counts):
    cls = make_data_class(("flags", "overflow_count"))
    return cls(len(values), np.float32, np.asarray(values, dtype=np.int32), np.asarray(counts, dtype=np.int32))


@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_set_and_decode(extension, nenv):
    extension("smooth", {"SMOOTH_LIMIT": 1})
    extension("collision", {"CONTACT_FULL": 8, "PAIR_FULL": 15})
    extension("solver", {"SOLVER_FULL": 23})
    extension("render", {"PIXELS_FULL": 30})
    positions = {"BAD_STATE": 0, "SMOOTH_LIMIT": 1, "CONTACT_FULL": 8,
                 "PAIR_FULL": 15, "SOLVER_FULL": 23, "PIXELS_FULL": 30}
    generator = np.random.default_rng(42)
    expected = {name: generator.integers(0, 2, nenv).astype(bool) for name in positions}
    encoded = np.zeros(nenv, dtype=np.int32)
    for name, position in positions.items():
        assert flags.bit(name) == position
        encoded |= expected[name].astype(np.int32) << position
    original = encoded.copy()
    decoded = flags.decode(encoded)
    assert decoded.keys() == expected.keys()
    for name in expected:
        assert decoded[name].shape == (nenv,)
        assert decoded[name].dtype == np.bool_
        np.testing.assert_array_equal(decoded[name], expected[name])
    np.testing.assert_array_equal(encoded, original)


@pytest.mark.parametrize("order", ["render_first", "extension_first"])
def test_set_and_decode_import_order(order):
    script = dedent('''
        import importlib
        import sys

        import numpy as np
        import pytest

        from neuron_sim import runtime
        from neuron_sim.runtime import flags

        name = "neuron_sim.runtime.layout_render"
        assert name not in sys.modules
        assert not hasattr(runtime, "layout_render")

        def registry():
            bits = {key: flags.bit(key) for key in flags.decode(np.zeros(3, dtype=np.int32))}
            values = np.zeros((3, flags.counter_count()), dtype=np.int32)
            counts = {key: flags.counter_index(key) for key in flags.counters(values)}
            return bits, counts

        before = None
        if sys.argv[1] == "render_first":
            importlib.import_module(name)
            before = registry()
        else:
            assert name not in sys.modules

        path = runtime.__path__
        modules = {key: value for key, value in sys.modules.items()
                   if key.startswith("neuron_sim.runtime.layout_")}
        attributes = {key: value for key, value in vars(runtime).items() if key.startswith("layout_")}
        result = pytest.main(["-q", "tests/runtime/test_flags.py::test_set_and_decode"])
        assert result == 0, result
        assert runtime.__path__ is path
        assert modules == {key: value for key, value in sys.modules.items()
                           if key.startswith("neuron_sim.runtime.layout_")}
        assert attributes == {key: value for key, value in vars(runtime).items() if key.startswith("layout_")}

        render = importlib.import_module(name)
        assert runtime.layout_render is render
        assert render.FLAG_BITS == {"RASTER_OVERFLOW": 24}
        assert render.COUNTERS == ["raster_overflow"]
        after = registry()
        if before is not None:
            assert after == before
        assert after[0]["RASTER_OVERFLOW"] == 24
        assert not {"SMOOTH_LIMIT", "CONTACT_FULL", "PAIR_FULL", "SOLVER_FULL", "PIXELS_FULL"} & after[0].keys()
        encoded = np.array([1 << 24, 0, 1 << 24], dtype=np.int32)
        np.testing.assert_array_equal(flags.decode(encoded)["RASTER_OVERFLOW"], [True, False, True])
        column = flags.counter_index("raster_overflow")
        values = np.arange(3 * flags.counter_count(), dtype=np.int32).reshape(3, -1)
        counts = flags.counters(values)["raster_overflow"]
        np.testing.assert_array_equal(counts, values[:, column])
        assert np.shares_memory(counts, values)
    ''')
    result = subprocess.run(
        [sys.executable, "-c", script, order],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_bit_is_independent(extension):
    extension("smooth", {f"BIT_{position}": position for position in range(1, 8)})
    extension("collision", {f"BIT_{position}": position for position in range(8, 16)})
    extension("constraint", {f"BIT_{position}": position for position in range(16, 24)})
    extension("sensor", {f"BIT_{position}": position for position in range(24, 31)})
    encoded = np.array([1 << position for position in range(31)], dtype=np.int32)
    decoded = flags.decode(encoded)
    assert len(decoded) == 31
    for position in range(31):
        name = "BAD_STATE" if position == 0 else f"BIT_{position}"
        assert flags.bit(name) == position
        np.testing.assert_array_equal(decoded[name], np.arange(31) == position)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_counter_columns_are_views(extension, dtype):
    extension("collision", {}, ("contacts_dropped", "pairs_dropped"))
    values = np.zeros((129, 3), dtype=dtype)
    decoded = flags.counters(values)
    assert tuple(decoded) == ("contacts_dropped", "pairs_dropped")
    for column, name in enumerate(decoded):
        assert decoded[name].dtype == dtype
        assert np.shares_memory(decoded[name], values)
        values[128, column] = column + 5
        assert decoded[name][128] == column + 5


@pytest.mark.parametrize("name", ["", 7])
@pytest.mark.parametrize("metadata", ["flag", "counter"])
def test_invalid_registry_name(extension, name, metadata):
    extension("collision", {name: 8} if metadata == "flag" else {},
              (name,) if metadata == "counter" else ())
    with pytest.raises(ValueError, match="nonempty strings"):
        flags.bit("BAD_STATE")


@pytest.mark.parametrize("counts", ["lost", {"contacts", "pairs"}])
def test_counter_names_require_ordered_list_or_tuple(extension, counts):
    extension("collision", counts=counts)
    with pytest.raises(ValueError, match=r"layout_collision\.COUNTERS"):
        flags.counters(np.zeros((1, 4), dtype=np.int32))


def test_discovery_and_counter_order(extension):
    extension("solver_z", {"SOLVER_FULL": 16}, ["solver_dropped", "iterations_lost"])
    assert flags.bit("SOLVER_FULL") == 16
    extension("collision_a", {"CONTACT_FULL": 8}, ["contacts_dropped"])
    assert flags.counter_index("contacts_dropped") == 0
    assert flags.counter_index("solver_dropped") == 1
    assert flags.counter_index("iterations_lost") == 2
    values = np.arange(21, dtype=np.int32).reshape(7, 3)
    decoded = flags.counters(values)
    for column, name in enumerate(("contacts_dropped", "solver_dropped", "iterations_lost")):
        assert decoded[name].shape == (7,) and decoded[name].dtype == np.int32
        np.testing.assert_array_equal(decoded[name], values[:, column])
    with pytest.raises(KeyError):
        flags.bit("missing")
    with pytest.raises(KeyError):
        flags.counter_index("missing")


@pytest.mark.parametrize("position", [-1, 0, 31, 32, 1.5, True])
def test_invalid_bit(extension, position):
    extension("collision", {"INVALID": position})
    with pytest.raises(ValueError, match="range|integer"):
        flags.bit("INVALID")


@pytest.mark.parametrize("suffix,position", [("smooth", 8), ("collision", 7), ("solver", 24), ("sensor", 23)])
def test_wrong_work_line_range(extension, suffix, position):
    extension(suffix, {"WRONG": position})
    with pytest.raises(ValueError, match="module range"):
        flags.decode(np.zeros(1, dtype=np.int32))


def test_generic_module_one_range(extension):
    extension("extra", {"ONE": 8, "TWO": 16})
    with pytest.raises(ValueError, match="module range"):
        flags.bit("ONE")


@pytest.mark.parametrize("bits,counts,message", [
    ({"BAD_STATE": 9}, (), "duplicate flag name"),
    ({"CONTACT_FULL": 9}, (), "duplicate flag name"),
    ({"OTHER": 8}, (), "duplicate flag bit"),
    ({}, ("contacts_dropped",), "duplicate counter name"),
    ({}, ("repeat", "repeat"), "duplicate counter name"),
])
def test_collisions(extension, bits, counts, message):
    extension("collision_a", {"CONTACT_FULL": 8}, ("contacts_dropped",))
    extension("collision_z", bits, counts)
    with pytest.raises(ValueError, match=message):
        flags.counters(np.zeros((1, 4), dtype=np.int32))


def test_summary_good_and_bad(extension):
    extension("collision", {"CONTACT_FULL": 8}, ("contacts_dropped",))
    good = data([0, 0, 0], [[0], [0], [0]])
    assert flags.any_bad(good) is False
    text = flags.summary(good)
    assert text.startswith("OK: 3 environments")
    assert "BAD_STATE: 0 environments" in text and "contacts_dropped: 0 total" in text
    bad = data([1, 1 | (1 << 8), 1 << 8], [[0], [3], [7]])
    original = bad.overflow_count.copy()
    assert flags.any_bad(bad) is True
    text = flags.summary(bad)
    assert text.startswith("BAD: 3 environments")
    assert "flagged: 3 environments" in text
    assert "BAD_STATE: 2 environments" in text
    assert "CONTACT_FULL: 2 environments" in text
    assert "contacts_dropped: 10 total" in text
    np.testing.assert_array_equal(bad.overflow_count, original)


def test_empty_and_unnamed(extension):
    empty = data([], np.zeros((0, 1), dtype=np.int32))
    assert not flags.any_bad(empty)
    assert flags.summary(empty).startswith("OK: 0 environments")
    assert flags.counters(empty.overflow_count) == {}
    unnamed = data([0], [[4]])
    assert flags.any_bad(unnamed)
    assert "unnamed counters: 4 total" in flags.summary(unnamed)
    assert flags.any_bad(data([1 << 20], [[0]]))


def test_large_counter_total(extension):
    extension("collision", {}, ("lost",))
    diagnostic = data([0, 0], [[2**31 - 1], [2**31 - 1]])
    assert "lost: 4294967294 total" in flags.summary(diagnostic)
    assert flags.any_bad(diagnostic)


@pytest.mark.parametrize("value", [np.zeros((2, 1), dtype=np.int32), np.zeros(2), np.zeros(2, dtype=bool)])
def test_invalid_flags_shape_or_dtype(value):
    with pytest.raises(ValueError, match="integer array"):
        flags.decode(value)


def test_counter_shape_and_capacity(extension):
    extension("collision", {}, ("first", "second"))
    with pytest.raises(ValueError, match="fewer columns"):
        flags.counters(np.zeros((7, 1), dtype=np.int32))
    with pytest.raises(ValueError, match="integer array"):
        flags.counters(np.zeros(7, dtype=np.int32))
    with pytest.raises(ValueError, match="integer array"):
        flags.counters(np.zeros((7, 2)))
    assert all(value.shape == (0,) for value in flags.counters(np.zeros((0, 2), dtype=np.int32)).values())


def test_layout_without_flag_metadata(extension, tmp_path, monkeypatch):
    (tmp_path / "layout_fields_only.py").write_text("FIELDS = ()\n")
    monkeypatch.setattr(layout, "EXTENSION_MODULES", ("layout_fields_only",))
    assert flags.bit("BAD_STATE") == 0
    assert flags.counters(np.zeros((1, 1), dtype=np.int32)) == {}
