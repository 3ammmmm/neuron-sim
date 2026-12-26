import os
import pkgutil
import resource
import subprocess
import sys
from dataclasses import fields
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import mujoco as mj
import numpy as np
import pytest

from neuron_sim import runtime
from neuron_sim.assets import asset
from neuron_sim.runtime import flags, layout, loader
from neuron_sim.types import make_data_class
from tests.support import fixtures as testing

ORIENTATION = """<mujoco><worldbody><body><joint name="ball" type="ball"/><geom size=".1"/></body></worldbody>
<actuator><orientation joint="ball" input="quat"/></actuator></mujoco>"""
BASE_FIELDS = tuple("""
qpos qvel qfrc_applied qacc_warmstart act time ctrl xfrc_applied mocap_pos mocap_quat eq_active
xpos xipos subtree_com xquat xmat ximat xanchor xaxis geom_xpos geom_xmat site_xpos site_xmat
cam_xpos cam_xmat light_xpos light_xdir cinert crb cdof M qLD qLDiagInv ten_length ten_J
actuator_length actuator_moment ten_velocity actuator_velocity cvel cdof_dot qfrc_bias qfrc_spring
qfrc_damper qfrc_gravcomp qfrc_fluid qfrc_passive subtree_linvel subtree_angmom act_dot actuator_force
qfrc_actuator qfrc_smooth qacc_smooth qacc qfrc_constraint qfrc_inverse cacc cfrc_int cfrc_ext sensordata
flags overflow_count
""".split())
MODULES = ("layout_constraint", "layout_contact", "layout_render", "layout_tendon_path")
BITS = {"BAD_STATE": 0, "SOLVER_NOT_CONVERGED": 16, "SOLVER_NOT_SPD": 17, "CONTACT_OVERFLOW": 8, "RASTER_OVERFLOW": 24}
COUNTERS = {"solver_not_converged": 0, "contact_overflow": 1, "raster_overflow": 2}


@pytest.mark.parametrize("nenv", [0, 1, 7, 128, 129])
@pytest.mark.parametrize("group", [1, 4])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_small_field_rows(nenv, group, dtype):
    plane = np.arange(6, dtype=dtype).reshape(2, 3)[:, ::-1]
    raster = np.arange(nenv * 6, dtype=dtype).reshape(nenv, 2, 3)[::-1]
    raster.flags.writeable = False
    arrays = {
        "time": np.arange(nenv, dtype=dtype) + 1,
        "xpos": np.broadcast_to(plane, (nenv, 2, 3)),
        "raster_rgb": raster,
        "flags": np.broadcast_to(np.arange(nenv, dtype=np.int32)[:, None], (nenv, 2)),
        "eq_active": np.arange(nenv) % 2 == 0,
        "ctrl": np.full((nenv, 2), 3, dtype=dtype),
    }
    arrays["ctrl"].flags.writeable = False
    data = make_data_class(arrays)(nenv, dtype, **arrays)
    padded, valid = layout.pad(data, group)
    expected_indices = list(range(nenv))
    if nenv:
        expected_indices += [0] * ((-nenv) % (128 * group))
    assert padded.nenv == len(expected_indices)
    assert padded.dtype == np.dtype(dtype)
    assert valid.dtype == np.bool_ and valid.shape == (len(expected_indices),)
    assert valid.tolist() == [True] * nenv + [False] * (len(expected_indices) - nenv)
    restored = layout.unpad(padded, nenv)
    assert restored.nenv == nenv and restored.dtype == data.dtype
    for name, original in arrays.items():
        actual = getattr(padded, name)
        assert actual.shape == (len(expected_indices), *original.shape[1:])
        assert actual.dtype == original.dtype
        for env, source in enumerate(expected_indices):
            np.testing.assert_array_equal(actual[env], original[source])
        np.testing.assert_array_equal(getattr(restored, name), original)
        if nenv and name == "xpos":
            assert actual.strides[0] == 0 and not actual.flags.writeable
            assert np.shares_memory(actual, original)
            assert np.shares_memory(actual, plane)
        elif nenv == 1 and name == "flags":
            assert actual.strides[0] == 0 and not actual.flags.writeable
            assert np.shares_memory(actual, original)
        elif nenv:
            assert actual.flags.writeable
            assert not np.shares_memory(actual, original)


def test_writable_environment_broadcast_is_copied():
    plane = np.arange(6, dtype=np.float32).reshape(2, 3)
    original = np.broadcast_to(plane, (7, 2, 3))
    original.flags.writeable = True
    data = make_data_class(("xpos",))(7, np.float32, original)
    padded, valid = layout.pad(data, 1)
    assert padded.xpos.dtype == original.dtype and padded.xpos.shape == (128, 2, 3)
    assert valid.tolist() == [True] * 7 + [False] * 121
    for env in range(128):
        np.testing.assert_array_equal(padded.xpos[env], plane)
    assert not np.shares_memory(padded.xpos, original)
    padded.xpos[-1] = -5
    np.testing.assert_array_equal(original[0], plane)
    np.testing.assert_array_equal(padded.xpos[0], plane)


def _sensor_pad(nenv):
    model = loader.put_model(testing.model("sensor"))
    virtual = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (virtual + 3 * 1024**3, hard))
    data = loader.make_data(model, nenv, np.float32)
    padded, valid = layout.pad(data, 1)
    count = 128 if nenv <= 128 else 256
    assert data.nenv == nenv and padded.nenv == count
    assert data.dtype == padded.dtype == np.dtype(np.float32)
    assert valid.dtype == np.bool_ and valid.shape == (count,)
    assert valid.tolist() == [True] * nenv + [False] * (count - nenv)
    for name, channels, dtype, initial in (
        ("raster_rgb", (3,), np.float32, 0),
        ("raster_normal", (3,), np.float32, 0),
        ("raster_geomid", (), np.int32, -1),
        ("raster_depth", (), np.float32, -1),
    ):
        original, actual = getattr(data, name), getattr(padded, name)
        assert original.shape == (nenv, 1, 1200, 1920, *channels)
        assert actual.shape == (count, 1, 1200, 1920, *channels)
        assert original.dtype == actual.dtype == np.dtype(dtype)
        lazy = name in ("raster_rgb", "raster_normal") or nenv > 1
        if lazy:
            assert not original.flags.writeable and original.strides == (0,) * original.ndim
            assert not actual.flags.writeable and actual.strides == (0,) * actual.ndim
            assert np.shares_memory(actual, original)
            assert actual.base is original.base
            assert original.base.size == 1 and original.base.dtype == np.dtype(dtype)
        else:
            assert original.flags.writeable and actual.flags.writeable
            assert not np.shares_memory(actual, original)
        for field in (original, actual):
            for row in field:
                values = row.flat[0] if lazy else row
                assert np.all(values == initial), name


@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_sensor_original_resolution(nenv):
    subprocess.run([sys.executable, "-c",
                    f"from tests.runtime.test_layout import _sensor_pad; _sensor_pad({nenv})"], check=True)


@pytest.fixture(params=[False, True], ids=["base", "resident"])
def resident_extension(request, tmp_path, monkeypatch):
    if not request.param:
        return ()
    name = "layout_resident_contract"
    (tmp_path / f"{name}.py").write_text("")
    module = ModuleType(f"{runtime.__name__}.{name}")
    module.FIELDS = (
        layout.FieldSpec("resident_velocity", (lambda model: model.nv,), "real", "vel",
                         lambda mjm, source, model: source.qvel + 2, lambda model, array: array + 5),
        layout.FieldSpec("resident_default", (2, 3), "real", "state", "resident_default", zero=-3.25),
        layout.FieldSpec("resident_time", (), "real", "state", "time"),
    )
    monkeypatch.setattr(layout, "EXTENSION_MODULES", tuple(sorted((*layout.EXTENSION_MODULES, name))))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    names = tuple(spec.name for spec in module.FIELDS)
    discovered = layout.table(None)
    for spec in module.FIELDS:
        assert discovered[spec.name] is spec
    return names


def resident_values(sources, dtype):
    return {
        "resident_velocity": np.stack([source.qvel + 2 for source in sources]).astype(dtype),
        "resident_default": np.full((len(sources), 2, 3), -3.25, dtype=dtype),
        "resident_time": np.array([source.time for source in sources], dtype=dtype),
    }


def assert_resident_exchange(names, sources, data, result, expected):
    for name in names:
        value = expected[name]
        assert all(not hasattr(source, name) for source in sources)
        np.testing.assert_array_equal(getattr(data, name), value, strict=True)
        exported = value + 5 if name == "resident_velocity" else value
        np.testing.assert_array_equal(result[name], exported, strict=True)
        result[name][...] = 17
        np.testing.assert_array_equal(getattr(data, name), value, strict=True)


def forward(model):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return data


def read(spec, model, data):
    return np.asarray(getattr(data, spec.put) if isinstance(spec.put, str) else spec.put(model, data, model))


def test_output_axis_is_not_control_axis():
    model = mj.MjModel.from_xml_string(ORIENTATION)
    data = mj.MjData(model)
    data.ctrl[:] = [.5, .5, .5, .5]
    data.qvel[:] = [1, 2, 3]
    mj.mj_forward(model, data)
    assert (model.nu, model.nout, model.nv) == (4, 3, 3)
    specs = layout.table(model)
    for name, size in [("ctrl", 4), ("actuator_length", 3), ("actuator_velocity", 3), ("actuator_force", 3)]:
        assert layout.tile_shape(specs[name], model, 2) == (128, 2, size)
        value = read(specs[name], model, data)
        assert value.shape == (size,)
        np.testing.assert_array_equal(value, getattr(data, name))
    spec = specs["actuator_moment"]
    assert layout.tile_shape(spec, model, 1) == (128, 1, 3, 3)
    expected = np.zeros((3, 3))
    mj.mju_sparse2dense(expected, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)
    actual = read(spec, model, data)
    assert actual.shape == (3, 3)
    for row in range(3):
        np.testing.assert_array_equal(actual[row], expected[row])


@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_model_fields(name, resident_extension):
    model = mj.MjModel.from_xml_path(str(asset(f"{name}/{name}.xml")))
    data = forward(model)
    specs = layout.table(model)
    assert set(BASE_FIELDS) <= specs.keys()
    for field in BASE_FIELDS:
        spec = specs[field]
        actual = read(spec, model, data)
        if spec.name in ("ten_J", "actuator_moment"):
            tendon = spec.name == "ten_J"
            shape = (model.ntendon if tendon else model.nout, model.nv)
            expected = np.zeros(shape)
            owner, prefix = (model, "ten_J") if tendon else (data, "moment")
            mj.mju_sparse2dense(expected, getattr(data, field), getattr(owner, prefix + "_rownnz"),
                                getattr(owner, prefix + "_rowadr"), getattr(owner, prefix + "_colind"))
            np.testing.assert_array_equal(actual, expected)
        elif spec.name in ("flags", "overflow_count"):
            width = max(1, sum(len(getattr(module, "COUNTERS", ())) for module in layout.extensions()))
            shape = () if spec.name == "flags" else (width,)
            assert actual.dtype == np.int32
            np.testing.assert_array_equal(actual, 0)
        else:
            upstream = np.asarray(getattr(data, spec.name))
            shape = (upstream.shape[0], 3, 3) if spec.name.endswith("mat") else upstream.shape
            np.testing.assert_array_equal(actual, upstream.reshape(shape))
        assert actual.shape == shape
        assert layout.tile_shape(spec, model, 4) == (128, 4, *shape)
        assert layout.bytes_per_partition(spec, model, 4) == 16 * actual.size
    assert read(specs["qLD"], model, data).shape == (model.nC,)
    mass = read(specs["M"], model, data)
    assert mass.shape == (model.nC,)
    expected = np.empty((model.nv, model.nv))
    mj.mj_fullM(model, data, expected)
    np.testing.assert_array_equal(specs["M"].get(model, mass), expected)
    extension_expected = resident_values([data], np.float64)
    loaded_model = loader.put_model(model)
    loaded = loader.put_data(model, [data], loaded_model)
    assert_resident_exchange(resident_extension, [data], loaded, loader.get_data(loaded_model, loaded),
                             extension_expected)


def test_tendon_sparse_rows():
    model = mj.MjModel.from_xml_path(str(asset("tendon/fixed.xml")))
    data = forward(model)
    expected = np.zeros((model.ntendon, model.nv))
    mj.mju_sparse2dense(expected, data.ten_J, model.ten_J_rownnz, model.ten_J_rowadr, model.ten_J_colind)
    assert np.any(expected)
    np.testing.assert_array_equal(read(layout.table(model)["ten_J"], model, data), expected)


@pytest.mark.parametrize("nenv", [0, 1, 7, 128, 129])
@pytest.mark.parametrize("group", [1, 4])
def test_pad_roundtrip(nenv, group):
    cls = make_data_class(("time", "flags", "xpos"))
    data = cls(nenv, np.float32, np.arange(1, nenv + 1, dtype=np.float32), np.arange(nenv, dtype=np.int32) + 7,
               np.arange(nenv * 6, dtype=np.float32).reshape(nenv, 2, 3) + 10)
    padded, valid = layout.pad(data, group)
    block = 128 * group
    count = ((nenv + block - 1) // block) * block
    assert padded.nenv == count and valid.dtype == np.bool_
    np.testing.assert_array_equal(valid, np.arange(count) < nenv)
    restored = layout.unpad(padded, nenv)
    assert restored.nenv == nenv
    for name in ("time", "flags", "xpos"):
        original = getattr(data, name)
        array = getattr(padded, name)
        assert array.dtype == original.dtype
        np.testing.assert_array_equal(getattr(restored, name), original)
        np.testing.assert_array_equal(array[nenv:], np.repeat(original[:1], count - nenv, axis=0))


@pytest.mark.parametrize("duplicate", ["time", "extra_a"])
def test_extension_discovery(tmp_path, monkeypatch, resident_extension, duplicate):
    base = layout.data_class()
    baseline = tuple(layout.table(None))
    monkeypatch.setattr(runtime, "__path__", [*runtime.__path__, str(tmp_path)])
    for suffix in ("z", "a", "duplicate"):
        monkeypatch.setattr(layout, "EXTENSION_MODULES", tuple(sorted((*layout.EXTENSION_MODULES, f"layout_{suffix}"))))
        monkeypatch.delitem(sys.modules, f"{runtime.__name__}.layout_{suffix}", raising=False)
        name = f"extra_{suffix}" if suffix != "duplicate" else duplicate
        (tmp_path / f"layout_{suffix}.py").write_text(
            "from neuron_sim.runtime.layout import FieldSpec\n"
            f"FIELDS = (FieldSpec('{name}', (), 'real', 'pos', '{name}'),)\n"
        )
        if suffix == "a":
            extended = layout.data_class()
            assert extended is not base and extended is layout.data_class()
            names = tuple(layout.table(None))
            assert tuple(name for name in names if name in baseline) == baseline
            ordered = ("extra_a", *resident_extension, "extra_z")
            assert tuple(name for name in names if name in ordered) == ordered
            assert tuple(field.name for field in fields(extended))[2:] == names
            extension_names = [spec.name for module in layout.extensions() for spec in module.FIELDS]
            assert names == (*BASE_FIELDS, *extension_names)
    with pytest.raises(ValueError, match=f"duplicate layout field: {duplicate}"):
        layout.table(None)


def test_discovery_does_not_evaluate_dimensions(tmp_path, monkeypatch, resident_extension):
    def dimension(model):
        pytest.fail("discovery must not evaluate dimensions")

    spec = layout.FieldSpec("deferred", (dimension,), "real", "pos", "deferred")
    name = "layout_deferred_contract"
    (tmp_path / f"{name}.py").write_text("")
    module = ModuleType(f"{runtime.__name__}.{name}")
    module.FIELDS = (spec,)
    monkeypatch.setattr(layout, "EXTENSION_MODULES", tuple(sorted((*layout.EXTENSION_MODULES, name))))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert layout.table(None)["deferred"] is spec
    assert "deferred" in {field.name for field in fields(layout.data_class())}


def test_mixed_dimensions_follow_current_model():
    spec = layout.FieldSpec("mixed", (2, "nv", lambda model: np.int64(model.ngeom * 3)),
                            "real", "pos", "mixed")
    first = SimpleNamespace(nv=4, ngeom=2)
    second = SimpleNamespace(nv=1, ngeom=3)
    for model, shape, size in [(first, (128, 4, 2, 4, 6), 768), (second, (128, 4, 2, 1, 9), 288),
                               (first, (128, 4, 2, 4, 6), 768)]:
        assert layout.tile_shape(spec, model, 4) == shape
        assert layout.bytes_per_partition(spec, model, 4) == size


@pytest.mark.parametrize("dimension", [0, np.int32(0), lambda model: 0])
def test_zero_dimensions(dimension):
    spec = layout.FieldSpec("empty", (dimension, 3), "real", "pos", "empty")
    assert layout.tile_shape(spec, None, 2) == (128, 2, 0, 3)
    assert layout.bytes_per_partition(spec, None, 2) == 0


@pytest.mark.parametrize("value, error", [(-1, ValueError), (True, ValueError), (1.5, TypeError)])
def test_callable_dimension_requires_nonnegative_integer(value, error):
    spec = layout.FieldSpec("invalid", (lambda model: value,), "real", "pos", "invalid")
    with pytest.raises(error):
        layout.tile_shape(spec, None, 1)


def test_manifest_matches_files():
    names = tuple(sorted(path.stem for path in Path(layout.__file__).parent.glob("layout_*.py")))
    assert layout.EXTENSION_MODULES == names == MODULES


def test_extension_modules_are_reused():
    first = layout.extensions()
    second = layout.extensions()
    assert isinstance(first, tuple) and second is not first
    assert tuple(module.__name__ for module in first) == tuple(f"neuron_sim.runtime.{name}" for name in MODULES)
    assert first == second
    assert all(module is sys.modules[module.__name__] for module in first)


def test_field_order_and_class_cache():
    table = layout.table(None)
    specs = (*layout.FIELDS, *(spec for module in layout.extensions() for spec in module.FIELDS))
    assert tuple(table) == tuple(spec.name for spec in specs)
    assert all(table[spec.name] is spec for spec in specs)
    assert {"efc_type", "contact_geom", "raster_rgb", "wrap_xpos"} <= table.keys()
    cls = layout.data_class()
    assert cls is layout.data_class()
    assert tuple(field.name for field in fields(cls))[2:] == tuple(table)


def test_registry_is_rebuilt():
    bits, counters = flags._registry()
    assert (bits, counters) == (BITS, COUNTERS)
    bits.clear()
    counters.clear()
    assert flags._registry() == (BITS, COUNTERS)


def test_both_entries_follow_manifest(monkeypatch):
    monkeypatch.setattr(layout, "EXTENSION_MODULES", ("layout_render",))
    assert tuple(module.__name__ for module in layout.extensions()) == ("neuron_sim.runtime.layout_render",)
    assert flags._registry() == ({"BAD_STATE": 0, "RASTER_OVERFLOW": 24}, {"raster_overflow": 0})


def test_duplicate_registration(monkeypatch):
    monkeypatch.setattr(layout, "EXTENSION_MODULES", (*MODULES, "layout_render"))
    with pytest.raises(ValueError, match="duplicate layout field: ray_pnt"):
        layout.table(None)
    with pytest.raises(ValueError, match="duplicate flag name: RASTER_OVERFLOW"):
        flags._registry()


@pytest.mark.parametrize("entry", ["layout", "flags"])
def test_first_discovery_without_directory_scan(monkeypatch, entry):
    def forbidden(*args, **kwargs):
        pytest.fail("directory enumeration during extension discovery")

    with patch.dict(sys.modules), patch.dict(vars(runtime)), monkeypatch.context() as guard:
        for name in ("layout", "flags", *MODULES):
            sys.modules.pop(f"neuron_sim.runtime.{name}", None)
            vars(runtime).pop(name, None)
        guard.setattr(pkgutil, "iter_modules", forbidden)
        guard.setattr(os, "listdir", forbidden)
        guard.setattr(os, "scandir", forbidden)
        module = import_module(f"neuron_sim.runtime.{entry}")
        names = tuple(f"neuron_sim.runtime.{name}" for name in MODULES)
        if entry == "layout":
            assert tuple(extension.__name__ for extension in module.extensions()) == names
        else:
            assert module._registry() == (BITS, COUNTERS)
        assert all(name in sys.modules for name in names)
