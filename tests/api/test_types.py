"""Public type contracts, checked against MuJoCo 4.1.0 rather than stored outputs."""

import dataclasses
import enum
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import pytest

from neuron_sim import types

ENUMS = [
    ("DisableBit", "mjtDisableBit", "mjDSBL_"),
    ("EnableBit", "mjtEnableBit", "mjENBL_"),
    ("JointType", "mjtJoint", "mjJNT_"),
    ("IntegratorType", "mjtIntegrator", "mjINT_"),
    ("ConeType", "mjtCone", "mjCONE_"),
    ("SolverType", "mjtSolver", "mjSOL_"),
    ("TendonType", "mjtTendon", "mjTENDON_"),
    ("WrapType", "mjtWrap", "mjWRAP_"),
    ("TrnType", "mjtTrn", "mjTRN_"),
    ("DynType", "mjtDyn", "mjDYN_"),
    ("GainType", "mjtGain", "mjGAIN_"),
    ("BiasType", "mjtBias", "mjBIAS_"),
    ("CamLightType", "mjtCamLight", "mjCAMLIGHT_"),
    ("SensorType", "mjtSensor", "mjSENS_"),
    ("ObjType", "mjtObj", "mjOBJ_"),
    ("EqType", "mjtEq", "mjEQ_"),
    ("ConstraintType", "mjtConstraint", "mjCNSTR_"),
    ("GeomType", "mjtGeom", "mjGEOM_"),
]


@pytest.mark.parametrize("local_name,upstream_name,prefix", ENUMS)
def test_enum_complete_and_matches_upstream(local_name, upstream_name, prefix):
    assert mujoco.__version__ == "4.1.0"
    local = getattr(types, local_name)
    upstream = getattr(mujoco, upstream_name)
    expected = {
        name.removeprefix(prefix) if name.startswith(prefix) else name.removeprefix("mj"): int(member)
        for name, member in upstream.__members__.items()
    }
    assert set(local.__members__) == set(expected)
    for name, value in expected.items():
        assert int(local.__members__[name]) == value, (local_name, name)
    assert issubclass(local, enum.IntFlag if local_name.endswith("Bit") else enum.IntEnum)


def test_flags_combine_and_convex_type_is_not_invented():
    flags = types.DisableBit.CONTACT | types.DisableBit.GRAVITY
    assert int(flags) == int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
    assert not hasattr(types, "ConvexType")
    assert not hasattr(types, "ConvexMesh")


def test_option_fields_defaults_and_frozen():
    upstream = mujoco.MjOption()
    option = types.Option()
    names = {field.name for field in dataclasses.fields(option)}
    assert names == {name for name in dir(upstream) if not name.startswith("_")}
    for name in names:
        np.testing.assert_array_equal(getattr(option, name), getattr(upstream, name))
    with pytest.raises(dataclasses.FrozenInstanceError):
        option.timestep = 1.0
    for name in ("gravity", "wind", "magnetic", "o_solref", "o_solimp", "o_friction"):
        assert not getattr(option, name).flags.writeable
    assert dataclasses.replace(option, timestep=0.01).timestep == 0.01


@pytest.mark.parametrize("name", ["gravity", "wind", "magnetic", "o_solref", "o_solimp", "o_friction"])
def test_option_vectors_detach_input_and_validate_shape(name):
    option = types.Option()
    source = getattr(mujoco.MjOption(), name).copy()
    updated = dataclasses.replace(option, **{name: source})
    expected = source.copy()
    source[:] = 17.0
    np.testing.assert_array_equal(getattr(updated, name), expected)
    assert not getattr(updated, name).flags.writeable
    assert source.flags.writeable
    with pytest.raises(ValueError):
        dataclasses.replace(option, **{name: np.zeros((1, source.size))})


@pytest.fixture
def model_pair():
    upstream = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body pos="0 0 1"><joint type="hinge"/>
        <geom type="sphere" size="0.1" mass="1"/></body></worldbody></mujoco>
    """)
    names = [name for name in dir(upstream) if not name.startswith("_")]
    sizes = {
        name: getattr(upstream, name)
        for name in names
        if name.startswith("n") and isinstance(getattr(upstream, name), int)
    }
    arrays = {
        name: getattr(upstream, name)
        for name in names
        if isinstance(getattr(upstream, name), np.ndarray) and getattr(upstream, name).dtype.kind in "biuf"
    }
    stat = {name: getattr(upstream.stat, name) for name in dir(upstream.stat) if not name.startswith("_")}
    return types.Model(types.Option(), sizes, arrays, stat, np.float64), upstream


def test_model_fields_lookup_and_readonly(model_pair):
    model, upstream = model_pair
    assert [field.name for field in dataclasses.fields(model)] == ["opt", "sizes", "arrays", "stat", "dtype"]
    assert model.nv == upstream.nv
    np.testing.assert_array_equal(model.body_parentid, upstream.body_parentid)
    for name, array in model.arrays.items():
        assert not array.flags.writeable, name
        np.testing.assert_array_equal(array, getattr(upstream, name))
    with pytest.raises(AttributeError):
        _ = model.not_a_mujoco_field
    with pytest.raises(dataclasses.FrozenInstanceError):
        model.dtype = np.float32
    with pytest.raises(TypeError):
        model.sizes["nv"] = 10
    with pytest.raises(TypeError):
        model.arrays["body_parentid"] = np.zeros(2)
    with pytest.raises(ValueError):
        model.body_parentid[0] = 3
    with pytest.raises(TypeError):
        model.stat["extent"] = 0.0


def test_model_detaches_writable_input(model_pair):
    model, upstream = model_pair
    before = model.body_mass.copy()
    upstream.body_mass[:] = 7.0
    np.testing.assert_array_equal(model.body_mass, before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_model_snapshots_mappings_and_stat_arrays(model_pair, dtype):
    original, upstream = model_pair
    sizes = dict(original.sizes)
    arrays = dict(original.arrays)
    stat = dict(original.stat)
    center = upstream.stat.center.copy()
    stat["center"] = center
    expected_center = center.astype(dtype)
    model = types.Model(original.opt, sizes, arrays, stat, dtype)
    sizes.clear()
    arrays.clear()
    stat.clear()
    center[:] = 19.0
    assert model.nv == upstream.nv
    np.testing.assert_array_equal(model.body_parentid, upstream.body_parentid)
    np.testing.assert_array_equal(model.stat["center"], expected_center)
    assert model.stat["center"].dtype == dtype
    assert not model.stat["center"].flags.writeable


def test_model_cast_precision_integer_identity_readonly_and_cache(model_pair):
    model, _ = model_pair
    single = model.cast(np.float32)
    assert single.dtype == np.dtype(np.float32)
    assert single is model.cast("float32")
    assert model.cast("float64") is model
    for name, array in model.arrays.items():
        converted = single.arrays[name]
        assert not converted.flags.writeable
        if array.dtype.kind == "f":
            assert converted.dtype == np.float32
            np.testing.assert_array_equal(converted, array.astype(np.float32))
        else:
            assert converted is array
            assert converted.dtype == array.dtype
    for name in ("gravity", "o_solref", "o_solimp", "o_friction"):
        assert getattr(single.opt, name).dtype == np.float32
        assert not getattr(single.opt, name).flags.writeable
    assert single.stat["center"].dtype == np.float32
    assert not single.stat["center"].flags.writeable
    assert model.body_mass.dtype == np.float64
    double = single.cast(np.float64)
    assert double.body_mass.dtype == np.float64
    assert double is single.cast(np.float64)


def test_model_cache_computes_once_even_for_none_and_concurrent_calls(model_pair):
    model, _ = model_pair
    calls = []

    def build():
        calls.append(1)
        return None

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(lambda _: model.cache("tree", build), range(12))) == [None] * 12
    assert calls == [1]
    table = object()
    assert model.cache(("other", 1), lambda: table) is table
    assert model.cast(np.float32).cache("tree", lambda: table) is table


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [0, 1, 129])
def test_data_fields_environment_axis_and_valid_replace(dtype, nenv):
    state_type = types.make_data_class(["time", "qpos", "ncon", "eq_active"])
    data = state_type(
        nenv,
        dtype,
        np.zeros(nenv, dtype),
        np.zeros((nenv, 0), dtype),
        np.zeros(nenv, np.int32),
        np.zeros((nenv, 2), np.bool_),
    )
    assert isinstance(data, types.Data)
    assert [field.name for field in dataclasses.fields(data)] == [
        "nenv",
        "dtype",
        "time",
        "qpos",
        "ncon",
        "eq_active",
    ]
    assert "arrays" not in vars(data)
    assert data.dtype == np.dtype(dtype)
    replacement = np.ones((nenv, 2), dtype)
    for updated in (data.replace(qpos=replacement), dataclasses.replace(data, qpos=replacement)):
        assert updated.qpos is replacement
        assert updated.time is data.time
        assert data.qpos.shape == (nenv, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        data.nenv = 3


@pytest.mark.parametrize("method", ["construct", "replace", "dataclasses.replace"])
@pytest.mark.parametrize(
    "bad_value,error",
    [
        (np.zeros((3, 2), np.float64), ValueError),
        (np.zeros((2, 2), np.float32), TypeError),
        (np.array(0.0), ValueError),
        ([[0.0], [0.0]], TypeError),
        (np.zeros((2, 1), np.complex128), TypeError),
        (np.full((2, 1), "value"), TypeError),
    ],
)
def test_data_invalid_values_rejected_at_every_entry(method, bad_value, error):
    state_type = types.make_data_class(["qpos"])
    data = state_type(2, np.float64, np.zeros((2, 1)))
    with pytest.raises(error):
        if method == "construct":
            state_type(2, np.float64, bad_value)
        elif method == "replace":
            data.replace(qpos=bad_value)
        else:
            dataclasses.replace(data, qpos=bad_value)


def test_data_unknown_fields_metadata_and_scalar_time():
    state_type = types.make_data_class(["time"])
    data = state_type(2, np.float64, np.zeros(2))
    for replace in (data.replace, lambda **kwargs: dataclasses.replace(data, **kwargs)):
        with pytest.raises(TypeError):
            replace(unknown=np.zeros(2))
        with pytest.raises(ValueError):
            replace(nenv=3)
        with pytest.raises(TypeError):
            replace(dtype=np.float32)
        with pytest.raises(ValueError):
            replace(time=np.zeros((2, 1)))
    with pytest.raises(TypeError):
        state_type(2.0, np.float64, np.zeros(2))
    with pytest.raises(TypeError):
        state_type(True, np.float64, np.zeros(1))
    with pytest.raises(ValueError):
        state_type(-1, np.float64, np.zeros(0))


@pytest.mark.parametrize("dtype", [np.int32, np.float16, np.complex128])
def test_invalid_real_precision_rejected(model_pair, dtype):
    model, _ = model_pair
    with pytest.raises(TypeError):
        types.Data(0, dtype)
    with pytest.raises(TypeError):
        model.cast(dtype)


@pytest.mark.parametrize(
    "names", [["qpos", "qpos"], ["nenv"], ["dtype"], ["replace"], ["_impl"], ["bad-name"], [1], [None]]
)
def test_data_factory_rejects_invalid_names(names):
    with pytest.raises((TypeError, ValueError)):
        types.make_data_class(names)


def test_binding_fields_defaults_and_frozen():
    assert [field.name for field in dataclasses.fields(types.Binding)] == [
        "segment",
        "reads",
        "writes",
        "calls",
        "sensor_types",
    ]
    binding = types.Binding("acceleration", ("qfrc_smooth",), ("qacc",), ("solve_m",))
    assert binding.calls == ("solve_m",)
    assert binding.sensor_types == ()
    assert types.Binding("integrate_rk4", (), (), ("forward",)).calls == ("forward",)
    assert types.Binding("sensors", (), (), sensor_types=(types.SensorType.CLOCK,)).calls == ()
    with pytest.raises(dataclasses.FrozenInstanceError):
        binding.segment = "other"
