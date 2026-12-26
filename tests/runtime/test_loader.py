import json
import os
import resource
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from textwrap import dedent
from types import ModuleType

import mujoco
import mujoco as mj
import numpy as np
import pytest

from neuron_sim import runtime
from neuron_sim.assets import MODELS_DIR
from neuron_sim.runtime import launcher, layout, loader
from neuron_sim.types import EnableBit, IntegratorType, Model, Option
from tests.runtime.test_layout import BASE_FIELDS, assert_resident_exchange, resident_values
from tests.runtime.test_layout import resident_extension as resident_extension
from tests.support import fixtures as testing

MODELS = MODELS_DIR
INDEX = json.loads((MODELS / "index.json").read_text())
PUBLIC_XML = [path for paths in INDEX["models"].values() for path in paths] + list(INDEX["props"].values())
ORIENTATION = """<mujoco><worldbody><body><joint name="b" type="ball"/><geom size=".1"/></body></worldbody>
<actuator><orientation joint="b" input="quat"/></actuator></mujoco>"""


@pytest.mark.parametrize("path", PUBLIC_XML)
def test_model_snapshot(path):
    source = testing.model(MODELS / path)
    model = loader.put_model(source)
    for name in dir(source):
        if name.startswith("_"):
            continue
        value = getattr(source, name)
        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            expected = value.astype(np.float64) if value.dtype.kind == "f" else value
            np.testing.assert_array_equal(model.arrays[name], expected, strict=True, err_msg=name)
            assert not model.arrays[name].flags.writeable
        elif name.startswith("n") and isinstance(value, int):
            assert model.sizes[name] == value
    for field in fields(Option):
        np.testing.assert_equal(getattr(model.opt, field.name), getattr(source.opt, field.name))
    for name in ("center", "meaninertia", "meanmass", "meansize", "extent"):
        np.testing.assert_equal(model.stat[name], getattr(source.stat, name))
    assert not model.opt.gravity.flags.writeable and not model.stat["center"].flags.writeable
    before = source.body_pos.copy()
    source.body_pos[:] += 1
    np.testing.assert_array_equal(model.body_pos, before)
    assert model.cast(np.float32).body_pos.dtype == np.float32


def source_value(name, mjm, source, dtype):
    if name == "M":
        value = np.zeros((mjm.nv, mjm.nv))
        mj.mj_fullM(mjm, source, value)
    elif name in ("ten_J", "actuator_moment"):
        tendon = name == "ten_J"
        owner, prefix = (mjm, "ten_J") if tendon else (source, "moment")
        value = np.zeros((mjm.ntendon if tendon else mjm.nout, mjm.nv))
        if value.size:
            mj.mju_sparse2dense(value, getattr(source, name), getattr(owner, prefix + "_rownnz"),
                                getattr(owner, prefix + "_rowadr"), getattr(owner, prefix + "_colind"))
    elif name in ("flags", "overflow_count"):
        width = max(1, sum(len(getattr(module, "COUNTERS", ())) for module in layout.extensions()))
        return np.zeros(() if name == "flags" else (width,), dtype=np.int32)
    elif name == "eq_active":
        return source.eq_active.astype(bool)
    else:
        value = np.asarray(getattr(source, name))
        if name.endswith("mat"):
            value = value.reshape(value.shape[0], 3, 3)
    return value.astype(dtype)


@pytest.mark.parametrize("name", ["pendula", "humanoid", "sensor", "constraints", "orientation"])
@pytest.mark.parametrize("nenv", [1, 5])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exact_exchange(name, nenv, dtype, resident_extension):
    mjm = mj.MjModel.from_xml_string(ORIENTATION) if name == "orientation" else testing.model(name)
    if name == "orientation":
        assert (mjm.nu, mjm.nout) == (4, 3)
    sources = testing.staged(mjm, testing.states(mjm, nenv, seed=42), mj.mj_forward, mj.mj_rnePostConstraint,
                             mj.mj_subtreeVel)
    expected = {field: np.stack([source_value(field, mjm, source, dtype) for source in sources])
                for field in BASE_FIELDS}
    extension_expected = resident_values(sources, dtype)
    packed = np.stack([source.M for source in sources]).astype(dtype)
    if name == "orientation":
        with pytest.raises(NotImplementedError, match="SO3"):
            loader.put_model(mjm)
        model = loader._snapshot_model(mjm)
    else:
        model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, dtype)
    result = loader.get_data(model, data)
    if name == "orientation":
        assert data.ctrl.shape == result["ctrl"].shape == (nenv, 4)
        for field in ("actuator_length", "actuator_velocity", "actuator_force"):
            assert getattr(data, field).shape == result[field].shape == (nenv, 3)
        assert data.actuator_moment.shape == result["actuator_moment"].shape == (nenv, 3, mjm.nv)
    assert set(BASE_FIELDS) <= result.keys()
    assert set(BASE_FIELDS) <= {field.name for field in fields(data)}
    assert result.keys() == layout.table(mjm).keys()
    assert data.nenv == nenv and data.dtype == np.dtype(dtype)
    for field, values in expected.items():
        np.testing.assert_array_equal(getattr(data, field), packed if field == "M" else values,
                                      strict=True, err_msg=field)
        np.testing.assert_array_equal(result[field], values, strict=True, err_msg=field)
    assert_resident_exchange(resident_extension, sources, data, result, extension_expected)


@pytest.mark.parametrize("width", [0, 1, 5])
def test_explicit_counter_width(width):
    mjm = mj.MjModel.from_xml_string("<mujoco/>")
    model = loader.put_model(mjm)
    model = replace(model, sizes={**model.sizes, "noverflow": width})
    spec = layout.table(model)["overflow_count"]
    assert layout.tile_shape(spec, model, 1) == (128, 1, width)
    data = loader.put_data(mjm, [mj.MjData(mjm)], model)
    np.testing.assert_array_equal(data.overflow_count, np.zeros((1, width), dtype=np.int32), strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ctrl_range_endpoints(dtype):
    mjm = testing.model("humanoid")
    channel = np.flatnonzero(mjm.actuator_ctrllimited)[0]
    lo, hi = mjm.actuator_ctrlrange[channel]
    assert lo < hi
    sources = testing.states(mjm, 2, seed=17)
    sources[0].ctrl[channel], sources[1].ctrl[channel] = lo, hi
    expected = np.stack([source.ctrl for source in sources]).astype(dtype)
    assert expected.shape == (2, mjm.nu)
    np.testing.assert_array_equal(expected[:, channel], np.array([lo, hi], dtype=dtype), strict=True)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, dtype)
    np.testing.assert_array_equal(data.ctrl, expected, strict=True)
    np.testing.assert_array_equal(loader.get_data(model, data)["ctrl"], expected, strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_defaults_and_extension(monkeypatch, dtype):
    shape, nenv, fill = (2, 3), 5, -3.25
    spec = layout.FieldSpec("extra_slot", shape, "real", "state", "extra_slot", zero=fill)
    monkeypatch.setattr(layout, "FIELDS", (*layout.FIELDS, spec))
    mjm = testing.model("pendula")
    sources = testing.states(mjm, nenv)
    assert all(not hasattr(source, "extra_slot") for source in sources)
    expected = np.full((nenv, *shape), fill, dtype=dtype)
    model = loader.put_model(mjm)
    fresh = loader.make_data(model, nenv, dtype)
    np.testing.assert_array_equal(fresh.extra_slot, expected, strict=True)
    loaded = loader.put_data(mjm, sources, model, dtype)
    np.testing.assert_array_equal(loaded.extra_slot, expected, strict=True)
    np.testing.assert_array_equal(loader.get_data(model, loaded)["extra_slot"], expected, strict=True)


@pytest.fixture
def extension(tmp_path, monkeypatch):
    name = "layout_collision_contract"
    (tmp_path / f"{name}.py").write_text("")
    module = ModuleType(f"{runtime.__name__}.{name}")
    module.FIELDS = ()
    monkeypatch.setattr(layout, "EXTENSION_MODULES", tuple(sorted((*layout.EXTENSION_MODULES, name))))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def camera_model(ngeom, width, height):
    geoms = ''.join(f'<geom name="geom_{number}" size=".1" pos="{number} 0 0"/>'
                    for number in range(ngeom))
    return mj.MjModel.from_xml_string(
        f'<mujoco><worldbody>{geoms}<camera name="camera" resolution="{width} {height}"/>'
        '</worldbody></mujoco>')


@pytest.fixture
def derived_extension(extension):
    def slots(model):
        return model.ngeom * (model.ngeom - 1) // 2 * 3

    def read_slots(mjm, mjd, model):
        return np.arange(slots(model) * 2).reshape(-1, 2) + mjd.time

    def read_image(mjm, mjd, model):
        return mjd.time + 2

    extension.FIELDS = (
        layout.FieldSpec("derived_slots", (slots, 2), "real", "pos", read_slots,
                         lambda model, array: array.swapaxes(-1, -2), zero=-3.25),
        layout.FieldSpec("derived_image", ("ncam", lambda model: model.cam_resolution[0, 1],
                                           lambda model: model.cam_resolution[0, 0], 3),
                         "real", "pos", read_image, lambda model, array: array[..., 0], zero=-7),
    )
    return extension


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_derived_allocation_is_model_specific(derived_extension, dtype):
    first = loader.put_model(camera_model(2, 50, 30))
    second = loader.put_model(camera_model(3, 12, 7))
    for model, slot_count, height, width in [(first, 3, 30, 50), (second, 9, 7, 12), (first, 3, 30, 50)]:
        assert model.npair == 0
        model = model.cast(dtype)
        data = loader.make_data(model, 5, dtype)
        np.testing.assert_array_equal(data.derived_slots, np.full((5, slot_count, 2), -3.25, dtype=dtype),
                                      strict=True)
        np.testing.assert_array_equal(data.derived_image, np.full((5, 1, height, width, 3), -7, dtype=dtype),
                                      strict=True)
        specs = layout.table(model)
        assert layout.tile_shape(specs["derived_slots"], model, 4) == (128, 4, slot_count, 2)
        assert layout.bytes_per_partition(specs["derived_slots"], model, 4) == 16 * slot_count * 2
        assert layout.tile_shape(specs["derived_image"], model, 4) == (128, 4, 1, height, width, 3)
        assert layout.bytes_per_partition(specs["derived_image"], model, 4) == 16 * height * width * 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ngeom, width, height, slot_count", [(2, 50, 30, 3), (3, 12, 7, 9)])
def test_declared_extension_exchange(derived_extension, dtype, ngeom, width, height, slot_count):
    mjm = camera_model(ngeom, width, height)
    sources = [mj.MjData(mjm) for _ in range(5)]
    for number, source in enumerate(sources):
        source.time = number / 4
        assert not hasattr(source, "derived_slots") and not hasattr(source, "derived_image")
    slots = np.stack([np.arange(slot_count * 2).reshape(slot_count, 2) + number / 4
                      for number in range(5)]).astype(dtype)
    images = np.stack([np.full((1, height, width, 3), number / 4 + 2) for number in range(5)]).astype(dtype)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    np.testing.assert_array_equal(data.derived_slots, slots, strict=True)
    np.testing.assert_array_equal(data.derived_image, images, strict=True)
    result = loader.get_data(model, data)
    np.testing.assert_array_equal(result["derived_slots"], slots.transpose(0, 2, 1), strict=True)
    np.testing.assert_array_equal(result["derived_image"], images[..., 0], strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_extension_batch(derived_extension, dtype):
    mjm = camera_model(2, 50, 30)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [], model, dtype)
    assert data.derived_slots.shape == (0, 3, 2) and data.derived_slots.dtype == dtype
    assert data.derived_image.shape == (0, 1, 30, 50, 3) and data.derived_image.dtype == dtype
    result = loader.get_data(model, data)
    assert result["derived_slots"].shape == (0, 2, 3)
    assert result["derived_image"].shape == (0, 1, 30, 50)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_complete_name_table_survives_cast(dtype):
    models = []
    for name in ("slots_alpha", "slots_bravo"):
        source = mj.MjModel.from_xml_string(
            f'<mujoco><custom><numeric name="{name}" data="2 3"/></custom>'
            '<worldbody><geom name="named_geom" size=".1"/></worldbody></mujoco>')
        model = loader.put_model(source).cast(dtype)
        assert model.names.dtype == np.uint8 and model.names.shape == (source.nnames,)
        assert not model.names.flags.writeable
        assert model.names.tobytes() == source.names
        for address, expected in [(model.name_numericadr[0], name), (model.name_geomadr[0], "named_geom")]:
            assert model.names[int(address):].tobytes().split(b'\0', 1)[0].decode() == expected
        with pytest.raises(ValueError):
            model.names[0] = 1
        models.append(model)
    np.testing.assert_array_equal(models[0].numeric_data, models[1].numeric_data, strict=True)
    np.testing.assert_array_equal(models[0].name_numericadr, models[1].name_numericadr, strict=True)
    assert models[0].names.tobytes() != models[1].names.tobytes()


def test_extension_support_check_receives_ready_model(extension):
    checked = []

    def check_supported(model):
        assert isinstance(model, Model)
        assert model.ngeom == 2 and model.npair == 0
        assert model.names.tobytes().find(b'geom_1\0') >= 0
        assert not model.geom_size.flags.writeable
        checked.append(model)

    extension.check_supported = check_supported
    model = loader.put_model(camera_model(2, 50, 30))
    assert checked == [model]


def test_extension_support_rejection_propagates(extension):
    error = NotImplementedError("test contact extension rejects this model")

    def check_supported(model):
        raise error

    extension.check_supported = check_supported
    with pytest.raises(NotImplementedError, match="test contact extension") as caught:
        loader.put_model(camera_model(2, 50, 30))
    assert caught.value is error


def test_exchange_under_loader_guard():
    subprocess.run([sys.executable, "-c", dedent("""\
        import sys
        from tests.support.mujoco_reference import mjref
        mjref.install_guard()
        assert not [name for name in sys.modules if name.startswith('neuron_sim.') and name != 'neuron_sim.assets']
        from neuron_sim.runtime import loader
        from tests.support import fixtures as testing
        import numpy as np
        mjm = testing.model('pendula')
        sources = testing.staged(mjm, testing.states(mjm, 5, seed=3), 'mj_forward')[::-1]
        expected = {name: np.stack([getattr(s, name) for s in sources]).astype(np.float32)
                    for name in ('qpos', 'ctrl', 'time', 'qacc')}
        with mjref.loader_mode() as violations:
            model = loader.put_model(mjm)
            loader.make_data(model, len(sources), np.float32)
            data = loader.put_data(mjm, sources, model, np.float32)
            exported = loader.get_data(model, data)
        assert not violations, violations
        for name, value in expected.items():
            np.testing.assert_array_equal(exported[name], value, strict=True)
    """)], check=True)


@pytest.mark.parametrize(("xml", "feature"), [
    ('<option solver="PGS"/>', "PGS"), ('<option integrator="implicit"/>', "IMPLICIT"),
    ('<option integrator="discrete"/>', "DISCRETE"), ('<option noslip_iterations="1"/>', "noslip"),
    ('<option><flag override="enable"/></option>', "OVERRIDE"),
    ('<option><flag fwdinv="enable"/></option>', "FWDINV"),
    ('<worldbody><flexcomp name="f" type="grid" dim="1" count="2 1 1" spacing=".1 .1 .1">'
     '<edge equality="true"/></flexcomp></worldbody>', "flex"),
    *((f'<worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>'
       f'<actuator><general joint="j" {field}="user"/></actuator>', f"{field} USER")
      for field in ("gaintype", "biastype", "dyntype")),
])
def test_named_rejection(xml, feature):
    mjm = mj.MjModel.from_xml_string(f"<mujoco>{xml}</mujoco>")
    with pytest.raises(NotImplementedError, match=feature):
        loader.put_model(mjm)


@pytest.mark.parametrize("integrator", [IntegratorType.EULER, IntegratorType.IMPLICITFAST])
@pytest.mark.parametrize("invdiscrete", [False, True])
@pytest.mark.parametrize("energy", [0, EnableBit.ENERGY])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_invdiscrete_loaded_inverse(integrator, invdiscrete, energy, dtype):
    mjm = testing.model("pendula")
    mjm.opt.integrator = integrator
    flags = energy | (EnableBit.INVDISCRETE if invdiscrete else 0)
    mjm.opt.enableflags = flags
    model = loader.put_model(mjm).cast(dtype)
    assert model.opt.enableflags == mjm.opt.enableflags == flags
    sources = testing.staged(mjm, testing.states(mjm, 7, seed=826), "mj_forward")
    step = "mj_Euler" if integrator == IntegratorType.EULER else "mj_implicit"
    advanced = testing.staged(mjm, sources, step)
    for before, after in zip(sources, advanced, strict=True):
        assert np.any(after.qvel != before.qvel)
        before.qacc[:] = (after.qvel - before.qvel) / mjm.opt.timestep
    reference = testing.staged(mjm, sources, "mj_inverse")
    data = loader.put_data(mjm, reference, model, dtype=dtype)
    output = launcher.run_segment(model, data, "inverse", device="reference")
    testing.assert_fields(
        {"qfrc_inverse": output.qfrc_inverse},
        {"qfrc_inverse": np.stack([source.qfrc_inverse for source in reference])},
        "inverse", model="pendula", dtype=dtype,
    )
    np.testing.assert_array_equal(output.qacc, data.qacc)
    assert model.opt.enableflags == mjm.opt.enableflags == flags


@pytest.mark.parametrize("integrator", [IntegratorType.RK4, IntegratorType.IMPLICIT, IntegratorType.DISCRETE])
def test_invdiscrete_unsupported_integrator(integrator):
    mjm = testing.model("pendula")
    mjm.opt.integrator = integrator
    mjm.opt.enableflags = EnableBit.INVDISCRETE
    with pytest.raises(NotImplementedError, match=integrator.name):
        loader.put_model(mjm)


FLUID_XML = """<mujoco><option integrator="{integrator}" density="1.2" viscosity="{viscosity}">{flag}</option>
<worldbody><body><freejoint/><geom size=".1" mass="1"/></body></worldbody></mujoco>"""


@pytest.mark.parametrize("viscosity", [0, 0.01])
def test_fluid_forces_with_implicitfast_are_refused_at_load(viscosity):
    from neuron_sim import Sim
    from neuron_sim.errors import UnsupportedModelError

    xml = FLUID_XML.format(integrator="implicitfast", viscosity=viscosity, flag="")
    with pytest.raises(NotImplementedError, match="^fluid forces with integrator IMPLICITFAST$"):
        loader.check_supported(mujoco.MjModel.from_xml_string(xml))
    with pytest.raises(UnsupportedModelError, match="Euler") as caught:
        Sim(xml)
    assert str(caught.value).endswith("fluid forces with integrator IMPLICITFAST")
    euler = mujoco.MjModel.from_xml_string(FLUID_XML.format(integrator="Euler", viscosity=viscosity, flag=""))
    loader.check_supported(euler)
    with pytest.raises(NotImplementedError, match="fluid forces"):
        loader.check_supported(euler, integrator=IntegratorType.IMPLICITFAST)
    passive_off = FLUID_XML.format(integrator="implicitfast", viscosity=viscosity,
                                   flag='<flag spring="disable" damper="disable"/>')
    loader.check_supported(mujoco.MjModel.from_xml_string(passive_off))
    spring_only = FLUID_XML.format(integrator="implicitfast", viscosity=viscosity,
                                   flag='<flag spring="disable"/>')
    with pytest.raises(NotImplementedError, match="fluid forces"):
        loader.check_supported(mujoco.MjModel.from_xml_string(spring_only))


def test_rk4_without_invdiscrete_supported():
    mjm = testing.model("pendula")
    mjm.opt.integrator = IntegratorType.RK4
    mjm.opt.enableflags = 0
    assert loader.put_model(mjm).opt.integrator == IntegratorType.RK4


@pytest.mark.parametrize("own", [IntegratorType.IMPLICIT, IntegratorType.DISCRETE])
@pytest.mark.parametrize("override", [IntegratorType.EULER, IntegratorType.IMPLICITFAST, IntegratorType.RK4])
def test_integrator_override_is_checked_instead(own, override):
    mjm = testing.model("pendula")
    mjm.opt.integrator = own
    mjm.opt.enableflags = 0
    with pytest.raises(NotImplementedError, match=own.name):
        loader.put_model(mjm)
    model = loader.put_model(mjm, integrator=override)
    assert model.opt.integrator == override
    assert mjm.opt.integrator == own
    loader.check_supported(mjm, integrator=override)


def test_integrator_override_none_keeps_the_model_integrator():
    mjm = testing.model("pendula")
    mjm.opt.integrator = IntegratorType.RK4
    mjm.opt.enableflags = 0
    plain, explicit = loader.put_model(mjm), loader.put_model(mjm, integrator=None)
    assert explicit.opt.integrator == IntegratorType.RK4
    for field in fields(Option):
        np.testing.assert_array_equal(getattr(explicit.opt, field.name), getattr(plain.opt, field.name))
    with pytest.raises(NotImplementedError, match="IMPLICIT"):
        loader.put_model(testing.model("pendula"), integrator=IntegratorType.IMPLICIT)


@pytest.mark.parametrize(("own", "override", "refused"), [
    (IntegratorType.RK4, IntegratorType.EULER, False),
    (IntegratorType.IMPLICIT, IntegratorType.IMPLICITFAST, False),
    (IntegratorType.EULER, IntegratorType.RK4, True),
])
def test_integrator_override_in_the_invdiscrete_check(own, override, refused):
    mjm = testing.model("pendula")
    mjm.opt.integrator = own
    mjm.opt.enableflags = EnableBit.INVDISCRETE
    if refused:
        with pytest.raises(NotImplementedError, match=f"INVDISCRETE with integrator {override.name}"):
            loader.put_model(mjm, integrator=override)
    else:
        assert loader.put_model(mjm, integrator=override).opt.integrator == override


@pytest.mark.parametrize("integrator", [IntegratorType.EULER, IntegratorType.IMPLICITFAST])
@pytest.mark.parametrize("unsupported", [bit for bit in EnableBit if bit not in (
    EnableBit.ENERGY, EnableBit.INVDISCRETE,
)])
def test_invdiscrete_other_enableflags_rejected(integrator, unsupported):
    mjm = testing.model("pendula")
    mjm.opt.integrator = integrator
    mjm.opt.enableflags = EnableBit.INVDISCRETE | EnableBit.ENERGY | unsupported
    with pytest.raises(NotImplementedError, match=f"enableflags {unsupported.name}"):
        loader.put_model(mjm)


@pytest.mark.parametrize(("actuator", "feature", "dyntype"), [
    ('<dcmotor joint="j" motorconst="1" resistance="1"/>', "DCMOTOR", mj.mjtDyn.mjDYN_DCMOTOR),
    ('<pid joint="j" kp="2" ki="1" kv=".5"/>', "PID", mj.mjtDyn.mjDYN_PID),
    ('<pid joint="j" kp="2" kv=".5"/>', "PID", mj.mjtDyn.mjDYN_NONE),
])
def test_unsupported_actuator(actuator, feature, dyntype):
    mjm = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>'
        f'<actuator><motor joint="j"/>{actuator}</actuator></mujoco>')
    assert mjm.actuator_dyntype[1] == dyntype
    with pytest.raises(NotImplementedError, match=f"actuator_.* {feature}"):
        loader.put_model(mjm)


def test_orientation_rejected():
    mjm = mj.MjModel.from_xml_string(ORIENTATION)
    assert (mjm.nu, mjm.nout) == (4, 3)
    assert mjm.actuator_trntype[0] == mj.mjtTrn.mjTRN_SO3
    with pytest.raises(NotImplementedError, match="actuator_.* SO3"):
        loader.put_model(mjm)


@pytest.mark.parametrize("armature", [2, -1e-6])
def test_actuator_armature_rejected(armature):
    mjm = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint name="j"/><geom size=".1"/></body></worldbody>'
        '<actuator><motor joint="j"/>'
        f'<motor joint="j" armature="{armature}"/></actuator></mujoco>')
    np.testing.assert_array_equal(mjm.actuator_armature, [0, armature])
    with pytest.raises(NotImplementedError, match="actuator_armature"):
        loader.put_model(mjm)


@pytest.mark.parametrize("density", [0, 1])
def test_ellipsoid_fluid_rejected(density):
    mjm = mj.MjModel.from_xml_string(
        f'<mujoco><option density="{density}"/><worldbody><body><freejoint/>'
        '<geom size=".1"/><geom size=".1" pos="1 0 0" fluidshape="ellipsoid"/>'
        '</body></worldbody></mujoco>')
    np.testing.assert_array_equal(mjm.geom_fluid[:, 0], [0, 1])
    with pytest.raises(NotImplementedError, match="geom_fluid ellipsoid"):
        loader.put_model(mjm)


@pytest.mark.parametrize("density", [0, 1])
@pytest.mark.parametrize("fluidshape", ["none", "ellipsoid"])
def test_tendon_armature_and_default_fluid_supported(density, fluidshape):
    mjm = mj.MjModel.from_xml_string(
        f'<mujoco><option density="{density}"/><worldbody><body>'
        f'<joint name="j" armature=".2"/><geom size=".1" fluidshape="{fluidshape}"/>'
        '</body></worldbody><tendon><fixed name="t" armature="2">'
        '<joint joint="j" coef="1"/></fixed></tendon>'
        '<actuator><motor tendon="t"/></actuator></mujoco>')
    assert np.any(mjm.tendon_armature != 0)
    assert not np.any(mjm.actuator_armature)
    if fluidshape == "ellipsoid":
        assert np.any(mjm.geom_fluid[:, 0] != 0)
        assert np.any(mjm.geom_fluid[:, 1:] != 0)
        mjm.geom_fluid[:, 0] = 0
    assert not np.any(mjm.geom_fluid[:, 0])
    model = loader.put_model(mjm)
    np.testing.assert_array_equal(model.tendon_armature, mjm.tendon_armature)
    np.testing.assert_array_equal(model.geom_fluid, mjm.geom_fluid)
    sources = testing.staged(mjm, testing.states(mjm, 2, seed=24), mj.mj_forward)
    data = loader.put_data(mjm, sources, model)
    result = loader.get_data(model, data)
    for field in ("ctrl", "actuator_force", "qpos", "qacc"):
        expected = np.stack([getattr(source, field) for source in sources])
        np.testing.assert_array_equal(getattr(data, field), expected, strict=True)
        np.testing.assert_array_equal(result[field], expected, strict=True)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("model_name", ["humanoid", "unmeasured"])
def test_dense_tolerance_lookup(dtype, model_name):
    want = {"xpos": np.array([1.]), "count": np.array([1])}
    got = {"xpos": want["xpos"].astype(dtype), "count": want["count"].copy()}
    testing.assert_fields(got, want, "kinematics@unmeasured", model_name, dtype)
    got["count"] += 1
    with pytest.raises(AssertionError, match="count"):
        testing.assert_fields(got, want, "kinematics", model_name, dtype)
    got["xpos"] += 1
    with pytest.raises(AssertionError, match="xpos"):
        testing.assert_fields(got, want, "kinematics", model_name, dtype)
    with pytest.raises(KeyError, match="xpos"):
        testing.assert_fields(got, want, "not-measured", model_name, dtype)


FILE_MJCF = """<mujoco model="file_arm">
  <option timestep="0.007" gravity="0 0 -5"/>
  <worldbody><body name="arm" pos="0 0 1">
    <joint name="hinge" axis="0 1 0" range="-60 80"/>
    <geom type="capsule" size="0.08 0.4" mass="2"/>
    <body name="slider" pos="0 0 0.6">
      <joint name="slide" type="slide" axis="1 0 0" range="-0.5 0.7"/>
      <geom size="0.12" mass="0.8"/>
    </body>
  </body></worldbody>
  <actuator><motor name="drive" joint="hinge" gear="3"/></actuator>
  <keyframe><key name="posed" time="1.25" qpos="0.3 -0.2" qvel="-0.4 0.6" ctrl="0.7"/></keyframe>
</mujoco>"""

TEXT_MJCF = """<mujoco model="text_ball">
  <option timestep="0.013" gravity="1 0 -7"/>
  <worldbody><body name="ball" pos="0.2 0 2">
    <joint name="rotation" type="ball" damping="0.2"/>
    <geom type="ellipsoid" size="0.12 0.2 0.3" mass="1.7"/>
  </body></worldbody>
  <keyframe><key name="rotated" time="2.5" qpos="0.8 0.6 0 0" qvel="0.1 -0.2 0.3"/></keyframe>
</mujoco>"""

URDF = """<robot name="urdf_arm">
  <link name="base"/>
  <link name="tip">
    <inertial><origin xyz="0 0 0.2"/><mass value="1.3"/>
      <inertia ixx="0.03" ixy="0" ixz="0" iyy="0.04" iyz="0" izz="0.02"/>
    </inertial>
    <collision><origin xyz="0 0 0.2"/><geometry><box size="0.1 0.2 0.4"/></geometry></collision>
  </link>
  <joint name="elbow" type="revolute">
    <parent link="base"/><child link="tip"/><origin xyz="0 0 0.5"/>
    <axis xyz="0 1 0"/><limit lower="-0.8" upper="1.2" effort="5" velocity="3"/>
  </joint>
</robot>"""


def assert_model_equal(actual, expected):
    assert isinstance(actual, mj.MjModel)
    for name in ("nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nkey"):
        assert getattr(actual, name) == getattr(expected, name), name
    assert actual.names == expected.names
    for name in ("jnt_type", "jnt_bodyid", "jnt_qposadr", "jnt_dofadr", "jnt_axis", "jnt_pos",
                 "jnt_limited", "jnt_range", "qpos0", "body_pos", "body_mass", "body_inertia",
                 "geom_type", "geom_size", "actuator_trnid", "key_time", "key_qpos", "key_qvel",
                 "key_act", "key_ctrl", "key_mpos", "key_mquat"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    assert actual.opt.timestep == expected.opt.timestep
    np.testing.assert_array_equal(actual.opt.gravity, expected.opt.gravity, strict=True)
    converted = loader.put_model(actual)
    assert converted.nq == expected.nq
    np.testing.assert_array_equal(converted.jnt_type, expected.jnt_type, strict=True)
    np.testing.assert_array_equal(converted.key_qpos, expected.key_qpos, strict=True)
    for key in range(expected.nkey):
        actual_data, expected_data = mj.MjData(actual), mj.MjData(expected)
        mj.mj_resetDataKeyframe(actual, actual_data, key)
        mj.mj_resetDataKeyframe(expected, expected_data, key)
        assert actual_data.time == expected_data.time
        for name in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat"):
            np.testing.assert_array_equal(getattr(actual_data, name), getattr(expected_data, name),
                                          strict=True, err_msg=name)


@pytest.mark.parametrize("path_type", [str, Path])
def test_mjcf_path(tmp_path, path_type):
    path = tmp_path / "arm.xml"
    path.write_text(FILE_MJCF)
    expected = mj.MjModel.from_xml_path(str(path))
    assert (expected.nq, expected.nv, expected.nkey) == (2, 2, 1)
    assert_model_equal(loader.compile_source(path_type(path)), expected)


@pytest.mark.parametrize("path_type", [str, Path])
def test_urdf_path(tmp_path, path_type):
    path = tmp_path / "arm.urdf"
    path.write_text(URDF)
    expected = mj.MjModel.from_xml_path(str(path))
    assert (expected.nq, expected.nv, expected.njnt) == (1, 1, 1)
    assert_model_equal(loader.compile_source(path_type(path)), expected)


@pytest.mark.parametrize("prefix", ["", " \n\t", '<?xml version="1.0"?>\n<!-- model -->\n'])
def test_mjcf_text(prefix):
    text = prefix + TEXT_MJCF
    expected = mj.MjModel.from_xml_string(text)
    assert (expected.nq, expected.nv, expected.nkey) == (4, 3, 1)
    assert_model_equal(loader.compile_source(text), expected)


def test_relative_include(tmp_path, monkeypatch):
    (tmp_path / "body.xml").write_text('<mujoco><worldbody><body><joint type="slide"/>'
                                       '<geom size="0.23" mass="3"/></body></worldbody></mujoco>')
    path = tmp_path / "main.xml"
    path.write_text('<mujoco><include file="body.xml"/></mujoco>')
    expected = mj.MjModel.from_xml_path(str(path))
    monkeypatch.chdir(tmp_path.parent)
    assert_model_equal(loader.compile_source(path), expected)


def test_compiled_identity():
    source = mj.MjModel.from_xml_string(TEXT_MJCF)
    assert loader.compile_source(source) is source


@pytest.mark.parametrize("path_type", [str, Path])
def test_missing_file(tmp_path, path_type):
    path = tmp_path / "missing.xml"
    with pytest.raises(ValueError) as expected:
        mj.MjModel.from_xml_path(str(path))
    with pytest.raises(type(expected.value)) as actual:
        loader.compile_source(path_type(path))
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("text", ['<mujoco>', '<mujoco><unknown/></mujoco>'])
def test_invalid_text(text):
    with pytest.raises(ValueError) as expected:
        mj.MjModel.from_xml_string(text)
    with pytest.raises(type(expected.value)) as actual:
        loader.compile_source(text)
    assert str(actual.value) == str(expected.value)


def test_invalid_file(tmp_path):
    path = tmp_path / "invalid.xml"
    path.write_text('<mujoco><unknown/></mujoco>')
    with pytest.raises(ValueError) as expected:
        mj.MjModel.from_xml_path(str(path))
    with pytest.raises(type(expected.value)) as actual:
        loader.compile_source(path)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("source", [None, 42, b"model.xml"])
def test_unsupported_type(source):
    with pytest.raises(TypeError, match="source must be"):
        loader.compile_source(source)


def test_support_check_stays_in_put_model():
    source = mj.MjModel.from_xml_string(TEXT_MJCF.replace('<option ', '<option solver="PGS" '))
    assert loader.compile_source(source) is source
    compiled = loader.compile_source(TEXT_MJCF.replace('<option ', '<option solver="PGS" '))
    assert compiled.opt.solver == mj.mjtSolver.mjSOL_PGS
    with pytest.raises(NotImplementedError, match="solver PGS"):
        loader.put_model(compiled)


def _sensor_batch():
    """Linux peak RSS growth after building the sources; cap extra VA to fail safely on eager allocation."""
    mjm = testing.model("sensor/sensor.xml")
    sources = testing.states(mjm, 129)
    model = loader.put_model(mjm)
    budget = 1 << 30
    virtual = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (virtual + budget, hard))
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    data = loader.put_data(mjm, sources, model, np.float32)
    exported = loader.get_data(model, data)
    delta = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * 1024
    assert delta < budget
    for name, channels, dtype, initial in (("raster_depth", (), np.float32, -1), ("raster_geomid", (), np.int32, -1),
                                           ("raster_rgb", (3,), np.float32, 0), ("raster_normal", (3,), np.float32, 0)):
        original = getattr(data, name)
        assert np.shares_memory(exported[name], original)
        for field in (original, exported[name]):
            assert field.shape == (129, 1, 1200, 1920, *channels) and field.dtype == dtype
            assert not field.flags.writeable
            for env, row, col in ((0, 0, 0), (64, 600, 960), (128, 1199, 1919)):
                assert np.all(field[env, 0, row, col] == initial)
    np.testing.assert_array_equal(exported["qvel"], np.stack([source.qvel for source in sources]).astype(np.float32))


def test_sensor_batch_memory():
    subprocess.run([sys.executable, "-c", "from tests.runtime.test_loader import _sensor_batch; _sensor_batch()"],
                   check=True)


@pytest.mark.parametrize("readonly", [False, True])
def test_replace_raster(readonly):
    mjm = mujoco.MjModel.from_xml_string('<mujoco><worldbody><camera resolution="640 512"/></worldbody></mujoco>')
    model = loader.put_model(mjm)
    data = loader.make_data(model, 7)
    assert not data.raster_depth.flags.writeable
    pixels = np.arange(7 * 512 * 640, dtype=np.float64).reshape(7, 1, 512, 640)
    replacement = np.broadcast_to(pixels[1, 0, 0, 0], pixels.shape) if readonly else pixels
    changed = data.replace(raster_depth=replacement)
    result = loader.get_data(model, changed)["raster_depth"]
    np.testing.assert_array_equal(result, replacement)
    assert not np.shares_memory(result, replacement)
    result[:] = 123
    np.testing.assert_array_equal(changed.raster_depth, replacement)
    assert np.all(data.raster_depth == -1)
    assert not np.shares_memory(data.raster_depth, changed.raster_depth)


@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("pendula", [False, True])
def test_small_batches(nenv, pendula):
    mjm = testing.model("pendula") if pendula else mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>')
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    sources[-1].qpos[0] = .125
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, sources, model, np.float64)
    result = loader.get_data(model, data)
    for name in BASE_FIELDS:
        expected = np.stack([source_value(name, mjm, source, np.float64) for source in sources])
        np.testing.assert_array_equal(result[name], expected, strict=True, err_msg=name)
    assert data.qvel.flags.owndata and data.qvel.flags.writeable and result["qvel"].flags.writeable
    assert not np.shares_memory(data.qvel, result["qvel"])
    assert data.qpos.flags.owndata and not np.shares_memory(data.qpos, result["qpos"])
    if not pendula:
        assert result["raster_rgb"].shape == (nenv, 0, 0, 0, 3)


def test_batch_threshold_and_first_write(monkeypatch):
    spec = layout.FieldSpec("clock_samples", (1 << 20,), "real", "state", "time")
    monkeypatch.setattr(layout, "FIELDS", (*layout.FIELDS, spec))
    mjm = testing.model("pendula")
    model = loader.put_model(mjm)
    sources = [mujoco.MjData(mjm) for _ in range(3)]
    exact = loader.make_data(model, 2, np.float64).clock_samples
    assert exact.nbytes == 16 * 1024**2 and exact.flags.owndata and exact.flags.writeable
    lazy = loader.put_data(mjm, sources, model, np.float64).clock_samples
    with pytest.raises(ValueError, match="read-only"):
        lazy[0, 0] = 1
    sources[1].time = 1.5
    changed = loader.put_data(mjm, sources, model, np.float64)
    assert changed.clock_samples.flags.owndata and changed.clock_samples.flags.writeable
    for row, expected in zip(changed.clock_samples, [0, 1.5, 0], strict=True):
        assert np.all(row == expected)
    assert not np.shares_memory(loader.get_data(model, changed)["clock_samples"], changed.clock_samples)
