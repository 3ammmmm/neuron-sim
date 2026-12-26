"""The public surface of ns.Sim: errors with help, description properties, names, docstrings and annotations."""

import inspect

import mujoco
import numpy as np
import pytest

from neuron_sim.errors import (
    Error,
    FieldError,
    InvalidArgumentError,
    InvalidTypeError,
    NotAttachedError,
    OptionsError,
    OutOfRangeError,
    ShapeError,
    UnknownNameError,
    UnsupportedModelError,
)
from neuron_sim.runtime import loader
from neuron_sim.sim import _WRITABLE, NAME_KINDS, Sim, model_names

XML = """
<mujoco model="cartpole">
  <option timestep="0.005"/>
  <worldbody>
    <body name="cart" pos="0 0 .1">
      <joint name="slider" type="slide" axis="1 0 0"/>
      <geom name="cart_geom" type="box" size=".2 .1 .05"/>
      <body name="pole" pos="0 0 .1">
        <joint name="hinge" axis="0 1 0"/>
        <geom name="pole_geom" type="capsule" fromto="0 0 0 0 0 .5" size=".02"/>
      </body>
    </body>
    <body name="ball" pos="1 0 .5">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" size=".1"/>
    </body>
    <body pos="-1 0 .5">
      <geom size=".1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="push" joint="slider"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0 1 0 .5 1 0 0 0"/>
  </keyframe>
</mujoco>
"""

PGS = """
<mujoco>
  <option solver="PGS"/>
  <worldbody><body><freejoint/><geom size=".1"/></body></worldbody>
</mujoco>
"""

NENV = 3


@pytest.fixture
def sim():
    return Sim(XML, nenv=NENV)


@pytest.fixture
def mjm():
    return mujoco.MjModel.from_xml_string(XML)


# ------------------------------------------------------------------------------------------------- errors

def test_unknown_read_field_suggests_names(sim):
    with pytest.raises(FieldError) as caught:
        sim.read("xpos2")
    error = caught.value
    assert isinstance(error, ValueError)
    assert isinstance(error, Error)
    text = str(error)
    assert text.startswith("unknown field 'xpos2'")
    assert "did you mean 'xpos'" in text
    assert "Fields: " in text
    for name in ("qpos", "qvel", "ctrl"):
        assert name in text.split("Fields: ", 1)[1].split(", ")


def test_unknown_read_field_without_close_name(sim):
    with pytest.raises(ValueError, match=r"^unknown field 'zzzz'; Fields: "):
        sim.read("qpos", "zzzz")


def test_not_writable_lists_writable_fields(sim):
    with pytest.raises(FieldError) as caught:
        sim.write(xpos=np.zeros((NENV, 5, 3), np.float32))
    text = str(caught.value)
    assert isinstance(caught.value, ValueError)
    assert text == "field 'xpos' is not writable; writable fields: " + ", ".join(sorted(_WRITABLE))


def test_float64_write_says_how_to_convert(sim, mjm):
    with pytest.raises(InvalidTypeError) as caught:
        sim.write(qpos=np.zeros((NENV, mjm.nq)))
    text = str(caught.value)
    assert isinstance(caught.value, TypeError)
    assert text.startswith("qpos must be a NumPy array with dtype float32")
    assert "got dtype float64" in text
    assert "np.asarray(value, dtype=np.float32)" in text


def test_list_write_names_its_type(sim, mjm):
    with pytest.raises(InvalidTypeError, match="got list") as caught:
        sim.write(qpos=[[0.0] * mjm.nq] * NENV)
    assert "np.asarray" in str(caught.value)


def test_wrong_shape(sim, mjm):
    with pytest.raises(ShapeError) as caught:
        sim.write(qpos=np.zeros((NENV, mjm.nq + 1), np.float32))
    assert isinstance(caught.value, ValueError)
    assert str(caught.value) == f"qpos must have shape ({NENV}, {mjm.nq}), got ({NENV}, {mjm.nq + 1})"


def test_bad_write_changes_nothing(sim, mjm):
    before = sim.read("qpos", "ctrl")
    with pytest.raises(InvalidTypeError):
        sim.write(ctrl=np.ones((NENV, mjm.nu), np.float32), qpos=np.ones((NENV, mjm.nq)))
    after = sim.read("qpos", "ctrl")
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, strict=True)


@pytest.mark.parametrize("env_ids", [[NENV], [-1], [0, NENV + 4]])
def test_env_ids_out_of_range(sim, env_ids):
    with pytest.raises(OutOfRangeError) as caught:
        sim.read("qpos", env_ids=env_ids)
    assert isinstance(caught.value, IndexError)
    assert str(caught.value) == f"env_ids out of range; nenv is {NENV}"
    with pytest.raises(IndexError, match="env_ids out of range"):
        sim.write(env_ids=env_ids, time=np.zeros(len(env_ids), np.float32))


@pytest.mark.parametrize("env_ids", [1, [[0]], [0.5], [True]])
def test_env_ids_wrong_type(sim, env_ids):
    with pytest.raises(InvalidTypeError, match="env_ids must be a one-dimensional integer sequence"):
        sim.read("qpos", env_ids=env_ids)


def test_internal_write_check_keeps_short_texts(sim):
    with pytest.raises(OutOfRangeError) as caught:
        sim._env_ids([NENV])
    assert str(caught.value) == "env_ids out of range"
    with pytest.raises(FieldError) as caught:
        sim._values(sim._env_ids(None), {"flags": None})
    assert str(caught.value) == "field 'flags' is not writable"


def test_solver_not_attached(sim):
    with pytest.raises(NotAttachedError) as caught:
        sim.solver("render")
    error = caught.value
    assert isinstance(error, KeyError)
    assert isinstance(error, UnknownNameError)
    assert str(error) == "topic 'render' is not attached; attached: none"


def test_unsupported_model():
    with pytest.raises(UnsupportedModelError) as caught:
        Sim(PGS)
    error = caught.value
    assert isinstance(error, NotImplementedError)
    text = str(error)
    assert "solver PGS" in text
    assert "Newton" in text
    assert isinstance(error.__cause__, NotImplementedError)


def test_unsupported_model_text_ends_with_the_feature():
    with pytest.raises(NotImplementedError, match="solver PGS$"):
        Sim(mujoco.MjModel.from_xml_string(PGS))


IMPLICIT_MESH = """
<mujoco>
  <option integrator="implicit" timestep="0.005"/>
  <asset><mesh name="tet" vertex="0 0 0  .2 0 0  0 .2 0  0 0 .2"/></asset>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .5"><freejoint/><geom type="mesh" mesh="tet"/></body>
  </worldbody>
</mujoco>
"""


@pytest.mark.parametrize("given", ["text", "spec"])
def test_integrator_override_applies_when_nonconvex_builds_the_model(given):
    """A rigid integrator override is applied before the nonconvex build checks the model, as without it."""
    pytest.importorskip("scipy")
    import neuron_sim as ns
    from neuron_sim.types import IntegratorType

    source = IMPLICIT_MESH if given == "text" else mujoco.MjSpec.from_string(IMPLICIT_MESH)
    options = [ns.rigid.Options(integrator="implicitfast"), ns.contact.Options(nonconvex=True)]
    sim = Sim(source, nenv=2, options=options)
    assert "geom_source" in sim._model.arrays            # the option built the engine model
    assert sim._model.opt.integrator == IntegratorType.IMPLICITFAST
    if given == "spec":
        assert source.option.integrator == IntegratorType.IMPLICIT  # the caller's spec is kept
    sim.step(5)
    assert np.all(np.isfinite(sim.read("qpos")["qpos"]))


def test_implicit_with_nonconvex_is_refused_without_the_override():
    pytest.importorskip("scipy")
    import neuron_sim as ns

    with pytest.raises(UnsupportedModelError, match="IMPLICIT"):
        Sim(IMPLICIT_MESH, nenv=2, options=[ns.contact.Options(nonconvex=True)])


def test_keyframe_errors(sim):
    sim.reset(keyframe=0)
    with pytest.raises(OutOfRangeError, match="keyframe out of range; the model has 1 keyframes"):
        sim.reset(keyframe=1)
    with pytest.raises(InvalidTypeError, match="keyframe must be an integer index"):
        sim.reset(keyframe=0.0)


def test_step_count_errors(sim):
    with pytest.raises(InvalidTypeError, match="n must be a nonnegative integer"):
        sim.step(1.5)
    with pytest.raises(InvalidArgumentError, match="n must be a nonnegative integer"):
        sim.step(-1)


def test_nenv_errors():
    with pytest.raises(InvalidTypeError, match="nenv must be a nonnegative integer"):
        Sim(XML, nenv=2.0)
    with pytest.raises(InvalidArgumentError, match="nenv must be a nonnegative integer"):
        Sim(XML, nenv=-1)


def test_dtype_error():
    with pytest.raises(InvalidTypeError, match="dtype must be float32 or float64"):
        Sim(XML, dtype=np.int32)


def test_dtype_numpy_does_not_understand_is_a_type_error():
    with pytest.raises(InvalidTypeError, match="dtype must be float32 or float64, got 'foo'") as caught:
        Sim(XML, dtype="foo")
    assert isinstance(caught.value, TypeError)


def test_dtype_none_is_the_float32_default():
    assert Sim(XML, dtype=None).dtype == np.dtype(np.float32)
    assert Sim(XML, dtype=None).read("qpos")["qpos"].dtype == np.float32


@pytest.mark.parametrize("timestep", [0.0, -0.01, float("inf"), float("nan")])
def test_timestep_that_is_not_positive_and_finite_is_refused(mjm, timestep):
    mjm.opt.timestep = timestep
    with pytest.raises(InvalidArgumentError, match="<option timestep> must be a positive finite number") as caught:
        Sim(mjm)
    assert isinstance(caught.value, ValueError)


@pytest.mark.parametrize("timestep", [1e-50, 1e40])
def test_timestep_that_rounds_to_zero_or_inf_in_float32_is_refused(mjm, timestep):
    mjm.opt.timestep = timestep
    with pytest.raises(InvalidArgumentError, match="in float32; it must be a positive finite number"):
        Sim(mjm, dtype=np.float32)


def test_zero_timestep_in_the_source_is_refused():
    with pytest.raises(InvalidArgumentError, match=r"<option timestep>.*got 0\.0"):
        Sim(XML.replace('timestep="0.005"', 'timestep="0"'))


def test_read_with_a_list_of_names_says_how_to_call_it(sim):
    with pytest.raises(InvalidTypeError, match=r"field names are strings, got list.*sim\.read\(\*names\)") as caught:
        sim.read(["qpos", "qvel"])
    assert isinstance(caught.value, TypeError)
    with pytest.raises(InvalidTypeError, match="got int"):
        sim.read("qpos", 3)


@pytest.mark.parametrize("call", ["query", "tool", "configure"])
def test_misspelt_operator_name_is_an_options_error(sim, call):
    with pytest.raises(OptionsError, match="no operator named 'batch_camra'") as caught:
        getattr(sim, call)("batch_camra")
    assert isinstance(caught.value, ValueError)
    assert "batch_camera" in str(caught.value)


def test_operator_name_that_is_not_a_string_is_a_type_error(sim):
    with pytest.raises(InvalidTypeError, match="an operator name is a string, not int"):
        sim.query(3)


def test_options_none_is_no_options():
    sim = Sim(XML, nenv=NENV, options=None)
    with pytest.raises(NotAttachedError):
        sim.solver("rigid")


@pytest.mark.parametrize("wrap", [lambda option: option, lambda option: [option], lambda option: (option,)])
def test_options_one_object_or_a_sequence_attaches(wrap):
    import neuron_sim as ns

    sim = Sim(XML, nenv=NENV, options=wrap(ns.rigid.Options()))
    assert sim.solver("rigid") is not None


@pytest.mark.parametrize("options", [3, "rigid", {"topic": "rigid"}])
def test_options_of_another_type_is_a_type_error(options):
    with pytest.raises(InvalidTypeError, match="options must be a sequence of topic Options") as caught:
        Sim(XML, nenv=NENV, options=options)
    assert isinstance(caught.value, TypeError)


def test_attach_a_list_as_one_argument_names_the_list(sim):
    import neuron_sim as ns

    with pytest.raises(OptionsError, match="got list; pass each Options as its own argument"):
        sim.attach([ns.rigid.Options()])


@pytest.mark.parametrize("options", [lambda ns: ns.rigid.Options, lambda ns: [ns.rigid.Options],
                                     lambda ns: [ns.contact.Options],
                                     lambda ns: (ns.rigid.Options(), ns.contact.Options)])
def test_options_class_in_place_of_an_instance_is_a_type_error(options):
    import neuron_sim as ns

    # contact Options builds the model from the source: the class is refused before that is tried
    with pytest.raises(InvalidTypeError, match="is a class; pass an instance such as ns.") as caught:
        Sim(XML, nenv=NENV, options=options(ns))
    assert isinstance(caught.value, TypeError)


def test_attach_an_options_class_names_the_instance(sim):
    import neuron_sim as ns

    with pytest.raises(OptionsError, match=r"Options is a class; pass an instance such as ns.rigid.Options\(\)"):
        sim.attach(ns.rigid.Options)
    assert not sim._solvers
    with pytest.raises(OptionsError, match="is a class"):
        sim.attach(ns.rigid.Options(), ns.contact.Options)
    assert not sim._solvers
    sim.attach(ns.rigid.Options())
    assert sim.solver("rigid") is not None


def test_attach_a_solver_handle_is_an_options_error():
    import neuron_sim as ns

    attached = Sim(XML, nenv=NENV, options=ns.rigid.Options())
    handle = attached.solver("rigid")
    sim = Sim(XML, nenv=NENV)
    with pytest.raises(OptionsError, match="which has no attach; pass ns.rigid.Options()"):
        sim.attach(handle)
    assert not sim._solvers


def test_attach_unknown_topic(sim):
    class Unknown:
        topic = "weather"

    with pytest.raises(OptionsError, match="unknown topic 'weather'; expected one of solver"):
        sim.attach(Unknown())


@pytest.mark.parametrize("call, name", [("query", "env_random_stream"), ("tool", "randomize_step"),
                                        ("query", "batched_ik")])
def test_row_of_a_topic_without_solver_is_an_options_error(sim, call, name):
    with pytest.raises(OptionsError, match="which has no step table") as caught:
        getattr(sim, call)(name)
    assert isinstance(caught.value, ValueError)
    assert f"sim.{call} runs {call} rows" in str(caught.value)


# --------------------------------------------------------------------------------------------- description

def test_properties(sim, mjm):
    assert sim.nenv == NENV
    assert isinstance(sim.nenv, int)
    assert sim.device == "cpu"
    assert sim.dtype == np.dtype(np.float32)
    assert isinstance(sim.dtype, np.dtype)
    assert sim.timestep == pytest.approx(0.005)
    assert isinstance(sim.timestep, float)
    assert isinstance(sim.mjmodel, mujoco.MjModel)
    assert sim.mjmodel.nq == mjm.nq


def test_float64_dtype_property():
    assert Sim(XML, dtype=np.float64).dtype == np.dtype(np.float64)


def test_mjmodel_is_the_given_model(mjm):
    assert Sim(mjm).mjmodel is mjm


def test_mjmodel_is_none_for_an_engine_model(mjm):
    sim = Sim(loader.put_model(mjm))
    assert sim.mjmodel is None
    assert sim.timestep == pytest.approx(0.005)


def test_fields(sim):
    fields = sim.fields()
    assert isinstance(fields, tuple)
    assert fields == tuple(sorted(fields))
    for name in ("qpos", "qvel", "ctrl", "time", "xpos", "xquat"):
        assert name in fields
    assert set(_WRITABLE) <= set(fields)
    sim.read(*fields[:5])


def test_writable_fields(sim):
    assert sim.writable_fields() == tuple(sorted(_WRITABLE))


def test_names(sim, mjm):
    for kind, obj in (("body", mujoco.mjtObj.mjOBJ_BODY), ("joint", mujoco.mjtObj.mjOBJ_JOINT),
                      ("geom", mujoco.mjtObj.mjOBJ_GEOM), ("actuator", mujoco.mjtObj.mjOBJ_ACTUATOR),
                      ("key", mujoco.mjtObj.mjOBJ_KEY)):
        count = len(getattr(mjm, f"name_{NAME_KINDS[kind]}adr"))
        expected = tuple(mujoco.mj_id2name(mjm, obj, index) or "" for index in range(count))
        assert sim.names(kind) == expected
    assert sim.names("body")[:4] == ("world", "cart", "pole", "ball")
    assert sim.names("body")[4] == ""
    assert sim.names("joint") == ("slider", "hinge", "ball_free")
    assert sim.names("actuator") == ("push",)
    assert sim.names("camera") == ()
    assert sim.cameras() == ()


def test_names_are_cached_per_model(sim):
    assert sim.names("body") is sim.names("body")
    assert model_names(sim._model, "joint") is sim.names("joint")


def test_unknown_name_kind(sim):
    with pytest.raises(InvalidArgumentError) as caught:
        sim.names("bogus")
    assert isinstance(caught.value, ValueError)
    text = str(caught.value)
    assert text.startswith("unknown name kind 'bogus'")
    for kind in NAME_KINDS:
        assert kind in text


def test_entities_are_named_top_level_bodies(sim):
    assert sim.entities() == ("cart", "ball")


def test_repr(sim, mjm):
    assert repr(sim) == f"Sim(nenv={NENV}, device='cpu', nq={mjm.nq}, nv={mjm.nv}, nu={mjm.nu}, topics=[])"


def test_shallow_copy_keeps_new_attributes(sim):
    from copy import copy

    clone = copy(sim)
    assert clone.device == "cpu"
    assert clone.entities() == sim.entities()
    assert clone.mjmodel is sim.mjmodel


# ------------------------------------------------------------------------------------- docs and annotations

def _public_members():
    for name, member in vars(Sim).items():
        if not name.startswith("_"):
            yield name, member


def test_every_public_member_has_a_docstring():
    assert Sim.__doc__ and "ns.Sim(" in Sim.__doc__ and "ns.Scene(" in Sim.__doc__
    missing = []
    for name, member in _public_members():
        target = member.fget if isinstance(member, property) else member
        if not (getattr(target, "__doc__", None) or "").strip():
            missing.append(name)
    assert not missing


def test_every_public_method_has_a_return_annotation():
    missing = []
    for name, member in _public_members():
        target = member.fget if isinstance(member, property) else member
        if not callable(target):
            continue
        if inspect.signature(target).return_annotation is inspect.Signature.empty:
            missing.append(name)
    assert not missing
    assert inspect.signature(Sim.__init__).return_annotation is not inspect.Signature.empty


@pytest.mark.parametrize("name", ["read", "write", "reset", "step", "forward", "attach", "configure", "query",
                                  "tool", "solver", "flags", "accounting", "fields", "writable_fields", "names",
                                  "entity", "entities", "camera", "cameras", "save", "restore", "get_state",
                                  "set_state", "clone", "fork", "nenv", "device", "dtype", "timestep",
                                  "mjmodel", "sensor", "joint", "reset_counts", "warmup", "last_run"])
def test_expected_public_members_exist(name):
    assert name in vars(Sim)
