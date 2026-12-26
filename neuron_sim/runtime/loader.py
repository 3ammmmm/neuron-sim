# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/io.py (MuJoCo 4.1.0).
# Changes: host-only schema-driven batch exchange.
"""Copy static model constants and exchange state without advancing physics."""

from dataclasses import fields, replace
from functools import cache
from math import prod
from os import PathLike, fspath

import mujoco
import numpy as np

from neuron_sim.runtime import layout
from neuron_sim.types import BiasType, DisableBit, DynType, EnableBit, GainType, IntegratorType, Model, Option, SolverType, TrnType

LAZY_THRESHOLD_BYTES = 16 * 1024**2


def compile_source(source: str | PathLike[str] | mujoco.MjModel) -> mujoco.MjModel:
    """Return a complete MuJoCo model from a path, MJCF text, or MjModel.

    Strings whose first non-whitespace character is '<' are MJCF text;
    other strings and PathLike objects are MJCF/URDF file paths. Existing
    MjModel objects are returned unchanged. MuJoCo file/compilation errors
    propagate without fallback; unsupported input types raise TypeError.
    This does not perform put_model's engine support checks.
    """
    if isinstance(source, mujoco.MjModel):
        return source
    if isinstance(source, PathLike):
        return mujoco.MjModel.from_xml_path(fspath(source))
    if isinstance(source, str):
        if source.lstrip().startswith("<"):
            return mujoco.MjModel.from_xml_string(source)
        return mujoco.MjModel.from_xml_path(source)
    raise TypeError("source must be an MJCF/URDF path, MJCF text, or mujoco.MjModel")


def check_supported(mjm, *, integrator=None):
    """Raise NotImplementedError naming the first feature of ``mjm`` the engine does not run.

    Parameters
    ----------
    mjm : mujoco.MjModel
        The compiled model; it is only read.
    integrator : IntegratorType or int, optional
        The integrator the model will run with, checked instead of ``mjm.opt.integrator`` (a rigid
        ``Options(integrator=...)`` override). None (the default) checks the model's own.

    Raises
    ------
    NotImplementedError
        The model uses a feature the engine does not support; the message names it.
    InvalidArgumentError
        A tendon spring range has lower > upper (MuJoCo's compiler refuses it too).
    """
    opt = mjm.opt
    chosen = opt.integrator if integrator is None else int(integrator)
    if opt.solver == SolverType.PGS:
        raise NotImplementedError("solver PGS")
    if chosen in (IntegratorType.IMPLICIT, IntegratorType.DISCRETE):
        raise NotImplementedError(f"integrator {IntegratorType(chosen).name}")
    if opt.noslip_iterations:
        raise NotImplementedError("noslip_iterations")
    if opt.enableflags & EnableBit.INVDISCRETE and chosen not in (
        IntegratorType.EULER, IntegratorType.IMPLICITFAST,
    ):
        raise NotImplementedError(f"enableflags INVDISCRETE with integrator {IntegratorType(chosen).name}")
    # The implicitfast step has no fluid-drag derivative; it refuses fluid forces unless both the spring and
    # damper passive forces are disabled (integrate_implicit implicit_tables). Refused here, when the Sim is made.
    passive_off = DisableBit.SPRING | DisableBit.DAMPER
    if (chosen == IntegratorType.IMPLICITFAST and (opt.density > 0 or opt.viscosity > 0)
            and (opt.disableflags & passive_off) != passive_off):
        raise NotImplementedError("fluid forces with integrator IMPLICITFAST")
    for bit in EnableBit:
        if bit not in (EnableBit.ENERGY, EnableBit.INVDISCRETE) and opt.enableflags & bit:
            raise NotImplementedError(f"enableflags {bit.name}")
    for name in ("nflex", "nplastic", "nplugin"):
        if getattr(mjm, name):
            raise NotImplementedError(name)
    for name, unsupported in (
        ("actuator_dyntype", (DynType.USER, DynType.DCMOTOR, DynType.PID)),
        ("actuator_gaintype", (GainType.USER, GainType.DCMOTOR, GainType.PID, GainType.SO3)),
        ("actuator_biastype", (BiasType.USER, BiasType.DCMOTOR, BiasType.SO3)),
        ("actuator_trntype", (TrnType.SO3,)),
    ):
        for feature in unsupported:
            if np.any(getattr(mjm, name) == feature):
                raise NotImplementedError(f"{name} {feature.name}")
    if np.any(mjm.actuator_armature != 0):
        raise NotImplementedError("actuator_armature")
    if np.any(mjm.geom_fluid[:, 0] != 0):
        raise NotImplementedError("geom_fluid ellipsoid model")
    # Malformed input, not an unsupported feature: an edited compiled model whose tendon spring range has
    # lower > upper raises InvalidArgumentError here, when the Sim is made.
    from neuron_sim.rigid.core.passive.static import check_springlength

    check_springlength(mjm)


def put_model(mjm, *, integrator=None):
    """The engine ``Model`` of a compiled ``mujoco.MjModel``, after the support checks.

    Parameters
    ----------
    mjm : mujoco.MjModel
        The compiled model; it is only read, never changed.
    integrator : IntegratorType or int, optional
        Replaces the model's integrator in the engine model, and is what the support check sees (a rigid
        ``Options(integrator=...)`` override). None (the default) keeps the model's own.

    Returns
    -------
    Model
        The engine model, its arrays in float64.

    Raises
    ------
    NotImplementedError
        The model uses a feature the engine or one of its topics does not support. This includes a
        spatial tendon whose run of two or more wrap geoms is not all cylinders, and, when the integrator
        the model runs with is implicitfast, a model whose velocity derivative that step cannot build
        (damped slack cables, plastic tendons and the other cases of ``integrate_implicit``).
    InvalidArgumentError
        A tendon spring range has lower > upper.
    ValueError
        A height field holds a NaN or Inf height.
    """
    check_supported(mjm, integrator=integrator)
    model = _snapshot_model(mjm)
    if integrator is not None:
        model = replace(model, opt=replace(model.opt, integrator=int(integrator)))
    for module in layout.extensions():
        checker = getattr(module, "check_supported", None)
        if checker is not None:
            checker(model)
    # Paths and derivatives the step cannot build are refused here, when the Sim is made, not at the first
    # step. The implicitfast check reads the integrator after the override above.
    from neuron_sim.rigid.integrators.integrate_implicit.static import check_supported as check_implicit
    from neuron_sim.rigid.tendons.tendon.static import check_supported as check_tendon

    check_tendon(model)
    check_implicit(model)
    if model.ncam and model.nhfield:
        from neuron_sim.render.core.batch_camera.static import prepare_terrain

        prepare_terrain(model)
        prepare_terrain(model.cast(np.float32))
    return model


def _snapshot_model(mjm):
    sizes, arrays = {}, {}
    for name in dir(mjm):
        if name.startswith("_"):
            continue
        value = getattr(mjm, name)
        if name.startswith("n") and isinstance(value, (int, np.integer)):
            sizes[name] = int(value)
        elif isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            arrays[name] = value
    opt = Option(**{field.name: getattr(mjm.opt, field.name) for field in fields(Option)})
    stat = {name: getattr(mjm.stat, name) for name in ("meaninertia", "meanmass", "meansize", "extent", "center")}
    arrays["names"] = np.frombuffer(mjm.names, dtype=np.uint8)
    return Model(opt, sizes, arrays, stat, np.float64)


@cache
def _initial(dtype, zero):
    return np.frombuffer(np.asarray(zero, dtype=dtype).tobytes(), dtype=dtype)


def make_data(m, nenv, dtype=np.float64):
    kinds = {"real": dtype, "bool": np.bool_, "int": np.int32}
    arrays = {}
    for name, spec in layout.table(m).items():
        host_shape, _ = layout.field_shapes(spec, m)
        shape = (nenv, *host_shape)
        field_dtype = np.dtype(kinds[spec.kind])
        if prod(shape) * field_dtype.itemsize > LAZY_THRESHOLD_BYTES:
            arrays[name] = np.broadcast_to(_initial(field_dtype, spec.zero), shape)
        else:
            arrays[name] = np.full(shape, spec.zero, dtype=field_dtype)
    return layout.data_class()(nenv, dtype, **arrays)


def put_data(mjm, mjd_list, m, dtype=np.float64):
    data = make_data(m, len(mjd_list), dtype)
    missing = object()
    changed = {}
    for name, spec in layout.table(m).items():
        target = getattr(data, name)
        for env, source in enumerate(mjd_list):
            value = spec.put(mjm, source, m) if callable(spec.put) else getattr(source, spec.put, missing)
            if value is missing:
                continue
            if not target.flags.writeable:
                row = np.broadcast_to(value, target.shape[1:])
                if not row.size:
                    continue
                sample = row.flat[0] if not any(row.strides) else row
                if np.all(np.asarray(sample, dtype=target.dtype) == target.base):
                    continue
                changed[name] = target = target.copy()
            target[env] = value
    return data.replace(**changed)


def get_data(m, d):
    from neuron_sim.runtime import device as _device

    resident = isinstance(d, _device.DeviceData)
    result = {}
    for name, spec in layout.table(m).items():
        value = _device.read_field(d, name) if resident else getattr(d, name)
        if spec.get and resident and value.size and not any(value.strides):
            row = spec.get(m, value[:1])
            exported = np.broadcast_to(row, (d.nenv, *row.shape[1:]))
        else:
            exported = spec.get(m, value) if spec.get else value
        if not resident and value.base is not _initial(value.dtype, spec.zero) and (
            exported is value or np.shares_memory(exported, value)
        ):
            exported = exported.copy()
        result[name] = exported
    return result
