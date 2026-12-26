# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/types.py (MuJoCo 4.1.0).
# Changes: names only; literal enums, frozen dataclasses.
"""Shared static model and environment-first state contracts.

Enum values follow MuJoCo 4.1.0 include/mujoco/mjtype.h.
"""

import dataclasses
import enum
from collections.abc import Callable, Hashable, Iterable, Mapping
from threading import RLock
from types import MappingProxyType
from typing import Any

import numpy as np


class DisableBit(enum.IntFlag):
    """Bits of ``Option.disableflags``: each set bit switches one default feature off (MuJoCo ``mjtDisableBit``)."""

    CONSTRAINT = 1
    EQUALITY = 2
    FRICTIONLOSS = 4
    LIMIT = 8
    CONTACT = 16
    SPRING = 32
    DAMPER = 64
    GRAVITY = 128
    CLAMPCTRL = 256
    WARMSTART = 512
    FILTERPARENT = 1024
    ACTUATION = 2048
    REFSAFE = 4096
    SENSOR = 8192
    MIDPHASE = 16384
    EULERDAMP = 32768
    AUTORESET = 65536
    NATIVECCD = 131072
    ISLAND = 262144
    MULTICCD = 524288
    NDISABLE = 20


class EnableBit(enum.IntFlag):
    """Bits of ``Option.enableflags``: each set bit switches one optional feature on (MuJoCo ``mjtEnableBit``)."""

    OVERRIDE = 1
    ENERGY = 2
    FWDINV = 4
    INVDISCRETE = 8
    SLEEP = 16
    DIAGEXACT = 32
    IPC = 64
    SPECULATIVE = 128
    NENABLE = 8


class JointType(enum.IntEnum):
    """Joint kinds: a free joint has 7 position and 6 velocity coordinates, ball 4 and 3, slide and hinge 1 and 1."""

    FREE = 0
    BALL = 1
    SLIDE = 2
    HINGE = 3


class IntegratorType(enum.IntEnum):
    """Time integrators selectable with ``Option.integrator``."""

    EULER = 0
    RK4 = 1
    IMPLICIT = 2
    IMPLICITFAST = 3
    DISCRETE = 4


class ConeType(enum.IntEnum):
    """Friction cones of contacts: pyramidal (linearised) or elliptic."""

    PYRAMIDAL = 0
    ELLIPTIC = 1


class SolverType(enum.IntEnum):
    """Constraint solvers selectable with ``Option.solver``."""

    PGS = 0
    CG = 1
    NEWTON = 2


class TendonType(enum.IntEnum):
    """Tendon kinds: fixed (linear in joint positions) or spatial (a path through sites and wrap objects)."""

    FIXED = 0
    SPATIAL = 1


class WrapType(enum.IntEnum):
    """Elements a tendon path is made of."""

    NONE = 0
    JOINT = 1
    PULLEY = 2
    SITE = 3
    SPHERE = 4
    CYLINDER = 5
    SPOOL = 6


class TrnType(enum.IntEnum):
    """What an actuator transmits its force to (``actuator_trntype``)."""

    JOINT = 0
    JOINTINPARENT = 1
    SLIDERCRANK = 2
    TENDON = 3
    SITE = 4
    BODY = 5
    SO3 = 6
    UNDEFINED = 1000


class DynType(enum.IntEnum):
    """Activation dynamics of an actuator (``actuator_dyntype``)."""

    NONE = 0
    INTEGRATOR = 1
    FILTER = 2
    FILTEREXACT = 3
    MUSCLE = 4
    DCMOTOR = 5
    PID = 6
    USER = 7


class GainType(enum.IntEnum):
    """Gain law of an actuator (``actuator_gaintype``)."""

    FIXED = 0
    AFFINE = 1
    MUSCLE = 2
    DCMOTOR = 3
    SO3 = 4
    PID = 5
    USER = 6


class BiasType(enum.IntEnum):
    """Bias law of an actuator (``actuator_biastype``)."""

    NONE = 0
    AFFINE = 1
    MUSCLE = 2
    DCMOTOR = 3
    SO3 = 4
    USER = 5


class CamLightType(enum.IntEnum):
    """How a camera or a light follows the model (``cam_mode``, ``light_mode``)."""

    FIXED = 0
    TRACK = 1
    TRACKCOM = 2
    TARGETBODY = 3
    TARGETBODYCOM = 4


class SensorType(enum.IntEnum):
    """Sensor kinds (``sensor_type``)."""

    TOUCH = 0
    ACCELEROMETER = 1
    VELOCIMETER = 2
    GYRO = 3
    FORCE = 4
    TORQUE = 5
    MAGNETOMETER = 6
    RANGEFINDER = 7
    CAMPROJECTION = 8
    JOINTPOS = 9
    JOINTVEL = 10
    TENDONPOS = 11
    TENDONVEL = 12
    ACTUATORPOS = 13
    ACTUATORVEL = 14
    ACTUATORFRC = 15
    JOINTACTFRC = 16
    TENDONACTFRC = 17
    BALLQUAT = 18
    BALLANGVEL = 19
    JOINTLIMITPOS = 20
    JOINTLIMITVEL = 21
    JOINTLIMITFRC = 22
    TENDONLIMITPOS = 23
    TENDONLIMITVEL = 24
    TENDONLIMITFRC = 25
    FRAMEPOS = 26
    FRAMEQUAT = 27
    FRAMEXAXIS = 28
    FRAMEYAXIS = 29
    FRAMEZAXIS = 30
    FRAMELINVEL = 31
    FRAMEANGVEL = 32
    FRAMELINACC = 33
    FRAMEANGACC = 34
    SUBTREECOM = 35
    SUBTREELINVEL = 36
    SUBTREEANGMOM = 37
    INSIDESITE = 38
    GEOMDIST = 39
    GEOMNORMAL = 40
    GEOMFROMTO = 41
    CONTACT = 42
    E_POTENTIAL = 43
    E_KINETIC = 44
    CLOCK = 45
    TACTILE = 46
    PLUGIN = 47
    USER = 48


class ObjType(enum.IntEnum):
    """Model element kinds, as used by names, sensors and equality constraints (``*_objtype``)."""

    UNKNOWN = 0
    BODY = 1
    XBODY = 2
    JOINT = 3
    DOF = 4
    GEOM = 5
    SITE = 6
    CAMERA = 7
    LIGHT = 8
    FLEX = 9
    MESH = 10
    SKIN = 11
    HFIELD = 12
    TEXTURE = 13
    MATERIAL = 14
    PAIR = 15
    EXCLUDE = 16
    EQUALITY = 17
    TENDON = 18
    ACTUATOR = 19
    SENSOR = 20
    NUMERIC = 21
    TEXT = 22
    TUPLE = 23
    KEY = 24
    PLUGIN = 25
    NOBJECT = 26
    FRAME = 100
    DEFAULT = 101
    MODEL = 102


class EqType(enum.IntEnum):
    """Equality constraint kinds (``eq_type``)."""

    CONNECT = 0
    WELD = 1
    JOINT = 2
    TENDON = 3
    FLEX = 4
    FLEXVERT = 5
    FLEXSTRAIN = 6
    DISTANCE = 7


class ConstraintType(enum.IntEnum):
    """Kinds of rows in the assembled constraint system (``efc_type``)."""

    EQUALITY = 0
    FRICTION_DOF = 1
    FRICTION_TENDON = 2
    LIMIT_JOINT = 3
    LIMIT_TENDON = 4
    CONTACT_FRICTIONLESS = 5
    CONTACT_PYRAMIDAL = 6
    CONTACT_ELLIPTIC = 7


class GeomType(enum.IntEnum):
    """Geometric shapes of geoms (``geom_type``); the values from ``ARROW`` on are drawing
    shapes, and ``NONE`` means no geom."""

    PLANE = 0
    HFIELD = 1
    SPHERE = 2
    CAPSULE = 3
    ELLIPSOID = 4
    CYLINDER = 5
    BOX = 6
    MESH = 7
    SDF = 8
    NGEOMTYPES = 9
    ARROW = 100
    ARROW1 = 101
    ARROW2 = 102
    LINE = 103
    LINEBOX = 104
    FLEX = 105
    SKIN = 106
    LABEL = 107
    TRIANGLE = 108
    DISC = 109
    NONE = 1001


def _real_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("dtype must be float32 or float64")
    return dtype


def _readonly(array):
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "biuf":
        raise TypeError("expected a real numeric or boolean ndarray")
    if array.flags.writeable:
        array = array.copy()
        array.flags.writeable = False
    return array


@dataclasses.dataclass(frozen=True)
class Option:
    """Global physics options of a model (MuJoCo ``mjOption``), frozen; vector fields are read-only arrays.

    Attributes
    ----------
    timestep : float
        Time step of one ``Sim.step``, seconds.
    impratio : float
        Ratio of frictional to normal constraint impedance for elliptic friction cones.
    tolerance : float
        Main solver tolerance: the solver stops when the relative cost improvement falls below it.
    ls_tolerance : float
        Line search tolerance of the CG and Newton solvers.
    noslip_tolerance : float
        Tolerance of the no-slip solver.
    ccd_tolerance : float
        Tolerance of convex collision detection.
    sleep_tolerance : float
        Velocity tolerance below which a body may go to sleep (with ``EnableBit.SLEEP``).
    gravity : ndarray, shape (3,)
        Gravitational acceleration, m/s^2.
    wind : ndarray, shape (3,)
        Velocity of the surrounding medium, m/s.
    magnetic : ndarray, shape (3,)
        Global magnetic flux, read by magnetometers.
    density : float
        Density of the surrounding medium, kg/m^3.
    viscosity : float
        Viscosity of the surrounding medium, Pa s.
    o_margin : float
        Contact margin used instead of the geoms' own when ``EnableBit.OVERRIDE`` is set.
    o_solref : ndarray, shape (2,)
        Contact ``solref`` used with ``EnableBit.OVERRIDE``.
    o_solimp : ndarray, shape (5,)
        Contact ``solimp`` used with ``EnableBit.OVERRIDE``.
    o_friction : ndarray, shape (5,)
        Contact friction (tangential, tangential, torsional, rolling, rolling) used with ``EnableBit.OVERRIDE``.
    integrator : IntegratorType
        Time integrator.
    cone : ConeType
        Friction cone of contacts.
    jacobian : int
        Constraint Jacobian layout: 0 dense, 1 sparse, 2 automatic (sparse when ``nv >= 60``).
    solver : SolverType
        Constraint solver.
    iterations : int
        Maximum iterations of the constraint solver.
    ls_iterations : int
        Maximum line search iterations of the CG and Newton solvers.
    noslip_iterations : int
        Iterations of the no-slip solver; 0 turns it off.
    ccd_iterations : int
        Maximum iterations of convex collision detection.
    disableflags : int
        Bit set of :class:`DisableBit`.
    enableflags : int
        Bit set of :class:`EnableBit`.
    disableactuator : int
        Bit set of actuator groups that are switched off.
    sdf_initpoints : int
        Starting points of signed-distance-field collision.
    sdf_iterations : int
        Iterations of signed-distance-field collision.
    fricmix : int
        How the friction of two geoms of equal priority combines: 0 the maximum, 1 the geometric mean,
        2 the minimum.
    solmix : int
        How ``solref`` and ``solimp`` of two geoms of equal priority combine: 0 the mean (the element-wise
        minimum when a ``solref`` is not positive), 1 a stiffness-weighted mix with the harmonic mean of the
        first two ``solimp`` values.

    Raises
    ------
    ValueError
        A vector field has the wrong shape.
    """

    timestep: float = 0.002
    impratio: float = 1.0
    tolerance: float = 1e-8
    ls_tolerance: float = 0.01
    noslip_tolerance: float = 1e-6
    ccd_tolerance: float = 1e-6
    sleep_tolerance: float = 0.001
    gravity: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))
    wind: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(3))
    magnetic: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.0, -0.5, 0.0]))
    density: float = 0.0
    viscosity: float = 0.0
    o_margin: float = 0.0
    o_solref: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.02, 1.0]))
    o_solimp: np.ndarray = dataclasses.field(default_factory=lambda: np.array([0.9, 0.95, 0.001, 0.5, 2.0]))
    o_friction: np.ndarray = dataclasses.field(default_factory=lambda: np.array([1.0, 1.0, 0.005, 0.0001, 0.0001]))
    integrator: int = IntegratorType.EULER
    cone: int = ConeType.PYRAMIDAL
    jacobian: int = 2
    solver: int = SolverType.NEWTON
    iterations: int = 100
    ls_iterations: int = 50
    noslip_iterations: int = 0
    ccd_iterations: int = 35
    disableflags: int = 0
    enableflags: int = 0
    disableactuator: int = 0
    sdf_initpoints: int = 40
    sdf_iterations: int = 10
    fricmix: int = 0
    solmix: int = 0

    def __post_init__(self):
        for name, length in (
            ("gravity", 3),
            ("wind", 3),
            ("magnetic", 3),
            ("o_solref", 2),
            ("o_solimp", 5),
            ("o_friction", 5),
        ):
            array = np.asarray(getattr(self, name))
            if array.shape != (length,):
                raise ValueError(f"{name} must have shape ({length},)")
            object.__setattr__(self, name, _readonly(array))


@dataclasses.dataclass(frozen=True)
class Model:
    """The static model of a simulation: options, sizes and arrays, read-only and in one float dtype.

    ``ns.Sim`` builds it from a compiled MuJoCo model; the step stages and the operators read it. Attribute
    access falls through to two tables: ``model.nv`` reads ``sizes["nv"]`` and ``model.geom_size`` reads
    ``arrays["geom_size"]``.

    Attributes
    ----------
    opt : Option
        Global physics options; its float arrays are cast to ``dtype``.
    sizes : Mapping[str, int]
        Element counts by MuJoCo name (``nq``, ``nv``, ``ngeom``, ...), read-only.
    arrays : Mapping[str, ndarray]
        Model arrays by MuJoCo name (``body_mass``, ``geom_size``, ...), read-only; float arrays are cast to
        ``dtype``. ``names`` holds the raw name buffer.
    stat : Mapping[str, Any]
        Model statistics: ``meaninertia``, ``meanmass``, ``meansize``, ``extent`` and ``center``.
    dtype : numpy.dtype
        float32 or float64.

    Raises
    ------
    TypeError
        ``dtype`` is not float32 or float64, or an array is not a real numeric or boolean array.
    """

    opt: Option
    sizes: Mapping[str, int]
    arrays: Mapping[str, np.ndarray]
    stat: Mapping[str, Any]
    dtype: Any

    def __post_init__(self):
        object.__setattr__(self, "dtype", _real_dtype(self.dtype))

        def normalize(value):
            if isinstance(value, np.ndarray):
                if value.dtype.kind == "f" and value.dtype != self.dtype:
                    value = value.astype(self.dtype)
                return _readonly(value)
            return value

        object.__setattr__(
            self,
            "opt",
            dataclasses.replace(
                self.opt,
                **{field.name: normalize(getattr(self.opt, field.name)) for field in dataclasses.fields(self.opt)},
            ),
        )
        object.__setattr__(self, "sizes", MappingProxyType(dict(self.sizes)))
        object.__setattr__(
            self, "arrays", MappingProxyType({name: normalize(_readonly(value)) for name, value in self.arrays.items()})
        )
        object.__setattr__(
            self, "stat", MappingProxyType({name: normalize(value) for name, value in self.stat.items()})
        )
        object.__setattr__(self, "_tables", {})
        object.__setattr__(self, "_casts", {})
        object.__setattr__(self, "_lock", RLock())

    def __getattr__(self, name):
        for mapping_name in ("sizes", "arrays"):
            mapping = object.__getattribute__(self, mapping_name)
            if name in mapping:
                return mapping[name]
        raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")

    def cast(self, dtype):
        """Return this model with every float array in another dtype; the cast is made once and kept.

        Parameters
        ----------
        dtype : dtype-like
            float32 or float64.

        Returns
        -------
        Model
            ``self`` when the dtype already matches, otherwise the cached cast.

        Raises
        ------
        TypeError
            ``dtype`` is not float32 or float64.
        """
        dtype = _real_dtype(dtype)
        if dtype == self.dtype:
            return self
        with self._lock:
            if dtype not in self._casts:
                self._casts[dtype] = Model(
                    opt=self.opt,
                    sizes=self.sizes,
                    arrays=self.arrays,
                    stat=self.stat,
                    dtype=dtype,
                )
            return self._casts[dtype]

    def cache(self, key: Hashable, fn: Callable[[], Any]):
        """Return a value derived from this model, computing it on first use and keeping it on the model.

        Parameters
        ----------
        key : Hashable
            Names the value; the same key returns the same object.
        fn : callable
            Called without arguments to compute the value the first time ``key`` is asked for.

        Returns
        -------
        Any
            The kept value.
        """
        with self._lock:
            if key not in self._tables:
                self._tables[key] = fn()
            return self._tables[key]


@dataclasses.dataclass(frozen=True)
class Data:
    """Base class of a batched state: one read-only field per array, the environment axis first.

    Subclasses made by :func:`make_data_class` add the array fields.

    Attributes
    ----------
    nenv : int
        Number of environments; every array field has this leading length (``time`` has shape ``(nenv,)``).
    dtype : numpy.dtype
        float32 or float64; every float array field has this dtype.

    Raises
    ------
    TypeError
        ``nenv`` is not an integer, ``dtype`` is not float32 or float64, or a field is not a real numeric or
        boolean array of that dtype.
    ValueError
        ``nenv`` is negative or a field does not start with the environment axis.
    """

    nenv: int
    dtype: Any

    def __post_init__(self):
        if isinstance(self.nenv, (bool, np.bool_)) or not isinstance(self.nenv, (int, np.integer)):
            raise TypeError("nenv must be an integer")
        if self.nenv < 0:
            raise ValueError("nenv must be nonnegative")
        object.__setattr__(self, "dtype", _real_dtype(self.dtype))
        for field in dataclasses.fields(self):
            if field.name in ("nenv", "dtype"):
                continue
            array = getattr(self, field.name)
            if not isinstance(array, np.ndarray) or array.dtype.kind not in "biuf":
                raise TypeError(f"{field.name} must be a real numeric or boolean ndarray")
            if array.dtype.kind == "f" and array.dtype != self.dtype:
                raise TypeError(f"{field.name} dtype must equal {self.dtype}")
            if array.ndim == 0 or array.shape[0] != self.nenv:
                raise ValueError(f"{field.name} must have leading environment axis of length {self.nenv}")
            if field.name == "time" and array.shape != (self.nenv,):
                raise ValueError("time must have shape (nenv,)")

    def replace(self, **kwargs):
        """Return a copy with some fields replaced, checked like a new instance.

        Parameters
        ----------
        **kwargs
            Field names and their new values.

        Returns
        -------
        Data
            A new instance of the same class.
        """
        return dataclasses.replace(self, **kwargs)


def make_data_class(field_names: Iterable[str]):
    """Make a frozen :class:`Data` subclass with one array field per name.

    Parameters
    ----------
    field_names : iterable of str
        The array field names, in order.

    Returns
    -------
    type
        A dataclass named ``DataFields`` whose constructor takes ``nenv``, ``dtype`` and every field.

    Raises
    ------
    TypeError
        A name is not a string.
    ValueError
        Names repeat, start with ``_`` or shadow a member of :class:`Data`.
    """
    names = tuple(field_names)
    if any(not isinstance(name, str) for name in names):
        raise TypeError("field names must be strings")
    if len(set(names)) != len(names) or any(
        name.startswith("_") or hasattr(Data, name) or name in {"nenv", "dtype"} for name in names
    ):
        raise ValueError("field names must be unique and must not shadow Data members")
    return dataclasses.make_dataclass(
        "DataFields",
        [(name, np.ndarray) for name in names],
        bases=(Data,),
        frozen=True,
        namespace={"__module__": __name__},
    )


@dataclasses.dataclass(frozen=True)
class Binding:
    """What one stage of the simulation step reads and writes.

    Attributes
    ----------
    segment : str
        Name of the stage.
    reads : tuple of str
        State and model fields the stage reads.
    writes : tuple of str
        State fields the stage writes.
    calls : tuple of str
        Other stages it runs inside itself, by name.
    sensor_types : tuple of SensorType
        Sensor kinds the stage computes, for sensor stages.
    """

    segment: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    calls: tuple[str, ...] = ()
    sensor_types: tuple[SensorType, ...] = ()
