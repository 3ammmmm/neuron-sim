"""Reset policies: the values a reset writes into the environments it restarts.

``Sim.reset(env_ids, policy=...)`` first builds the start state of every selected environment (the model
start, a keyframe, or the ``qpos`` / ``qvel`` given to the call) and then hands it to a policy, which returns
new values. The policies here randomize scalar joints and free bodies, move free root bodies, draw saved
states from a bank, add per-joint noise, or chain other policies::

    import numpy as np
    import neuron_sim as ns

    sim = ns.Sim(ns.asset("arm"), nenv=16, device="cpu")
    ids = np.arange(16)
    sim.reset(ids, policy=ns.reset.JointUniform(pos=0.1, vel=0.1, seed=3))

    saved = sim.read("qpos", "qvel")
    sim.reset(ids, policy=ns.reset.Chain(
        ns.reset.StateBank(saved["qpos"], saved["qvel"], seed=3),
        ns.reset.JointUniform(pos=0.02, seed=4),
    ))

The policy protocol
-------------------
A policy is any callable with the signature of :class:`Policy`::

    policy(sim, env_ids, start, episodes) -> dict

- ``env_ids``: the environments being reset, an integer array.
- ``start``: ``{"qpos", "qvel", "act"}``, arrays of shape ``(len(env_ids), ...)`` in the Sim dtype. A policy
  never changes them; it returns new arrays.
- ``episodes``: a uint32 array, ``episodes[i]`` being the number of earlier resets of ``env_ids[i]``.
- The result holds some of ``"qpos"``, ``"qvel"`` and ``"act"``, with the same shapes and dtype. Fields left
  out keep their start values.

Random draws
------------
Draws are made on the host from a counter-based Philox stream addressed by (seed, channel, environment id,
episode, sample index). The same seed, environment id and episode therefore give the same values on every
device, whatever the order of ``env_ids``, and the next episode of an environment gives new values. Each
policy draws on its own channel, so two policies with the same seed do not repeat each other:

- :class:`JointUniform` uses channel ``0x4A4F494E``; sample ``j`` of a row is the position draw of selected
  joint ``j`` and sample ``J + j`` its velocity draw.
- :class:`FreeBody` uses channel ``0x46524545 + joint id`` (modulo 2**32) for each free joint, 12 samples per
  joint and row.
- :class:`StateBank` uses channel ``0x42414E4B``, one sample per row.
- :class:`InitialNoise` hashes (seed, environment id, episode, joint) instead of drawing from the stream.
- :class:`RigidTransform` draws nothing.

The episode is the Sim's reset count of the row. Reset counts belong to one Sim and are not part of a saved
state: ``Sim.restore`` and ``Sim.set_state`` keep the counts of the Sim they restore into, and ``Sim.fork`` and
``ns.load`` copy the counts of the Sim they are called on. A Sim resumed from a file therefore does not repeat
the reset draws the saved Sim would have made. To get the same draws after a resume, give the policy its own
episode numbers, for example by wrapping it::

    def resumed(sim, env_ids, start, episodes):
        return policy(sim, env_ids, start, my_episodes[env_ids])
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np

from neuron_sim.types import JointType

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import ArrayLike

    from neuron_sim.sim import Sim

    Selection = str | int | Sequence[str | int] | None

__all__ = ["Policy", "JointUniform", "FreeBody", "RigidTransform", "StateBank", "InitialNoise", "Chain"]

_JOINT_CHANNEL = np.uint32(0x4A4F494E)
"""Stream channel of :class:`JointUniform` ("JOIN")."""

_FREE_BODY_CHANNEL = np.uint32(0x46524545)
"""First stream channel of :class:`FreeBody` ("FREE"); free joint ``j`` draws on this plus ``j``."""

_BANK_CHANNEL = np.uint32(0x42414E4B)
"""Stream channel of :class:`StateBank` ("BANK")."""

_FIELDS = ("qpos", "qvel", "act")
_SCALAR_JOINTS = (int(JointType.HINGE), int(JointType.SLIDE))
_FREE_JOINTS = (int(JointType.FREE),)


class Policy(Protocol):
    """What ``Sim.reset(policy=...)`` calls: any callable with this signature is a reset policy."""

    def __call__(self, sim: Sim, env_ids: np.ndarray, start: Mapping[str, np.ndarray],
                 episodes: np.ndarray) -> dict[str, np.ndarray]:
        """Return new start values for the rows being reset.

        Parameters
        ----------
        sim : Sim
            The Sim being reset; a policy reads its model and names, never its state.
        env_ids : numpy.ndarray
            The environments being reset, integers.
        start : mapping of str to numpy.ndarray
            ``"qpos"``, ``"qvel"`` and ``"act"`` that the reset would store, ``(len(env_ids), ...)`` in the
            Sim dtype. Read-only.
        episodes : numpy.ndarray
            uint32 ``(len(env_ids),)``: how many times each environment was reset before.

        Returns
        -------
        dict of str to numpy.ndarray
            New arrays for some of ``"qpos"``, ``"qvel"`` and ``"act"``, with the shapes and dtype of
            ``start``.
        """
        ...


# ------------------------------------------------------------------------------------------- argument checks


def _seed(seed: Any) -> int:
    """Return ``seed`` as an int after checking that it is a uint32 value."""
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise InvalidTypeError(f"seed must be an integer in [0, 2**32), got {type(seed).__name__}")
    if not 0 <= seed <= 0xFFFFFFFF:
        raise InvalidArgumentError(f"seed must be in [0, 2**32), got {seed}")
    return int(seed)


def _real(value: Any, label: str) -> np.ndarray:
    """Return a read-only float64 copy of ``value``, refusing non-numbers and non-finite entries."""
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError
    try:
        array = np.array(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise InvalidTypeError(f"{label} must be real numbers") from error
    if not np.isfinite(array).all():
        raise InvalidArgumentError(f"{label} must be finite")
    array.setflags(write=False)
    return array


def _spread(value: Any, label: str, width: int | None = None) -> np.ndarray:
    """Check a half-width (scalar or ``(n,)``) or ``(n, 2)`` offset ranges; return them as float64."""
    from neuron_sim.errors import InvalidArgumentError, ShapeError
    array = _real(value, label)
    if array.ndim <= 1:
        if np.any(array < 0):
            raise InvalidArgumentError(f"{label} half-widths must be nonnegative")
    elif array.ndim == 2 and array.shape[1] == 2:
        if np.any(array[:, 0] > array[:, 1]):
            raise InvalidArgumentError(f"{label} ranges must have low <= high")
    else:
        raise ShapeError(f"{label} must be a half-width, a vector of half-widths or (n, 2) ranges, "
                         f"got shape {array.shape}")
    if width is not None:
        _bounds(array, width, label)
    return array


def _bounds(spread: np.ndarray, count: int, label: str) -> np.ndarray:
    """Return the ``(count, 2)`` [low, high] offsets of a checked spread."""
    from neuron_sim.errors import ShapeError
    if spread.ndim == 0 or spread.shape == (count,):
        half = np.broadcast_to(spread, (count,))
        return np.stack((-half, half), axis=-1)
    if spread.shape == (count, 2):
        return np.array(spread)
    raise ShapeError(f"{label} must be a scalar or have shape ({count},) or ({count}, 2), got {spread.shape}")


def _vector(value: Any, width: int, label: str) -> np.ndarray:
    """Check a shared ``(width,)`` or per-row ``(n, width)`` vector; return it as float64."""
    from neuron_sim.errors import ShapeError
    array = _real(value, label)
    if array.ndim not in (1, 2) or array.shape[-1] != width:
        raise ShapeError(f"{label} must have shape ({width},) or (len(env_ids), {width}), got {array.shape}")
    return array


def _selection(items: Any, label: str) -> tuple[str | int, ...] | None:
    """Return names or ids as a tuple (``None`` stays ``None``), refusing other types and empty selections."""
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError
    if items is None:
        return None
    if isinstance(items, (str, Integral)) and not isinstance(items, (bool, np.bool_)):
        items = (items,)
    try:
        items = tuple(items)
    except TypeError:
        raise InvalidTypeError(f"{label} must be names or integer ids") from None
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (str, Integral)):
            raise InvalidTypeError(f"{label} must be names or integer ids, got {item!r}")
    if not items:
        raise InvalidArgumentError(f"{label} must select at least one element")
    return tuple(str(item) if isinstance(item, str) else int(item) for item in items)


# ----------------------------------------------------------------------------------------------------- names


def _lookup(sim: Sim, names: tuple[str, ...], kind: str, name: str) -> int:
    """Return the id of a named element, from the model name table or else from ``sim.mjmodel``."""
    from neuron_sim.errors import UnknownNameError, unknown
    if name and name in names:
        return names.index(name)
    mjmodel = sim.mjmodel
    if not any(names) and mjmodel is not None:
        try:
            return int(getattr(mjmodel, kind)(name).id)
        except (KeyError, ValueError, TypeError):
            pass
    raise UnknownNameError(unknown(kind, name, [item for item in names if item]))


def _resolve(sim: Sim, items: tuple[str | int, ...], kind: str, count: int) -> np.ndarray:
    """Return the distinct ids of ``kind`` elements named or numbered by ``items``."""
    from neuron_sim.errors import InvalidArgumentError, OutOfRangeError
    names = sim.names(kind)
    ids = []
    for item in items:
        if isinstance(item, str):
            ids.append(_lookup(sim, names, kind, item))
        elif 0 <= item < count:
            ids.append(item)
        else:
            raise OutOfRangeError(f"{kind} id {item} out of range; the model has {count}")
    ids = np.asarray(ids, dtype=np.intp)
    if np.unique(ids).size != ids.size:
        raise InvalidArgumentError(f"{kind}s are selected more than once: {list(items)}")
    return ids


def _joints(sim: Sim, selection: tuple[str | int, ...] | None, types: tuple[int, ...], what: str,
            label: str) -> np.ndarray:
    """Return the selected joint ids, or every joint of ``types`` when nothing is selected."""
    from neuron_sim.errors import InvalidArgumentError
    model = sim._model
    kinds = np.asarray(model.jnt_type)
    if selection is None:
        ids = np.flatnonzero(np.isin(kinds, types)).astype(np.intp)
        if not ids.size:
            raise InvalidArgumentError(f"{label}: the model has no {what} joints")
        return ids
    ids = _resolve(sim, selection, "joint", int(model.njnt))
    names = sim.names("joint")
    wrong = [names[index] if index < len(names) and names[index] else str(index)
             for index in ids[~np.isin(kinds[ids], types)]]
    if wrong:
        raise InvalidArgumentError(f"{label}: joints {', '.join(wrong)} are not {what} joints")
    return ids


# --------------------------------------------------------------------------------------------------- request


class _Request(NamedTuple):
    ids: np.ndarray
    episodes: np.ndarray
    state: dict[str, np.ndarray]


def _request(sim: Sim, env_ids: Any, start: Any, episodes: Any, fields: tuple[str, ...], label: str) -> _Request:
    """Check the arguments of a policy call and return them as arrays."""
    from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, OutOfRangeError, ShapeError
    ids = np.asarray(env_ids)
    if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
        raise InvalidTypeError(f"{label}: env_ids must be a one-dimensional integer array")
    if np.any(ids < 0) or np.any(ids >= sim.nenv):
        raise OutOfRangeError(f"{label}: env_ids out of range; nenv is {sim.nenv}")
    counts = np.asarray(episodes)
    if counts.shape != ids.shape:
        raise ShapeError(f"{label}: episodes must have shape {ids.shape}, got {counts.shape}")
    if counts.size and counts.dtype.kind not in "iu":
        raise InvalidTypeError(f"{label}: episodes must be integers")
    if np.any(counts < 0) or np.any(counts > 0xFFFFFFFF):
        raise InvalidArgumentError(f"{label}: episodes must be uint32 values")
    if not isinstance(start, Mapping):
        raise InvalidTypeError(f"{label}: start must be a mapping of field name to array")
    model, dtype = sim._model, sim.dtype
    widths = {"qpos": int(model.nq), "qvel": int(model.nv), "act": int(model.na)}
    state = {}
    for name in fields:
        if name not in start:
            raise InvalidArgumentError(f"{label}: start has no {name!r}")
        value = start[name]
        if not isinstance(value, np.ndarray) or value.dtype != dtype:
            raise InvalidTypeError(f"{label}: start[{name!r}] must be a NumPy array with dtype {dtype}")
        if value.shape != (len(ids), widths[name]):
            raise ShapeError(f"{label}: start[{name!r}] must have shape {(len(ids), widths[name])}, "
                             f"got {value.shape}")
        state[name] = value
    return _Request(ids.astype(np.intp), counts.astype(np.uint32), state)


def _uniform(seed: int, channel: np.uint32, ids: np.ndarray, episodes: np.ndarray, size: int,
             dtype: np.dtype) -> np.ndarray:
    """Return ``(len(ids), size)`` samples in [0, 1) from sample index zero of each row's stream."""
    from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
    _, unit, _ = env_random_stream(seed, ids.astype(np.uint32), episodes, channel,
                                   np.zeros(len(ids), dtype=np.uint64), size=size, dtype=dtype.type)
    return unit


def _groups(columns: np.ndarray) -> list[np.ndarray]:
    """Return the row positions of ``columns`` split into groups of bitwise-equal rows."""
    data = np.ascontiguousarray(columns)
    if not len(data):
        return []
    keys = data.view(np.dtype((np.void, data.dtype.itemsize * data.shape[1]))).reshape(-1)
    _, inverse = np.unique(keys, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)


def _call(label: str, function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call a reference unit, turning its builtin errors into the package errors."""
    from neuron_sim.errors import Error, InvalidArgumentError, InvalidTypeError, OutOfRangeError
    try:
        return function(*args, **kwargs)
    except Error:
        raise
    except IndexError as error:
        raise OutOfRangeError(f"{label}: {error}") from error
    except TypeError as error:
        raise InvalidTypeError(f"{label}: {error}") from error
    except ValueError as error:
        raise InvalidArgumentError(f"{label}: {error}") from error


# -------------------------------------------------------------------------------------------------- policies


@dataclass(frozen=True, eq=False)
class JointUniform:
    """Uniform offsets on hinge and slide joints, drawn per environment and episode.

    Each selected joint starts at its start value plus a uniform offset; the same holds for its velocity.
    Positions of limited joints stay inside the joint range: the offset interval is cut to the range first.

    Example::

        policy = ns.reset.JointUniform(pos=0.1, vel=0.1, joints=["rh_WRJ2", "rh_WRJ1"], seed=3)
        sim.reset(policy=policy)

    Parameters
    ----------
    pos : float or array_like, optional
        Position offsets: a half-width ``h`` (offsets in ``[-h, h]``), one half-width per joint ``(J,)``, or
        ``(J, 2)`` [low, high] offset ranges. Radians for hinges, metres for slides. Default 0.
    vel : float or array_like, optional
        Velocity offsets, in the same forms. Default 0.
    joints : str, int or sequence of them, optional
        Joint names or ids; default every hinge and slide joint, in id order.
    seed : int, optional
        uint32 seed of the draws.

    Raises
    ------
    InvalidArgumentError
        A negative half-width, a range with low > high, a non-finite value or a bad seed (also a ValueError).
        When called: a selected joint that is not a hinge or slide, or a start position so far outside the
        joint range that the offset interval misses it.
    ShapeError
        ``pos`` or ``vel`` does not match the number of joints (also a ValueError).
    UnknownNameError
        When called: an unknown joint name (also a KeyError).
    """

    pos: ArrayLike = 0.0
    vel: ArrayLike = 0.0
    joints: Selection = None
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "pos", _spread(self.pos, "pos"))
        object.__setattr__(self, "vel", _spread(self.vel, "vel"))
        object.__setattr__(self, "joints", _selection(self.joints, "joints"))
        object.__setattr__(self, "seed", _seed(self.seed))
        if self.joints is not None:
            _bounds(self.pos, len(self.joints), "pos")
            _bounds(self.vel, len(self.joints), "vel")

    def __call__(self, sim: Sim, env_ids: np.ndarray, start: Mapping[str, np.ndarray],
                 episodes: np.ndarray) -> dict[str, np.ndarray]:
        """Return new ``qpos`` and ``qvel``: the selected hinge and slide joints moved by uniform draws.

        Parameters
        ----------
        sim : Sim
            The Sim being reset; the policy reads its model and names, never its state.
        env_ids : numpy.ndarray
            The environments being reset, a one-dimensional integer array.
        start : mapping of str to numpy.ndarray
            The start values; ``"qpos"`` and ``"qvel"`` are read, ``(len(env_ids), width)`` in the Sim dtype. Not
            changed.
        episodes : numpy.ndarray
            ``(len(env_ids),)`` uint32: how many times each environment was reset before.

        Returns
        -------
        dict of str to numpy.ndarray
            ``"qpos"`` and ``"qvel"``, new arrays shaped like ``start``.

        Raises
        ------
        InvalidTypeError, OutOfRangeError, ShapeError, InvalidArgumentError
            Arguments that break the :class:`Policy` protocol, joints that are not hinge or slide joints, or a model
            without such joints.
        """
        from neuron_sim.io.reset.joint_reset_sample.reference import joint_reset_sample
        ids, counts, state = _request(sim, env_ids, start, episodes, ("qpos", "qvel"), "JointUniform")
        model, dtype = sim._model, sim.dtype
        joints = _joints(sim, self.joints, _SCALAR_JOINTS, "hinge or slide", "JointUniform")
        count = len(joints)
        pos_range = _bounds(self.pos, count, "pos").astype(dtype)
        vel_range = _bounds(self.vel, count, "vel").astype(dtype)
        qpos, qvel = state["qpos"].copy(), state["qvel"].copy()
        if not len(ids):
            return {"qpos": qpos, "qvel": qvel}
        qadr = np.asarray(model.jnt_qposadr)[joints].astype(np.intp)
        dadr = np.asarray(model.jnt_dofadr)[joints].astype(np.intp)
        limited = np.asarray(model.jnt_limited)[joints].astype(bool)
        limits = np.asarray(model.jnt_range)[joints].astype(dtype)
        unit = _uniform(self.seed, _JOINT_CHANNEL, ids, counts, 2 * count, dtype)
        positions, velocities = qpos[:, qadr], qvel[:, dadr]
        # joint_reset_sample takes one shared start per call: call it once per distinct start.
        for rows in _groups(np.concatenate((positions, velocities), axis=1)):
            new_pos, new_vel, _ = _call(
                "JointUniform", joint_reset_sample, positions[rows], velocities[rows],
                qpos0=positions[rows[0]], qvel0=velocities[rows[0]], pos_range=pos_range, vel_range=vel_range,
                jnt_limited=limited, jnt_range=limits,
                pos_unit=np.ascontiguousarray(unit[rows, :count]), vel_unit=np.ascontiguousarray(unit[rows, count:]))
            qpos[rows[:, None], qadr] = new_pos
            qvel[rows[:, None], dadr] = new_vel
        return {"qpos": qpos, "qvel": qvel}


@dataclass(frozen=True, eq=False)
class FreeBody:
    """Uniform offsets on free joints, in the frame of each body's start pose.

    Each selected free body is moved by ``pos``, turned by a rotation vector drawn from ``rot``, and given
    extra linear velocity ``lin`` and angular velocity ``ang``. Offsets are drawn per axis, in the body's start
    frame: x, y and z are the body's own axes.

    Example::

        policy = ns.reset.FreeBody(pos=[0.05, 0.05, 0.0], rot=[0.0, 0.0, np.pi], seed=7)
        sim.reset(policy=policy)

    Parameters
    ----------
    pos : float or array_like, optional
        Translation offsets in metres: a half-width, three half-widths ``(3,)`` or ``(3, 2)`` ranges.
    rot : float or array_like, optional
        Rotation-vector offsets in radians, same forms.
    lin : float or array_like, optional
        Linear velocity offsets in m/s, same forms. They are added in world axes after rotating them by the
        start orientation.
    ang : float or array_like, optional
        Angular velocity offsets in rad/s, same forms, in the body frame.
    joints : str, int or sequence of them, optional
        Free joint names or ids; default every free joint. The same offsets apply to every selected joint;
        each joint draws its own samples.
    seed : int, optional
        uint32 seed of the draws.

    Raises
    ------
    InvalidArgumentError
        A negative half-width, a range with low > high, a non-finite value or a bad seed (also a ValueError).
        When called: a selected joint that is not free, or a repeated environment id with two episodes.
    ShapeError
        An offset argument is not a scalar, ``(3,)`` or ``(3, 2)`` (also a ValueError).
    UnknownNameError
        When called: an unknown joint name (also a KeyError).
    """

    pos: ArrayLike = 0.0
    rot: ArrayLike = 0.0
    lin: ArrayLike = 0.0
    ang: ArrayLike = 0.0
    joints: Selection = None
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("pos", "rot", "lin", "ang"):
            object.__setattr__(self, name, _spread(getattr(self, name), name, width=3))
        object.__setattr__(self, "joints", _selection(self.joints, "joints"))
        object.__setattr__(self, "seed", _seed(self.seed))

    def __call__(self, sim: Sim, env_ids: np.ndarray, start: Mapping[str, np.ndarray],
                 episodes: np.ndarray) -> dict[str, np.ndarray]:
        """Return new ``qpos`` and ``qvel``: the selected free joints placed and pushed by uniform draws.

        Parameters
        ----------
        sim : Sim
            The Sim being reset; the policy reads its model and names, never its state.
        env_ids : numpy.ndarray
            The environments being reset, a one-dimensional integer array.
        start : mapping of str to numpy.ndarray
            The start values; ``"qpos"`` and ``"qvel"`` are read, ``(len(env_ids), width)`` in the Sim dtype. Not
            changed.
        episodes : numpy.ndarray
            ``(len(env_ids),)`` uint32: how many times each environment was reset before.

        Returns
        -------
        dict of str to numpy.ndarray
            ``"qpos"`` and ``"qvel"``, new arrays shaped like ``start``.

        Raises
        ------
        InvalidTypeError, OutOfRangeError, ShapeError, InvalidArgumentError
            Arguments that break the :class:`Policy` protocol, joints that are not free joints, a model without free
            joints, or a repeated environment id with
            two episode counts.
        """
        from neuron_sim.errors import InvalidArgumentError
        from neuron_sim.io.randomization.free_body_randomization.reference import free_body_randomization
        ids, counts, state = _request(sim, env_ids, start, episodes, ("qpos", "qvel"), "FreeBody")
        model, dtype = sim._model, sim.dtype
        joints = _joints(sim, self.joints, _FREE_JOINTS, "free", "FreeBody")
        count = len(joints)
        qpos, qvel = state["qpos"].copy(), state["qvel"].copy()
        if not len(ids):
            return {"qpos": qpos, "qvel": qvel}
        # free_body_randomization orders the four groups as translation, rotation, linear, angular.
        groups = np.stack([_bounds(getattr(self, name), 3, name) for name in ("pos", "rot", "lin", "ang")])
        ranges = np.broadcast_to(groups, (count, 4, 3, 2)).astype(dtype)
        enabled = np.ones((count, 4, 3), dtype=bool)
        channels = ((np.uint64(_FREE_BODY_CHANNEL) + joints.astype(np.uint64)) % np.uint64(2**32)).astype(np.uint32)
        qadr = np.asarray(model.jnt_qposadr)[joints].astype(np.intp)
        dadr = np.asarray(model.jnt_dofadr)[joints].astype(np.intp)
        pos_cols = (qadr[:, None] + np.arange(7)).reshape(-1)
        vel_cols = (dadr[:, None] + np.arange(6)).reshape(-1)
        # The unit takes one shared start per call and unique environment ids: group by start, then by id.
        for rows in _groups(np.concatenate((qpos[:, pos_cols], qvel[:, vel_cols]), axis=1)):
            unique, first, inverse = np.unique(ids[rows], return_index=True, return_inverse=True)
            inverse = np.asarray(inverse).reshape(-1)
            if np.any(counts[rows] != counts[rows[first]][inverse]):
                raise InvalidArgumentError("FreeBody: a repeated environment id must have one episode")
            pick = rows[first]
            new_pos, new_vel, _, _ = _call(
                "FreeBody", free_body_randomization, qpos[pick], qvel[pick],
                qpos0=qpos[pick[0]].copy(), qvel0=qvel[pick[0]].copy(), jnt_qposadr=qadr, jnt_dofadr=dadr,
                joint_ids=channels, seed=self.seed, env_ids=unique.astype(np.uint32), episodes=counts[pick],
                counts=np.zeros((len(pick), count), dtype=np.uint64), ranges=ranges, enabled=enabled)
            qpos[rows[:, None], pos_cols] = new_pos[inverse][:, pos_cols]
            qvel[rows[:, None], vel_cols] = new_vel[inverse][:, vel_cols]
        return {"qpos": qpos, "qvel": qvel}


@dataclass(frozen=True, eq=False)
class RigidTransform:
    """Move free root bodies by a rigid transform: the same pose change for every selected body.

    Every selected body is turned by ``rotation`` about ``pivot`` and then shifted by ``translation``; its
    velocity is turned with it, then ``linear`` and the spin ``angular`` are added. Nothing is random: give
    per-environment values to move each environment differently.

    Example::

        quarter = np.array([np.cos(np.pi / 8), 0.0, 0.0, np.sin(np.pi / 8)])     # 45 degrees about z
        policy = ns.reset.RigidTransform(rotation=quarter, translation=[0.0, 0.0, 0.1], bodies=["box"])
        sim.reset(policy=policy)

    Parameters
    ----------
    rotation : array_like
        wxyz quaternion, shared ``(4,)`` or per environment ``(len(env_ids), 4)``. It is normalized.
    translation : array_like
        World shift in metres, ``(3,)`` or ``(len(env_ids), 3)``.
    bodies : str, int or sequence of them, optional
        Names or ids of free root bodies; default every body with a free joint.
    pivot : array_like, optional
        World point the rotation turns about, ``(3,)`` or ``(len(env_ids), 3)``; default the origin.
    linear : array_like, optional
        Added world linear velocity, same forms; default zero.
    angular : array_like, optional
        Added world angular velocity, same forms; default zero.

    Raises
    ------
    InvalidArgumentError
        A non-finite value or a zero quaternion (also a ValueError). When called: a selected body that is not
        a free root body.
    ShapeError
        A value has the wrong width, or its rows do not match ``env_ids`` when called (also a ValueError).
    UnknownNameError
        When called: an unknown body name (also a KeyError).
    """

    rotation: ArrayLike
    translation: ArrayLike
    bodies: Selection = None
    pivot: ArrayLike | None = None
    linear: ArrayLike | None = None
    angular: ArrayLike | None = None

    def __post_init__(self) -> None:
        from neuron_sim.errors import InvalidArgumentError
        rotation = _vector(self.rotation, 4, "rotation")
        if np.any(np.all(rotation == 0, axis=-1)):
            raise InvalidArgumentError("rotation must be a nonzero quaternion")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", _vector(self.translation, 3, "translation"))
        for name in ("pivot", "linear", "angular"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None else _vector(value, 3, name))
        object.__setattr__(self, "bodies", _selection(self.bodies, "bodies"))

    def __call__(self, sim: Sim, env_ids: np.ndarray, start: Mapping[str, np.ndarray],
                 episodes: np.ndarray) -> dict[str, np.ndarray]:
        """Return new ``qpos`` and ``qvel``: the selected free root bodies moved by the transform.

        Parameters
        ----------
        sim : Sim
            The Sim being reset; the policy reads its model and names, never its state.
        env_ids : numpy.ndarray
            The environments being reset, a one-dimensional integer array.
        start : mapping of str to numpy.ndarray
            The start values; ``"qpos"`` and ``"qvel"`` are read, ``(len(env_ids), width)`` in the Sim dtype. Not
            changed.
        episodes : numpy.ndarray
            ``(len(env_ids),)`` uint32: how many times each environment was reset before.

        Returns
        -------
        dict of str to numpy.ndarray
            ``"qpos"`` and ``"qvel"``, new arrays shaped like ``start``.

        Raises
        ------
        InvalidTypeError, OutOfRangeError, ShapeError, InvalidArgumentError
            Arguments that break the :class:`Policy` protocol, unknown or repeated bodies, bodies without a free joint,
            or per-environment values whose row
            count is not ``len(env_ids)``.
        """
        from neuron_sim.errors import ShapeError
        from neuron_sim.io.reset.rigid_scene_reset.reference import rigid_scene_reset
        ids, _, state = _request(sim, env_ids, start, episodes, ("qpos", "qvel"), "RigidTransform")
        model, dtype = sim._model, sim.dtype
        bodies = None if self.bodies is None else _resolve(sim, self.bodies, "body", int(model.nbody))
        if not len(ids):
            return {"qpos": state["qpos"].copy(), "qvel": state["qvel"].copy()}
        values = {}
        for name in ("rotation", "translation", "pivot", "linear", "angular"):
            value = getattr(self, name)
            if value is None:
                continue
            if value.ndim == 2 and len(value) != len(ids):
                raise ShapeError(f"RigidTransform: {name} has {len(value)} rows for {len(ids)} environments")
            values[name] = value.astype(dtype)
        new_pos, new_vel, _ = _call("RigidTransform", rigid_scene_reset, model, state["qpos"], state["qvel"],
                                    body_ids=bodies, **values)
        return {"qpos": new_pos, "qvel": new_vel}


@dataclass(frozen=True, eq=False)
class StateBank:
    """Start each environment from a saved state, drawn per environment and episode.

    Row ``b`` of the bank is drawn with probability ``weights[b] / sum(weights)``. ``qpos`` and ``qvel`` are
    replaced; ``act`` too when the bank holds it.

    Example::

        saved = sim.read("qpos", "qvel")                 # e.g. states collected from earlier rollouts
        policy = ns.reset.StateBank(saved["qpos"], saved["qvel"], seed=11)
        sim.reset(policy=policy)

    Parameters
    ----------
    qpos : array_like
        Saved positions ``(B, nq)``.
    qvel : array_like
        Saved velocities ``(B, nv)``.
    act : array_like, optional
        Saved actuator activations ``(B, na)``; default: activations keep their start values.
    weights : array_like, optional
        Nonnegative ``(B,)`` draw weights with a positive sum; default equal weights.
    seed : int, optional
        uint32 seed of the draws.

    Raises
    ------
    InvalidArgumentError
        Non-finite values, negative weights, weights that sum to zero or a bad seed (also a ValueError).
    ShapeError
        The bank arrays do not share their row count, or when called their widths do not match the model
        (also a ValueError).
    """

    qpos: ArrayLike
    qvel: ArrayLike
    act: ArrayLike | None = None
    weights: ArrayLike | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        from neuron_sim.errors import InvalidArgumentError, ShapeError
        qpos = _real(self.qpos, "qpos")
        if qpos.ndim != 2 or not len(qpos):
            raise ShapeError(f"qpos must be a (B, nq) bank with at least one row, got shape {qpos.shape}")
        size = len(qpos)
        object.__setattr__(self, "qpos", qpos)
        for name in ("qvel", "act"):
            value = getattr(self, name)
            if value is None:
                continue
            array = _real(value, name)
            if array.ndim != 2 or len(array) != size:
                raise ShapeError(f"{name} must have {size} rows like qpos, got shape {array.shape}")
            object.__setattr__(self, name, array)
        weights = _real(np.ones(size) if self.weights is None else self.weights, "weights")
        if weights.shape != (size,):
            raise ShapeError(f"weights must have shape ({size},), got {weights.shape}")
        if np.any(weights < 0) or not weights.sum() > 0:
            raise InvalidArgumentError("weights must be nonnegative with a positive sum")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "seed", _seed(self.seed))

    def __call__(self, sim: Sim, env_ids: np.ndarray, start: Mapping[str, np.ndarray],
                 episodes: np.ndarray) -> dict[str, np.ndarray]:
        """Return new ``qpos``, ``qvel`` and, with a saved ``act``, ``act``: one saved state drawn per row.

        Parameters
        ----------
        sim : Sim
            The Sim being reset; the policy reads its model and names, never its state.
        env_ids : numpy.ndarray
            The environments being reset, a one-dimensional integer array.
        start : mapping of str to numpy.ndarray
            The start values; ``"qpos"`` and ``"qvel"`` and ``"act"`` are read, ``(len(env_ids), width)`` in the Sim
            dtype. Not changed.
        episodes : numpy.ndarray
            ``(len(env_ids),)`` uint32: how many times each environment was reset before.

        Returns
        -------
        dict of str to numpy.ndarray
            ``"qpos"`` and ``"qvel"``, and ``"act"`` when the bank holds it; new arrays shaped like
            ``start``.

        Raises
        ------
        InvalidTypeError, OutOfRangeError, ShapeError, InvalidArgumentError
            Arguments that break the :class:`Policy` protocol, a bank whose widths do not match the model, or weights
            that are zero in the Sim dtype.
        """
        from neuron_sim.errors import InvalidArgumentError, ShapeError
        from neuron_sim.io.reset.reset_state_bank.reference import reset_state_bank
        with_act = self.act is not None
        fields = _FIELDS if with_act else ("qpos", "qvel")
        ids, counts, state = _request(sim, env_ids, start, episodes, fields, "StateBank")
        model, dtype = sim._model, sim.dtype
        size = len(self.qpos)
        for name, width in (("qpos", model.nq), ("qvel", model.nv), ("act", model.na)):
            bank = getattr(self, name)
            if bank is not None and bank.shape[1] != width:
                raise ShapeError(f"StateBank: the {name} bank has {bank.shape[1]} columns; the model has {width}")
        act = state["act"] if with_act else np.zeros((len(ids), int(model.na)), dtype=dtype)
        bank_act = self.act.astype(dtype) if with_act else np.zeros((size, int(model.na)), dtype=dtype)
        unit = np.ascontiguousarray(_uniform(self.seed, _BANK_CHANNEL, ids, counts, 1, dtype)[:, 0])
        result = _call(
            "StateBank", reset_state_bank, state["qpos"], state["qvel"], act, np.ones(len(ids), dtype=bool),
            bank_qpos=self.qpos.astype(dtype), bank_qvel=self.qvel.astype(dtype), bank_act=bank_act,
            bank_valid=np.ones(size, dtype=bool), record_ids=np.arange(size, dtype=np.int64),
            weights=self.weights.astype(dtype), bank_tags=np.zeros(size, dtype=np.int64),
            env_tags=np.zeros(len(ids), dtype=np.int64), unit=unit)
        if not result.committed.all():
            raise InvalidArgumentError(f"StateBank: the weights are zero in {dtype}")
        values = {"qpos": result.qpos, "qvel": result.qvel}
        if with_act:
            values["act"] = result.act
        return values


@dataclass(frozen=True, eq=False)
class InitialNoise:
    """Uniform offsets on chosen hinge and slide coordinates, set per joint and field.

    Each entry of ``ranges`` adds an offset in ``[low, high]`` to one position or velocity. Position offsets of
    limited joints are cut to the joint range first. Draws come from a hash of the seed, the environment id,
    the episode and the joint, so they repeat for the same environment and episode.

    Example::

        policy = ns.reset.InitialNoise({("qpos", "rh_WRJ1"): (-0.2, 0.2), ("qvel", "rh_WRJ1"): (-1.0, 1.0)}, seed=5)
        sim.reset(policy=policy)

    Parameters
    ----------
    ranges : mapping
        ``{(field, joint): (low, high)}``: ``field`` is ``"qpos"`` or ``"qvel"``, ``joint`` a hinge or slide
        joint name or id, and ``(low, high)`` the offset bounds.
    seed : int, optional
        uint32 seed of the draws.

    Raises
    ------
    InvalidArgumentError
        An unknown field, bounds with low > high, non-finite bounds or a bad seed (also a ValueError). When
        called: a joint that is not a hinge or slide, an entry given twice, or bounds that miss the joint range.
    UnknownNameError
        When called: an unknown joint name (also a KeyError).
    """

    ranges: Mapping[tuple[str, str | int], ArrayLike]
    seed: int = 0

    def __post_init__(self) -> None:
        from neuron_sim.errors import InvalidArgumentError, InvalidTypeError, ShapeError
        if not isinstance(self.ranges, Mapping):
            raise InvalidTypeError("ranges must be a mapping {(field, joint): (low, high)}")
        entries = {}
        for key, bounds in self.ranges.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise InvalidTypeError(f"ranges keys must be (field, joint) pairs, got {key!r}")
            field, joint = key
            if field not in ("qpos", "qvel"):
                raise InvalidArgumentError(f"ranges field must be 'qpos' or 'qvel', got {field!r}")
            if isinstance(joint, (bool, np.bool_)) or not isinstance(joint, (str, Integral)):
                raise InvalidTypeError(f"ranges joint must be a name or an integer id, got {joint!r}")
            joint = str(joint) if isinstance(joint, str) else int(joint)
            limits = _real(bounds, f"ranges[{key!r}]")
            if limits.shape != (2,):
                raise ShapeError(f"ranges[{key!r}] must be (low, high), got shape {limits.shape}")
            if limits[0] > limits[1]:
                raise InvalidArgumentError(f"ranges[{key!r}] must have low <= high")
            entries[(field, joint)] = limits
        object.__setattr__(self, "ranges", MappingProxyType(entries))
        object.__setattr__(self, "seed", _seed(self.seed))

    def __call__(self, sim: Sim, env_ids: np.ndarray, start: Mapping[str, np.ndarray],
                 episodes: np.ndarray) -> dict[str, np.ndarray]:
        """Return new ``qpos`` and ``qvel``: per-joint noise hashed from the seed, environment and episode.

        Parameters
        ----------
        sim : Sim
            The Sim being reset; the policy reads its model and names, never its state.
        env_ids : numpy.ndarray
            The environments being reset, a one-dimensional integer array.
        start : mapping of str to numpy.ndarray
            The start values; ``"qpos"`` and ``"qvel"`` are read, ``(len(env_ids), width)`` in the Sim dtype. Not
            changed.
        episodes : numpy.ndarray
            ``(len(env_ids),)`` uint32: how many times each environment was reset before.

        Returns
        -------
        dict of str to numpy.ndarray
            ``"qpos"`` and ``"qvel"``, new arrays shaped like ``start``.

        Raises
        ------
        InvalidTypeError, OutOfRangeError, ShapeError, InvalidArgumentError
            Arguments that break the :class:`Policy` protocol, unknown joints, or a joint given twice for one field.
        """
        from neuron_sim.errors import InvalidArgumentError
        from neuron_sim.io.randomization.environment_randomization import randomize_initial_state
        ids, counts, state = _request(sim, env_ids, start, episodes, ("qpos", "qvel"), "InitialNoise")
        model = sim._model
        resolved = {}
        for (field, joint), limits in self.ranges.items():
            index = int(_resolve(sim, (joint,), "joint", int(model.njnt))[0])
            if (field, index) in resolved:
                raise InvalidArgumentError(f"InitialNoise: ({field!r}, joint {index}) is given twice")
            resolved[(field, index)] = (float(limits[0]), float(limits[1]))
        if not len(ids):
            return {"qpos": state["qpos"].copy(), "qvel": state["qvel"].copy()}
        result = _call("InitialNoise", randomize_initial_state, model, qpos=state["qpos"], qvel=state["qvel"],
                       seed=self.seed, env_ids=ids, reset_counts=counts, ranges=resolved)
        return {"qpos": result["qpos"], "qvel": result["qvel"]}


@dataclass(frozen=True, eq=False, init=False)
class Chain:
    """Apply several policies in order; each sees the start updated by the ones before it.

    Example::

        policy = ns.reset.Chain(
            ns.reset.StateBank(saved["qpos"], saved["qvel"], seed=1),
            ns.reset.FreeBody(pos=0.02, seed=2),
        )
        sim.reset(policy=policy)

    Parameters
    ----------
    *policies : callable
        Reset policies (see :class:`Policy`). An empty chain changes nothing.

    Raises
    ------
    InvalidTypeError
        A policy is not callable (also a TypeError). When called: a policy returns something other than a
        mapping.
    InvalidArgumentError
        When called: a policy returns a field other than ``qpos``, ``qvel`` and ``act``.
    """

    policies: tuple[Policy, ...]

    def __init__(self, *policies: Policy) -> None:
        from neuron_sim.errors import InvalidTypeError
        for index, policy in enumerate(policies):
            if not callable(policy):
                raise InvalidTypeError(f"Chain: policy {index} is not callable, got {type(policy).__name__}")
        object.__setattr__(self, "policies", tuple(policies))

    def __call__(self, sim: Sim, env_ids: np.ndarray, start: Mapping[str, np.ndarray],
                 episodes: np.ndarray) -> dict[str, np.ndarray]:
        """Return every field that some policy changed, with the last value given; see :class:`Policy`.

        Each policy gets the start values with the changes of the policies before it applied.

        Parameters
        ----------
        sim : Sim
            The Sim being reset; the policy reads its model and names, never its state.
        env_ids : numpy.ndarray
            The environments being reset, a one-dimensional integer array.
        start : mapping of str to numpy.ndarray
            The start values; ``"qpos"`` and ``"qvel"`` and ``"act"`` are read, ``(len(env_ids), width)`` in the Sim
            dtype. Not changed.
        episodes : numpy.ndarray
            ``(len(env_ids),)`` uint32: how many times each environment was reset before.

        Returns
        -------
        dict of str to numpy.ndarray
            The fields some policy returned, each with the value of the last policy that set it.

        Raises
        ------
        InvalidTypeError, OutOfRangeError, ShapeError, InvalidArgumentError
            Arguments that break the :class:`Policy` protocol, a policy that returns something other than a mapping, or
            fields other than ``qpos``, ``qvel``
            and ``act``.
        """
        from neuron_sim.errors import InvalidArgumentError, InvalidTypeError
        if not isinstance(start, Mapping):
            raise InvalidTypeError("Chain: start must be a mapping of field name to array")
        current, changed = dict(start), {}
        for index, policy in enumerate(self.policies):
            result = policy(sim, env_ids, dict(current), episodes)
            if not isinstance(result, Mapping):
                raise InvalidTypeError(f"Chain: policy {index} returned {type(result).__name__}, not a mapping")
            extra = sorted(set(result) - set(_FIELDS))
            if extra:
                raise InvalidArgumentError(f"Chain: policy {index} returned fields {extra}; "
                                           f"only qpos, qvel and act can be set")
            current.update(result)
            changed.update(result)
        return changed
