"""Batched gravitational potential and changes for current body sets."""

from typing import NamedTuple

import numpy as np


class GravityFrame(NamedTuple):
    xipos: np.ndarray
    gravity: np.ndarray
    origin: np.ndarray
    body_mass: np.ndarray

    def _validate(self, snapshot):
        if not isinstance(snapshot, GravityFrame) or any(
            old.shape != new.shape or old.dtype != new.dtype for old, new in zip(self, snapshot, strict=True)
        ):
            raise ValueError('incompatible gravity frame')

    def restore(self, snapshot, selected):
        """Replace selected environment rows from a full snapshot, without aliasing."""
        self._validate(snapshot)
        selected = np.asarray(selected)
        if selected.shape != (len(self.xipos),) or selected.dtype != np.bool_:
            raise ValueError('expected boolean selection (E,)')
        return GravityFrame(*(np.where(selected.reshape((-1,) + (1,) * (old.ndim - 1)), new, old)
                              for old, new in zip(self, snapshot, strict=True)))


class GravityEnergyView(NamedTuple):
    body_energy: np.ndarray
    group_energy: np.ndarray
    group_delta: np.ndarray
    position_delta: np.ndarray
    gravity_delta: np.ndarray
    origin_delta: np.ndarray
    mass_delta: np.ndarray
    frame: GravityFrame


def gravity_energy_view(data, body_mass, gravity, origin, members, *, previous=None, reset=None):
    """Return body potentials (E,B), group values (E,G) and the next reference.

    data.xipos (E,B,3), body_mass (B,) or (E,B), gravity and origin (E,3)
    share float32 or float64 precision. Boolean members (E,G,B) may overlap.
    Apply the current sets to both endpoints: regrouping alone does no work.
    Change position, origin, gravity, then mass, holding other inputs fixed at
    each stage. Position delta is minus the work of the previous gravity force.
    First frame and reset (E,) rows establish a baseline with zero deltas.
    """
    xipos = np.asarray(data.xipos)
    dtype = xipos.dtype
    if xipos.ndim != 3 or xipos.shape[-1] != 3 or dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 xipos (E,B,3)')
    nenv, nbody = xipos.shape[:2]
    mass, gravity, origin, members = map(np.asarray, (body_mass, gravity, origin, members))
    if mass.shape not in ((nbody,), (nenv, nbody)) or np.any(mass < 0):
        raise ValueError('expected nonnegative body_mass (B,) or (E,B)')
    if gravity.shape != (nenv, 3) or origin.shape != gravity.shape:
        raise ValueError('expected gravity and origin (E,3)')
    if any(field.dtype != dtype for field in (mass, gravity, origin)):
        raise ValueError('inconsistent floating precision')
    if members.ndim != 3 or members.shape[::2] != (nenv, nbody) or members.dtype != np.bool_:
        raise ValueError('expected boolean members (E,G,B)')

    mass = np.broadcast_to(mass, (nenv, nbody))
    frame = GravityFrame(xipos.copy(), gravity.copy(), origin.copy(), mass.copy())
    old = frame if previous is None else previous
    frame._validate(old)
    if reset is not None:
        old = old.restore(frame, reset)

    def potential(offset, field):
        return -np.sum(offset * field[:, None, :], axis=-1)

    def group(values):
        return np.sum(np.where(members, values[:, None, :], 0), axis=-1)

    relative = xipos - origin[:, None, :]
    specific = potential(relative, gravity)
    energy = mass * specific
    old_energy = old.body_mass * potential(old.xipos - old.origin[:, None, :], old.gravity)
    motion = old.body_mass * potential(xipos - old.xipos, old.gravity)
    shift = old.body_mass * potential((old.origin - origin)[:, None, :], old.gravity)
    field = old.body_mass * potential(relative, gravity - old.gravity)
    return GravityEnergyView(
        energy, group(energy), group(energy - old_energy), group(motion), group(field),
        group(shift), group((mass - old.body_mass) * specific), frame,
    )
