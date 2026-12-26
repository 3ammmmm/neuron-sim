"""Expand generic USD joint limits in joint-frame XYZ order, in metres and radians."""

import math
from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_physics.usda_joint_scene import UsdaJointLimit, UsdaJointScene
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_dof_limits",
    summary="Expand USD joint limits into six per-axis limits in metres and radians.",
    reference=(),
    kernel=(),
    static=(),
    host=("DofLimit", "JointDofLimits", "usd_dof_limits"),
    device_entry=None,
    status="chip",
    internal=False,
)

_AXES = ('transX', 'transY', 'transZ', 'rotX', 'rotY', 'rotZ')
_FLOAT_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class DofLimit:
    """Source is absent only for an unapplied axis. Valid bits mark finite endpoints."""

    axis: str
    low: float | np.float32
    high: float | np.float32
    source: UsdaJointLimit | None

    @property
    def low_valid(self) -> bool:
        return math.isfinite(self.low)

    @property
    def high_valid(self) -> bool:
        return math.isfinite(self.high)

    @property
    def state(self) -> str:
        """USD encodes a lock by inversion, not by a zero-width interval."""
        if self.low > self.high:
            return 'locked'
        if self.low_valid and self.high_valid:
            return 'limited'
        if self.low_valid:
            return 'lower'
        if self.high_valid:
            return 'upper'
        return 'free'


@dataclass(frozen=True)
class JointDofLimits:
    path: str
    axes: tuple[DofLimit, ...]

    @property
    def free_axes(self) -> tuple[str, ...]:
        return tuple(row.axis for row in self.axes if row.state == 'free')


def _convert(value, scale, path, axis, scalar):
    if math.isinf(value):
        return scalar(value)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        result = scalar(value) * scalar(scale)
    if abs(value) > _FLOAT_MAX or not math.isfinite(result) or (value != 0 and result == 0):
        raise ValueError(f'{path}: {axis} limit out of range: {value}')
    return result


def _axis_limit(path, axis, source, unit, scalar):
    low = source.low if source and source.has_low else -math.inf
    high = source.high if source and source.has_high else math.inf
    if low == high and math.isinf(low):
        raise ValueError(f'{path}: invalid {axis} limits ({low}, {high})')
    scale = unit if axis.startswith('trans') else math.pi / 180
    lower = _convert(low, scale, path, axis, scalar)
    upper = _convert(high, scale, path, axis, scalar)
    if low != high and lower == upper:
        raise ValueError(f'{path}: {axis} limits out of range after conversion')
    return DofLimit(axis, lower, upper, source)


def usd_dof_limits(scene: UsdaJointScene, *, dtype=float) -> tuple[JointDofLimits, ...]:
    """Expand in scene order, rounding operands to float32 or float64 before scaling."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError('dtype must be float32 or float64')
    scalar = np.float32 if dtype == np.float32 else float
    unit = scene.meters_per_unit if scene.has_meters_per_unit else 0.01
    if not math.isfinite(unit) or unit <= 0:
        raise ValueError('metersPerUnit must be finite and positive')
    tables = {}
    for joint in scene.joints:
        if joint.path in tables:
            raise ValueError(f'duplicate joint: {joint.path}')
        sources = {}
        for limit in joint.limits:
            if limit.axis not in _AXES:
                raise ValueError(f'{joint.path}: unknown axis {limit.axis}')
            if limit.axis in sources:
                raise ValueError(f'{joint.path}: duplicate axis {limit.axis}')
            sources[limit.axis] = limit
        axes = tuple(_axis_limit(joint.path, axis, sources.get(axis), unit, scalar) for axis in _AXES)
        tables[joint.path] = JointDofLimits(joint.path, axes)
    return tuple(tables.values())
