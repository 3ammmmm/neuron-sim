"""Convert resolved USD PhysicsDriveAPI descriptions to a static SI table."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_joint_drives",
    summary="Convert USD joint drive targets, gains and force limits to a table in SI units.",
    reference=(),
    kernel=(),
    static=(),
    host=("JointDrive", "read_usd_joint_drives"),
    device_entry=None,
    status="reference",
    internal=False,
)

_ANGULAR = ('angular', 'rotX', 'rotY', 'rotZ')
_LINEAR = ('linear', 'transX', 'transY', 'transZ')
_FIELDS = {'joint_path', 'axis', 'type', 'enabled', 'targetPosition', 'targetVelocity',
           'stiffness', 'damping', 'maxForce'}


@dataclass(frozen=True, slots=True)
class JointDrive:
    joint_path: str
    axis: str
    angular: bool
    mode: str | None
    enabled: bool | None
    target_position: np.float32 | np.float64 | None
    target_velocity: np.float32 | np.float64 | None
    stiffness: np.float32 | np.float64 | None
    damping: np.float32 | np.float64 | None
    max_force: np.float32 | np.float64 | None


def _number(name, value, dtype):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a real number')
    try:
        number = dtype(value)
    except OverflowError as error:
        raise ValueError(f'{name} out of range') from error
    if not math.isfinite(number) and not (name == 'maxForce' and value == math.inf):
        raise ValueError(f'invalid {name}')
    return number


def _scaled(description, name, scale):
    value = description.get(name)
    if value is None:
        return None
    number = _number(name, value, type(scale))
    if name in ('stiffness', 'damping', 'maxForce') and value < 0:
        raise ValueError(f'negative {name}')
    result = number * scale
    if math.isfinite(number) and not math.isfinite(result):
        raise ValueError(f'{name} conversion overflow')
    return result


@np.errstate(over='ignore', under='ignore')
def read_usd_joint_drives(descriptions: Iterable[Mapping], *, meters_per_unit: float = 0.01) -> tuple[JointDrive, ...]:
    """Return all drives sorted lexically by (joint_path, axis), or raise ValueError.

    Each mapping names an absolute joint_path and a DriveAPI instance (axis).
    Use unprefixed USD attribute names and optional boolean enabled. Omitted
    or None attributes remain None, including type (implicitly force). Disabled
    rows are retained and validated. Stage units are kg, seconds, degrees and
    meters_per_unit (USD fallback: cm). Force gains scale as effort per unit
    displacement; acceleration gains are inverse seconds squared / inverse
    seconds. maxForce always limits physical force or torque, even in acceleration mode.
    A NumPy float32 field or stage unit selects float32 arithmetic for the row
    unless an explicit NumPy float64 is present. Other rows use float64.
    """
    if isinstance(descriptions, (str, bytes, Mapping)) or not isinstance(descriptions, Iterable):
        raise ValueError('expected an iterable of drive mappings')
    unit_type = np.float32 if isinstance(meters_per_unit, np.float32) else np.float64
    if _number('meters_per_unit', meters_per_unit, unit_type) <= 0:
        raise ValueError('meters_per_unit must be positive')
    rows = {}
    for description in descriptions:
        if not isinstance(description, Mapping) or description.keys() - _FIELDS:
            raise ValueError('expected a drive mapping with known attributes')
        path = description.get('joint_path')
        axis = description.get('axis')
        if not isinstance(path, str) or not path.startswith('/') or not all(
            part.isidentifier() for part in path[1:].split('/')
        ):
            raise ValueError('expected an absolute joint_path')
        if not isinstance(axis, str) or axis not in _ANGULAR + _LINEAR:
            raise ValueError('invalid drive axis')
        if (path, axis) in rows:
            raise ValueError(f'duplicate drive: {path} {axis}')
        mode = description.get('type')
        enabled = description.get('enabled')
        if mode is not None and (not isinstance(mode, str) or mode not in ('force', 'acceleration')):
            raise ValueError('invalid drive type')
        if enabled is not None and not isinstance(enabled, bool):
            raise ValueError('enabled must be a boolean')

        angular = axis in _ANGULAR
        types = {type(meters_per_unit), *map(type, description.values())}
        dtype = np.float32 if np.float32 in types and np.float64 not in types else np.float64
        length = _number('meters_per_unit', meters_per_unit, dtype)
        coordinate = dtype(math.pi) / dtype(180) if angular else length
        effort = length * length if angular else length
        if not math.isfinite(effort) or effort == 0:
            raise ValueError('meters_per_unit out of range')
        gain = effort / coordinate if mode != 'acceleration' else dtype(1)
        if not math.isfinite(gain):
            raise ValueError('meters_per_unit out of range')
        rows[path, axis] = JointDrive(
            path, axis, angular, mode, enabled,
            _scaled(description, 'targetPosition', coordinate),
            _scaled(description, 'targetVelocity', coordinate),
            _scaled(description, 'stiffness', gain),
            _scaled(description, 'damping', gain),
            _scaled(description, 'maxForce', effort),
        )
    return tuple(rows[key] for key in sorted(rows))
