"""Read static PhysicsJoint limits and drives without composing a USD stage."""

import math
import re
from dataclasses import dataclass

from neuron_sim.io.usd_geometry import usda_mesh
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_six_axis_joint",
    summary="Read six-axis joint limits and drives from static USDA text in SI units.",
    reference=(),
    kernel=(),
    static=(),
    host=("AXES", "AxisDrive", "JointAxis", "SixAxisJoint", "parse_usd_six_axis_joints"),
    device_entry=None,
    status="chip",
    internal=False,
)

AXES = ('transX', 'transY', 'transZ', 'rotX', 'rotY', 'rotZ')
_FIELDS = {
    'limit': ('low', 'high'),
    'drive': ('type', 'targetPosition', 'targetVelocity', 'stiffness', 'damping', 'maxForce'),
}
_APIS = {'PhysicsLimitAPI': 'limit', 'PhysicsDriveAPI': 'drive'}


@dataclass(frozen=True)
class AxisDrive:
    valid: bool
    type: str
    target_position: float
    target_velocity: float
    stiffness: float
    damping: float
    max_force: float
    authored: frozenset[str]


@dataclass(frozen=True)
class JointAxis:
    axis: str
    mode: str
    low: float
    high: float
    low_valid: bool
    high_valid: bool
    limit_declared: bool
    drive: AxisDrive


@dataclass(frozen=True)
class SixAxisJoint:
    name: str
    path: str
    body0: str | None
    body1: str | None
    enabled: bool
    axes: tuple[JointAxis, ...]


def _scaled(value, scale, field):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f'{field}: invalid unit scale')
    result = value * scale
    if math.isfinite(value) and (not math.isfinite(result) or (value != 0 and result == 0)):
        raise ValueError(f'{field}: unit conversion out of range')
    return result


def _axis(axis, fields, meters, kilograms):
    angular = axis.startswith('rot')
    scale = math.pi / 180 if angular else meters
    limit = fields.get(('limit', axis), {})
    low = _scaled(limit.get('low', -math.inf), scale, axis)
    high = _scaled(limit.get('high', math.inf), scale, axis)
    lower, upper = math.isfinite(low), math.isfinite(high)
    if low >= high:
        mode = 'locked'
    elif lower and upper:
        mode = 'limited'
    elif lower:
        mode = 'lower'
    elif upper:
        mode = 'upper'
    else:
        mode = 'free'

    drive = fields.get(('drive', axis), {})
    kind = drive.get('type', 'force')
    effort = kilograms * meters * (meters if angular else 1)
    gain = (effort / scale if angular else kilograms) if kind == 'force' else 1.0
    record = AxisDrive(
        ('drive', axis) in fields, kind,
        _scaled(drive.get('targetPosition', 0), scale, axis),
        _scaled(drive.get('targetVelocity', 0), scale, axis),
        _scaled(drive.get('stiffness', 0), gain, axis),
        _scaled(drive.get('damping', 0), gain, axis),
        _scaled(drive.get('maxForce', math.inf), effort, axis),
        frozenset(drive),
    )
    return JointAxis(axis, mode, low, high, lower, upper, ('limit', axis) in fields, record)


class _JointParser(usda_mesh._Parser):
    def __init__(self, source):
        super().__init__(source)
        self.joints = []
        units = {'metersPerUnit': 0.01, 'kilogramsPerUnit': 1.0}
        if self.current == '(':
            self.take('(')
            seen = set()
            while self.current != ')':
                key = self.take()
                if key not in units:
                    raise NotImplementedError(f'unsupported stage metadata: {key}')
                if key in seen:
                    raise ValueError(f'duplicate {key}')
                seen.add(key)
                self.take('=')
                units[key] = self.number(key)
                if units[key] <= 0:
                    raise ValueError(f'{key} must be positive')
                if self.current == ';':
                    self.take()
            self.take(')')
        self.meters = units['metersPerUnit']
        self.kilograms = units['kilogramsPerUnit']

    def number(self, key):
        token = self.take()
        if token in ('inf', '+inf') and key.endswith((':high', ':maxForce')):
            return math.inf
        if token == '-inf' and key.endswith(':low'):
            return -math.inf
        if not usda_mesh._NUMBER.fullmatch(token) or not math.isfinite(float(token)):
            raise ValueError(f'{key}: invalid number {token}')
        return float(token)

    def schemas(self, path, fields):
        self.take('(')
        if self.current in ('prepend', 'append'):
            self.take()
        self.take('apiSchemas')
        self.take('=')
        self.take('[')
        while self.current != ']':
            token = self.take()
            match = re.fullmatch(r'"(PhysicsLimitAPI|PhysicsDriveAPI):(\w+)"', token)
            if not match or match[2] not in AXES:
                raise ValueError(f'{path}: invalid axis schema {token}')
            key = (_APIS[match[1]], match[2])
            if key in fields:
                raise ValueError(f'{path}: duplicate schema {token}')
            fields[key] = {}
            if self.current != ']':
                self.take(',')
        self.take(']')
        if self.current == ';':
            self.take()
        if self.current in ('apiSchemas', 'prepend', 'append'):
            raise ValueError(f'{path}: duplicate apiSchemas')
        self.take(')')

    def joint_property(self, path, fields, common):
        if self.current == 'uniform':
            self.take()
        dtype = self.take()
        key = self.take()
        label = f'{path}: {key}'
        self.take('=')
        if key in common:
            raise ValueError(f'{label}: duplicate declaration')
        if key in ('physics:body0', 'physics:body1') and dtype == 'rel':
            self.take('<')
            parts = []
            while self.current == '/':
                self.take('/')
                parts.append(self.take())
            self.take('>')
            if not parts or not all(re.fullmatch(r'[A-Za-z_]\w*', part) for part in parts):
                raise ValueError(f'{label}: invalid body path')
            common[key] = '/' + '/'.join(parts)
            return
        if key == 'physics:jointEnabled' and dtype == 'bool':
            value = self.take()
            if value not in ('true', 'false', '0', '1'):
                raise ValueError(f'{label}: invalid boolean')
            common[key] = value in ('true', '1')
            return
        parts = key.split(':')
        if len(parts) != 4 or parts[0] not in _FIELDS or parts[2] != 'physics':
            raise ValueError(f'{label}: invalid joint property')
        family, axis, _, field = parts
        if axis not in AXES or field not in _FIELDS[family]:
            raise ValueError(f'{label}: invalid axis or field')
        values = fields.setdefault((family, axis), {})
        if field in values:
            raise ValueError(f'{label}: duplicate declaration')
        if dtype != ('token' if field == 'type' else 'float'):
            raise ValueError(f'{label}: invalid type {dtype}')
        if field == 'type':
            token = self.take()
            if token not in ('"force"', '"acceleration"'):
                raise ValueError(f'{label}: invalid drive type {token}')
            values[field] = token[1:-1]
        else:
            value = self.number(label)
            if field in ('stiffness', 'damping', 'maxForce') and value < 0:
                raise ValueError(f'{label}: negative value')
            values[field] = value

    def prim(self, parent, siblings):
        self.take('def')
        kind = self.take()
        if kind not in ('Scope', 'Xform', 'Mesh', 'PhysicsJoint'):
            raise NotImplementedError(f'unsupported USDA prim: {kind}')
        quoted = self.take()
        if not re.fullmatch(r'"[A-Za-z_][A-Za-z_0-9]*"', quoted):
            raise ValueError(f'invalid prim name: {quoted}')
        name = quoted[1:-1]
        path = f'{parent}/{name}'
        if name in siblings:
            raise ValueError(f'duplicate prim: {path}')
        siblings.add(name)
        fields, common = {}, {}
        if kind == 'PhysicsJoint' and self.current == '(':
            self.schemas(path, fields)
        self.take('{')
        children = set()
        position = len(self.joints)
        while self.current and self.current != '}':
            if self.current == 'def':
                self.prim(path, children)
            elif kind == 'Mesh':
                self.property(fields)
            elif kind == 'PhysicsJoint':
                self.joint_property(path, fields, common)
                if self.current == ';':
                    self.take()
            else:
                raise NotImplementedError(f'unsupported property on {path}: {self.current}')
        self.take('}')
        if kind == 'Mesh':
            usda_mesh._mesh(name, path, fields)
        elif kind == 'PhysicsJoint':
            axes = tuple(_axis(axis, fields, self.meters, self.kilograms) for axis in AXES)
            self.joints.insert(position, SixAxisJoint(
                name, path, common.get('physics:body0'), common.get('physics:body1'),
                common.get('physics:jointEnabled', True), axes,
            ))


def parse_usd_six_axis_joints(text: str) -> list[SixAxisJoint]:
    """Return PhysicsJoint records in declaration order, with axes in AXES order.

    Values use meters, radians, seconds and kilograms (USD defaults: cm, kg).
    Force drives use N or N m and gains per normalized coordinate; acceleration
    gains are time-based. A schema or an authored property declares an instance.
    Valid bits describe finite bounds and declared drives, independent of enabled.
    Equal or reversed finite bounds lock the axis; retain both authored values.
    Missing bodies denote world. No relationship resolution or solver is run.
    """
    if isinstance(text, bytes | bytearray | memoryview):
        raise NotImplementedError('binary USD is unsupported; provide USDA text')
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    if text.lstrip().startswith('PXR-USDC') or '\0' in text:
        raise NotImplementedError('binary USD is unsupported')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    parser = _JointParser(text[header.end():])
    roots = set()
    while parser.current:
        parser.prim('', roots)
    return parser.joints
