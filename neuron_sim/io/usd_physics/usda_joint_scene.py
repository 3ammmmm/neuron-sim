"""Read authored joint limits from a self-contained USDA layer."""

import re
from dataclasses import dataclass

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usda_joint_scene",
    summary="Parse joint prims and their authored limits from a self-contained USDA layer.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdaJointLimit", "UsdaJoint", "UsdaJointScene", "parse_usda_joint_scene"),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True)
class UsdaJointLimit:
    axis: str
    low: float | None
    high: float | None

    @property
    def has_low(self) -> bool:
        return self.low is not None

    @property
    def has_high(self) -> bool:
        return self.high is not None


@dataclass(frozen=True)
class UsdaJoint:
    path: str
    limits: tuple[UsdaJointLimit, ...]


@dataclass(frozen=True)
class UsdaJointScene:
    meters_per_unit: float | None
    joints: tuple[UsdaJoint, ...]

    @property
    def has_meters_per_unit(self) -> bool:
        return self.meters_per_unit is not None


_TOKEN = re.compile(r'\s+|#[^\r\n]*|//[^\r\n]*|"[^"\r\n]*"|[\w.:+-]+|.')
_NUMBER = re.compile(r'[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?|inf(?:inity)?|nan)', re.I)
_NAME = r'[A-Za-z_][A-Za-z_0-9]*'
_LIMIT = re.compile(rf'limit:({_NAME}):physics:(low|high)')


class _Parser:
    def __init__(self, text):
        self.tokens = (match.group() for match in _TOKEN.finditer(text)
                       if not match.group().isspace() and not match.group().startswith(('#', '//')))
        self.current = next(self.tokens, '')
        self.paths = set()
        self.joints = []

    def take(self, expected=None):
        token = self.current
        if not token or (expected is not None and token != expected):
            raise ValueError(f'expected {expected or "token"}, got {token or "end of input"}')
        self.current = next(self.tokens, '')
        return token

    def accept(self, token):
        if self.current != token:
            return False
        self.take()
        return True

    def number(self):
        token = self.take()
        if not _NUMBER.fullmatch(token):
            raise ValueError(f'expected numeric value, got {token}')
        return float(token)

    def layer_metadata(self):
        unit = None
        if self.accept('('):
            while not self.accept(')'):
                key = self.take()
                self.take('=')
                if key == 'metersPerUnit':
                    if unit is not None:
                        raise ValueError('duplicate metersPerUnit')
                    unit = self.number()
                elif key in ('defaultPrim', 'upAxis'):
                    if not re.fullmatch(rf'"{_NAME}"', self.take()):
                        raise ValueError(f'invalid {key}')
                else:
                    raise NotImplementedError(f'unsupported layer metadata: {key}')
                self.accept(';')
        return unit

    def schemas(self, path):
        limits = {}
        if not self.accept('('):
            return limits
        seen = False
        while not self.accept(')'):
            if self.current in ('prepend', 'append'):
                self.take()
            self.take('apiSchemas')
            if seen:
                raise ValueError(f'{path}: duplicate apiSchemas')
            seen = True
            self.take('=')
            self.take('[')
            while not self.accept(']'):
                schema = self.take()
                if not re.fullmatch(rf'"{_NAME}(?::{_NAME})*"', schema):
                    raise ValueError(f'{path}: invalid schema {schema}')
                name, _, axis = schema[1:-1].partition(':')
                if name == 'PhysicsLimitAPI':
                    if not re.fullmatch(_NAME, axis) or axis in limits:
                        raise ValueError(f'{path}: invalid or duplicate PhysicsLimitAPI axis {axis}')
                    limits[axis] = {}
                if self.current != ']':
                    self.take(',')
            self.accept(';')
        return limits

    def bound(self, path, limits):
        self.accept('uniform')
        self.take('float')
        field = self.take()
        match = _LIMIT.fullmatch(field)
        if not match:
            raise ValueError(f'{path}: invalid limit property {field}')
        axis, side = match.groups()
        if axis not in limits:
            raise ValueError(f'{path}: no PhysicsLimitAPI:{axis} for {field}')
        if side in limits[axis]:
            raise ValueError(f'{path}: duplicate {field}')
        self.take('=')
        limits[axis][side] = self.number()
        self.accept(';')

    def prim(self, parent):
        self.take('def')
        kind = self.take()
        if kind not in ('PhysicsJoint', 'Scope', 'Xform'):
            raise NotImplementedError(f'unsupported USDA prim: {kind}')
        quoted = self.take()
        if not re.fullmatch(rf'"{_NAME}"', quoted):
            raise ValueError(f'invalid prim name: {quoted}')
        path = f'{parent}/{quoted[1:-1]}'
        if path in self.paths:
            raise ValueError(f'duplicate prim: {path}')
        self.paths.add(path)
        limits = self.schemas(path)
        if limits and kind != 'PhysicsJoint':
            raise ValueError(f'{path}: PhysicsLimitAPI requires PhysicsJoint')
        self.take('{')
        position = len(self.joints)
        while not self.accept('}'):
            if self.current == 'def':
                self.prim(path)
            elif kind == 'PhysicsJoint':
                self.bound(path, limits)
            else:
                raise ValueError(f'{path}: expected child prim or closing brace, got {self.current or "end of input"}')
        if kind == 'PhysicsJoint':
            records = tuple(UsdaJointLimit(axis, values.get('low'), values.get('high'))
                            for axis, values in limits.items())
            self.joints.insert(position, UsdaJoint(path, records))


def parse_usda_joint_scene(text: str) -> UsdaJointScene:
    """Return PhysicsJoint prims and applied limit instances in declaration order.

    Missing numeric opinions are None. An unapplied axis has no record; a
    bound without a matching API instance is invalid. No fallback values,
    unit conversion, layer composition or range interpretation are applied.
    """
    if isinstance(text, bytes | bytearray | memoryview):
        raise NotImplementedError('binary USD is unsupported')
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    if text.lstrip().startswith('PXR-USDC') or '\0' in text:
        raise NotImplementedError('binary USD is unsupported')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    parser = _Parser(text[header.end():])
    unit = parser.layer_metadata()
    while parser.current:
        parser.prim('')
    return UsdaJointScene(unit, tuple(parser.joints))
