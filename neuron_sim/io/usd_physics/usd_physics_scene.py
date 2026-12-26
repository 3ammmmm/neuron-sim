"""Load static PhysicsScene data and simulation owners from self-contained USDA."""

import math
import re
from dataclasses import dataclass

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_physics_scene",
    summary="Read physics scenes, gravity, timestep and simulation owners from self-contained USDA text.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdPhysicsScene", "UsdPhysicsStage", "parse_usd_physics_scene"),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True)
class UsdPhysicsScene:
    """Authored values in stage units; resolved direction and gravity in Z-up SI."""

    path: str
    authored_direction: tuple[float, float, float] | None
    authored_magnitude: float | None
    gravity_direction: tuple[float, float, float]
    gravity_magnitude: float
    timestep: float | None

    @property
    def gravity(self):
        return tuple(component * self.gravity_magnitude for component in self.gravity_direction)


@dataclass(frozen=True)
class UsdPhysicsStage:
    source: str
    up_axis: str
    meters_per_unit: float
    time_codes_per_second: float
    scenes: tuple[UsdPhysicsScene, ...]
    owners: dict[str, tuple[str, ...]]

    @property
    def seconds_per_time_code(self):
        return 1 / self.time_codes_per_second


_TOKEN = re.compile(r'\s+|#[^\r\n]*|//[^\r\n]*|"(?:\\.|[^"\\\r\n])*"|<[^<>\r\n]*>|[\w.:+-]+|.')
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
_DIRECTION = 'physics:gravityDirection'
_MAGNITUDE = 'physics:gravityMagnitude'
_OWNER = 'physics:simulationOwner'
_RATES = ('physxScene:timeStepsPerSecond', 'newton:timeStepsPerSecond', 'physics:timeStepsPerSecond')
_TYPES = {
    _DIRECTION: ('vector3f', 'float3'),
    _MAGNITUDE: ('float',),
    _OWNER: ('rel',),
    **{rate: ('int',) for rate in _RATES},
}
_OWNER_APIS = {'"PhysicsRigidBodyAPI"', '"PhysicsCollisionAPI"'}


def _number(value, field):
    if not isinstance(value, str) or not _NUMBER.fullmatch(value) or not math.isfinite(float(value)):
        raise ValueError(f'{field}: expected finite number, got {value}')
    return float(value)


def _positive(value, field):
    number = _number(value, field)
    if number <= 0 or not math.isfinite(1 / number):
        raise ValueError(f'{field}: expected positive value with finite reciprocal')
    return number


def _scene(path, fields, axis, scale):
    authored = None
    direction = (0.0, 0.0, -1.0)
    if _DIRECTION in fields:
        vector = fields[_DIRECTION]
        if not isinstance(vector, tuple) or len(vector) != 3:
            raise ValueError(f'{_DIRECTION}: expected three components')
        authored = tuple(_number(value, _DIRECTION) for value in vector)
        length = math.hypot(*authored)
        if not length or not math.isfinite(length):
            raise ValueError(f'{_DIRECTION}: expected nonzero finite length')
        right, second, third = (value / length for value in authored)
        direction = (right, -third, second) if axis == 'Y' else (right, second, third)

    magnitude = _number(fields[_MAGNITUDE], _MAGNITUDE) if _MAGNITUDE in fields else None
    acceleration = 9.81 if magnitude is None else magnitude * scale
    if not math.isfinite(acceleration) or (magnitude and acceleration <= 0):
        raise ValueError(f'{_MAGNITUDE}: expected finite nonnegative acceleration')

    timestep = None
    for rate in _RATES:
        if rate in fields:
            frequency = _positive(fields[rate], rate)
            if timestep is not None or not frequency.is_integer():
                raise ValueError(f'{rate}: expected a single integer physics rate')
            timestep = 1 / frequency
    return UsdPhysicsScene(path, authored, magnitude, direction, acceleration, timestep)


def _owners(targets, scenes):
    if targets == 'None' or targets == []:
        return (next(iter(scenes)),) if scenes else ()
    if not isinstance(targets, list):
        targets = [targets]
    resolved = []
    for target in targets:
        if not isinstance(target, str) or not target.startswith('<') or target[1:-1] not in scenes:
            raise ValueError(f'{_OWNER}: not an absolute PhysicsScene target: {target}')
        if target[1:-1] in resolved:
            raise ValueError(f'{_OWNER}: duplicate target: {target}')
        resolved.append(target[1:-1])
    return tuple(resolved)


class _Reader:
    def __init__(self, text):
        tokens = (match.group() for match in _TOKEN.finditer(text))
        self.tokens = (token for token in tokens if not token.isspace() and not token.startswith(('#', '//')))
        self.current = next(self.tokens, '')
        self.path = '/'
        self.prims = {}

    def take(self, expected=None):
        token = self.current
        if not token or (expected and token != expected):
            raise ValueError(f'expected {expected or "token"}, got {token or "end of input"}')
        self.current = next(self.tokens, '')
        return token

    def value(self):
        token = self.take()
        if token not in ('[', '('):
            if token in ('{', '}', ')', ']', ';', ',', '=', '@', '"'):
                raise ValueError(f'invalid value: {token}')
            return token
        end = ']' if token == '[' else ')'
        values = []
        while self.current != end:
            values.append(self.value())
            if self.current != end:
                self.take(',')
        self.take(end)
        return values if token == '[' else tuple(values)

    def metadata(self):
        fields = {}
        if self.current == '(':
            self.take()
            while self.current != ')':
                if self.current in ('prepend', 'append'):
                    self.take()
                name = self.take()
                if name in ('references', 'payload', 'subLayers', 'inherits', 'specializes', 'instanceable'):
                    raise NotImplementedError(f'unsupported composition: {name}')
                self.assignment(fields, name)
            self.take(')')
        return fields

    def assignment(self, fields, name):
        if name in fields:
            raise ValueError(f'duplicate declaration: {name}')
        self.take('=')
        fields[name] = self.value()
        if self.current == ';':
            self.take()

    def prim(self, parent):
        self.take('def')
        kind = self.take()
        name = self.take()
        if not re.fullmatch(r'"[A-Za-z_][A-Za-z_0-9]*"', name):
            raise ValueError(f'invalid prim name: {name}')
        path = self.path = f'{parent}/{name[1:-1]}'
        if path in self.prims:
            raise ValueError('duplicate prim')
        schemas = self.metadata().get('apiSchemas', [])
        if not isinstance(schemas, list) or not all(isinstance(api, str) for api in schemas):
            raise ValueError('apiSchemas must be a list')
        fields = {}
        self.prims[path] = kind, schemas, fields
        self.take('{')
        while self.current != '}':
            if self.current == 'def':
                self.prim(path)
                self.path = path
                continue
            while self.current in ('custom', 'uniform', 'prepend', 'append'):
                self.take()
            dtype = self.take()
            if self.current == '[':
                self.take()
                self.take(']')
                dtype += '[]'
            field = self.take()
            if '.' in field:
                raise NotImplementedError(f'unsupported non-static property: {field}')
            if field in _TYPES:
                if dtype not in _TYPES[field] or (field == _OWNER) == (kind == 'PhysicsScene'):
                    raise ValueError(f'invalid {dtype} {field} on {kind}')
            self.assignment(fields, field)
        self.take('}')

    def read(self, source):
        metadata = self.metadata()
        axis = metadata.get('upAxis', '"Y"')
        if axis not in ('"Y"', '"Z"'):
            raise ValueError('upAxis must be "Y" or "Z"')
        axis = axis[1:-1]
        scale = _positive(metadata.get('metersPerUnit', '0.01'), 'metersPerUnit')
        rate = _positive(metadata.get('framesPerSecond', '24'), 'framesPerSecond')
        if 'timeCodesPerSecond' in metadata:
            rate = _positive(metadata['timeCodesPerSecond'], 'timeCodesPerSecond')
        while self.current:
            self.path = '/'
            self.prim('')

        scenes = {}
        for path, (kind, _, fields) in self.prims.items():
            if kind == 'PhysicsScene':
                self.path = path
                scenes[path] = _scene(path, fields, axis, scale)
        owners = {}
        for path, (_, schemas, fields) in self.prims.items():
            if _OWNER not in fields and _OWNER_APIS.isdisjoint(schemas):
                continue
            self.path = path
            owners[path] = _owners(fields.get(_OWNER, []), scenes)
        return UsdPhysicsStage(source, axis, scale, rate, tuple(scenes.values()), owners)


def parse_usd_physics_scene(text: str, source: str = '<memory>') -> UsdPhysicsStage:
    """Read USDA 1.0 text, without file I/O, composition or simulation.

    Rotate Y-up to Z-up about +X. Magnitudes use stage units per second²,
    independent of time codes. Only an authored physics rate sets timestep.
    Unassigned rigid bodies and colliders use the first declared scene, or
    an empty owner tuple if no scene exists. Targets must be absolute paths.
    """
    if not isinstance(text, str):
        raise TypeError(f'{source}: expected USDA text')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError(f'{source}: /: expected #usda 1.0 header')
    reader = _Reader(text[header.end():])
    try:
        return reader.read(source)
    except (ValueError, NotImplementedError) as error:
        raise type(error)(f'{source}: {reader.path}: {error}') from error
