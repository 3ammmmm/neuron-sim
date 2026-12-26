"""Read authored local mass properties from self-contained USDA text."""

import re
from dataclasses import dataclass
from numbers import Real

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import _NUMBER, _tokens
from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.vector_math.reference import quat_to_mat

OPERATOR = Operator(
    name="usd_mass_properties",
    summary="Read authored mass, centre of mass and inertia of USDA prims in float32 SI units.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdMassProperties", "parse_usd_mass_properties"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class UsdMassProperties:
    """SI quantities; local_inertia is about the COM, not the prim origin."""

    name: str
    path: str
    mass: np.float32 | None
    center_of_mass: np.ndarray | None
    diagonal_inertia: np.ndarray | None
    principal_axes: np.ndarray | None
    local_inertia: np.ndarray | None


_FIELDS = {
    'physics:mass': ('float', 1),
    'physics:centerOfMass': ('point3f', 3),
    'physics:diagonalInertia': ('float3', 3),
    'physics:principalAxes': ('quatf', 4),
    'physics:density': ('float', 1),
}


def _scale(path, field, value, *factors):
    if value is None:
        return None
    mantissa, exponent = np.frexp(value)
    for factor in factors:
        fraction, power = np.frexp(factor)
        mantissa *= fraction
        exponent += power
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        result = np.ldexp(mantissa, exponent)
    if not np.isfinite(result).all() or np.any((value != 0) & (result == 0)):
        raise ValueError(f'{path}: unrepresentable {field}')
    return result


def _record(name, path, fields, length, weight):
    mass = fields.get('physics:mass')
    center = fields.get('physics:centerOfMass')
    moments = fields.get('physics:diagonalInertia')
    axes = fields.get('physics:principalAxes')
    if (mass is not None and mass < 0) or fields.get('physics:density', 0) < 0:
        raise ValueError(f'{path}: negative mass or density')
    if axes is not None:
        magnitude = np.max(np.abs(axes))
        if magnitude == 0:
            raise ValueError(f'{path}: zero principalAxes quaternion')
        axes /= magnitude
        axes /= np.linalg.norm(axes)

    tensor = None
    if moments is not None:
        small, middle, large = sorted(moments)
        if small < 0 or large - middle > small or (mass == 0 and large > 0):
            raise ValueError(f'{path}: unrealizable diagonalInertia')
        moments = _scale(path, 'diagonalInertia', moments, weight, length, length)
        tensor = np.diag(moments)
        if axes is not None:
            rotation = quat_to_mat(axes)
            with np.errstate(over='ignore', invalid='ignore'):
                tensor = rotation @ tensor @ rotation.T
            if not np.isfinite(tensor).all():
                raise ValueError(f'{path}: nonfinite inertia tensor')
            tensor = np.triu(tensor) + np.triu(tensor, 1).T
    mass = _scale(path, 'mass', mass, weight)
    center = _scale(path, 'centerOfMass', center, length)
    return UsdMassProperties(name, path, mass, center, moments, axes, tensor)


class _Reader:
    def __init__(self, text, length, weight):
        self.tokens = _tokens(text)
        self.current = next(self.tokens, '')
        self.length = length
        self.weight = weight
        self.paths = set()
        self.records = []

    def take(self, expected=None):
        token = self.current
        if not token or (expected is not None and token != expected):
            raise ValueError(f'expected {expected or "token"}, got {token or "end of input"}')
        self.current = next(self.tokens, '')
        return token

    def schemas(self):
        self.take('(')
        if self.current == 'prepend':
            self.take()
        self.take('apiSchemas')
        self.take('=')
        self.take('[')
        schemas = set()
        while self.current != ']':
            schema = self.take()
            if not re.fullmatch(r'"[\w:]+"', schema):
                raise ValueError(f'invalid apiSchema: {schema}')
            schemas.add(schema)
            if self.current != ']':
                self.take(',')
        self.take(']')
        self.take(')')
        return bool(schemas & {'"PhysicsMassAPI"', '"PhysicsRigidBodyAPI"'})

    def property(self, path, fields):
        if self.current == 'uniform':
            self.take()
        dtype, field = self.take(), self.take()
        if field not in _FIELDS:
            raise NotImplementedError(f'{path}: unsupported property {field}')
        expected, size = _FIELDS[field]
        if dtype != expected or field in fields:
            raise ValueError(f'{path}: invalid type or duplicate {field}')
        self.take('=')
        if size > 1:
            self.take('(')
        values = []
        for index in range(size):
            if index:
                self.take(',')
            token = self.take()
            if not _NUMBER.fullmatch(token):
                raise ValueError(f'{path}: invalid {field} value {token}')
            with np.errstate(over='ignore', under='ignore'):
                value = np.float32(token)
            if not np.isfinite(value) or (value == 0 and re.search('[1-9]', token.lower().split('e')[0])):
                raise ValueError(f'{path}: unrepresentable {field} value {token}')
            values.append(value)
        if size > 1:
            self.take(')')
        fields[field] = values[0] if size == 1 else np.array(values)
        if self.current == ';':
            self.take()

    def prim(self, parent):
        self.take('def')
        kind, quoted = self.take(), self.take()
        if not re.fullmatch(r'[A-Za-z_]\w*', kind) or not re.fullmatch(r'"[A-Za-z_]\w*"', quoted):
            raise ValueError(f'invalid prim: {kind} {quoted}')
        name = quoted[1:-1]
        path = f'{parent}/{name}'
        if path in self.paths:
            raise ValueError(f'duplicate prim: {path}')
        self.paths.add(path)
        body = self.current == '(' and self.schemas()
        self.take('{')
        position = len(self.records)
        fields = {}
        while self.current != '}':
            if self.current == 'def':
                self.prim(path)
            else:
                self.property(path, fields)
        self.take('}')
        if body or fields:
            self.records.insert(position, _record(name, path, fields, self.length, self.weight))


def parse_usd_mass_properties(text: str, *, meters_per_unit: float,
                              kilograms_per_unit: float) -> list[UsdMassProperties]:
    """Read static USDA 1.0 typed defs in declaration order, in float32 SI.

    Include prims with mass fields or an applied PhysicsMassAPI/PhysicsRigidBodyAPI.
    Missing fields stay None. With moments but no axes, use the local axes for
    the tensor only. Authored wxyz rotations are normalized. Density is checked
    but never used to infer properties. Only apiSchemas metadata is supported;
    no composition, transforms, unrelated attributes or time samples.
    """
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header or '\0' in text:
        raise ValueError('expected USDA 1.0 text')
    units = []
    for unit in (meters_per_unit, kilograms_per_unit):
        if isinstance(unit, bool) or not isinstance(unit, Real) or not 0 < unit <= float(np.finfo(np.float32).max):
            raise ValueError('units must be positive finite float32 scalars')
        units.append(np.float32(unit))
        if units[-1] == 0:
            raise ValueError('unit underflows float32')
    reader = _Reader(text[header.end():], *units)
    while reader.current:
        reader.prim('')
    return reader.records
