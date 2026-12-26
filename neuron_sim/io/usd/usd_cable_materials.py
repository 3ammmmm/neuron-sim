"""Static linear USDA BasisCurves with project-specific cable materials.

Author vector3f cable:principalAxis (local chain seed), float2
cable:bendingStiffness (J), float cable:torsionStiffness (Nm/rad) and
optionally float cable:initialTwist (absolute right-handed radians, default 0).
For overrides use the same types as arrays under cable:segment:<field>.
Rows follow authored segments across curves, or int[] cable:segmentIndices
in the given order. A root axis seeds transport; other axis overrides replace
only that segment's unspun direction. Angles apply after axis selection.
"""

import re
from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import _NUMBER, _TOKEN
from neuron_sim.cable.core.cable_frame_transport import reference as cable_frame_transport
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_cable_materials",
    summary="Read static linear USDA BasisCurves with cable material frames and stiffness.",
    reference=(),
    kernel=(),
    static=(),
    host=("CableMaterials", "parse_usd_cable_materials"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class CableMaterials:
    """One prim, no environment axis. Segment identity is (path, curve, segment).

    Pass position[None], edges, initial, spin to cable_frame_transport. For cable_anisotropic_bending use
    frame and stiffness at nodes; twist_stiffness is also node-indexed.
    Hinges average adjacent coefficients and take the shortest half twist
    on the bisector plane. Endpoint node slots are zero. bending_stiffness,
    torsion_stiffness and initial_twist preserve the resolved edge inputs.
    """

    path: str
    position: np.ndarray
    edges: np.ndarray
    curve: np.ndarray
    segment: np.ndarray
    initial: np.ndarray
    spin: np.ndarray
    initial_twist: np.ndarray
    bending_stiffness: np.ndarray
    torsion_stiffness: np.ndarray
    frame: np.ndarray
    stiffness: np.ndarray
    twist_stiffness: np.ndarray


_MATERIAL = {'principalAxis': 'vector3f', 'bendingStiffness': 'float2',
             'torsionStiffness': 'float', 'initialTwist': 'float'}
_CURVE = {'type': 'token', 'wrap': 'token', 'curveVertexCounts': 'int[]', 'points': 'point3f[]',
          'cable:segmentIndices': 'int[]', **{f'cable:{key}': kind for key, kind in _MATERIAL.items()},
          **{f'cable:segment:{key}': kind + '[]' for key, kind in _MATERIAL.items()}}
_XFORM = {'xformOpOrder': 'token[]', 'xformOp:translate': 'double3', 'xformOp:scale': 'float3',
          'xformOp:rotateXYZ': 'float3', 'xformOp:transform': 'matrix4d'}
_TUPLES = {'point3f': (3, 'float'), 'vector3f': (3, 'float'), 'float2': (2, 'float'),
           'float3': (3, 'float'), 'double3': (3, 'double'), 'double4': (4, 'double'), 'matrix4d': (4, 'double4')}


class _Reader:
    def __init__(self, text):
        self.tokens = (token for match in _TOKEN.finditer(text) if not (token := match.group()).isspace()
                       and not token.startswith(('#', '//')))
        self.current = next(self.tokens, '')

    def take(self, expected=None):
        token = self.current
        if not token or (expected is not None and token != expected):
            raise ValueError(f'expected {expected or "token"}, got {token or "end of input"}')
        self.current = next(self.tokens, '')
        return token

    def value(self, kind):
        if kind.endswith('[]'):
            self.take('[')
            values = []
            while self.current != ']':
                values.append(self.value(kind[:-2]))
                if self.current != ']':
                    self.take(',')
            self.take(']')
            return values
        if kind in _TUPLES:
            size, element = _TUPLES[kind]
            self.take('(')
            values = [self.value(element)]
            for _ in range(size - 1):
                self.take(',')
                values.append(self.value(element))
            self.take(')')
            return values
        token = self.take()
        if kind == 'token' and token.startswith('"') and len(token) >= 2:
            return token[1:-1]
        if kind == 'int' and re.fullmatch(r'[+-]?[0-9]+', token):
            return int(token)
        if kind in ('float', 'double') and _NUMBER.fullmatch(token):
            number = float(token) if kind == 'double' else np.float32(token)
            if np.isfinite(number):
                return number
        raise ValueError(f'expected finite {kind}, got {token}')

    def property(self, schema, fields):
        if self.current == 'custom':
            self.take()
        if self.current == 'uniform':
            self.take()
        kind = self.take()
        if self.current == '[':
            self.take()
            self.take(']')
            kind += '[]'
        name = self.take()
        if name not in schema:
            raise NotImplementedError(f'unsupported USDA property: {name}')
        if name in fields or kind != schema[name]:
            raise ValueError(f'duplicate or wrong type for {name}: expected {schema[name]}')
        self.take('=')
        try:
            fields[name] = self.value(kind)
        except ValueError as error:
            raise ValueError(f'{name}: {error}') from error
        if self.current == ';':
            self.take()

    def prim(self, parent, siblings):
        self.take('def')
        kind = self.take()
        if kind not in ('Scope', 'Xform', 'BasisCurves'):
            raise NotImplementedError(f'unsupported USDA prim: {kind}')
        name = self.value('token')
        path = f'{parent}/{name}'
        if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', name) or name in siblings:
            raise ValueError(f'invalid or duplicate prim: {path}')
        siblings.add(name)
        schema = {} if kind == 'Scope' else _XFORM
        if kind == 'BasisCurves':
            schema = _XFORM | _CURVE
        fields, children, names = {}, [], set()
        self.take('{')
        while self.current != '}':
            if self.current == 'def':
                children.append(self.prim(path, names))
            else:
                self.property(schema, fields)
        self.take('}')
        return path, kind, fields, children


def _world(parent, fields):
    order = fields.get('xformOpOrder', [])
    if len(set(order)) != len(order) or set(order) != {key for key in fields if key.startswith('xformOp:')}:
        raise ValueError('xformOpOrder must list each authored operation exactly once')
    world = parent
    for name in order:
        value = fields[name]
        matrix = np.eye(4)
        if name == 'xformOp:transform':
            matrix = np.array(value).T
        elif name == 'xformOp:translate':
            matrix[:3, 3] = value
        elif name == 'xformOp:scale':
            matrix[:3, :3] = np.diag(value)
        else:
            for axis, angle in enumerate(np.deg2rad(np.asarray(value, dtype=float))):
                first, second = (axis + 1) % 3, (axis + 2) % 3
                cosine, sine = np.cos(angle), np.sin(angle)
                matrix[[first, second]] = [[cosine, -sine], [sine, cosine]] @ matrix[[first, second]]
        world = world @ matrix
        affine = np.isfinite(world).all() and np.array_equal(world[3], [0, 0, 0, 1])
        if not affine or np.linalg.slogdet(world)[0] == 0:
            raise ValueError('expected finite nonsingular affine transform')
    return world


def _unit(vectors, name):
    length = np.hypot.reduce(vectors, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        raise ValueError(f'invalid {name}')
    return vectors / length


def _materials(fields, count):
    indices = fields.get('cable:segmentIndices', range(count))
    if len(set(indices)) != len(indices) or any(index < 0 or index >= count for index in indices):
        raise ValueError('duplicate or out-of-range cable:segmentIndices')
    if 'cable:segmentIndices' in fields and not any(key.startswith('cable:segment:') for key in fields):
        raise ValueError('segmentIndices without overrides')
    result = {}
    for key in _MATERIAL:
        base = np.asarray(fields.get(f'cable:{key}', 0), dtype=np.float32)
        if key == 'principalAxis' and not base.any():
            raise ValueError('zero principalAxis')
        values = np.broadcast_to(base, (count, *base.shape)).copy()
        override = fields.get(f'cable:segment:{key}')
        if override is not None:
            if not indices or len(override) != len(indices):
                raise ValueError(f'{key}: expected one value per selected segment')
            values[indices] = override
        if key.endswith('Stiffness') and (np.any(base < 0) or np.any(values < 0)):
            raise ValueError(f'{key} must be nonnegative')
        result[key] = values
    return result


def _frames(position, edges, roots, linear, fields, data):
    start = edges[:, 0]
    tangent = _unit(position[start + 1] - position[start], 'segment length')
    axes = _unit(data['principalAxis'] @ linear.T, 'principalAxis')
    selected = roots.copy()
    if 'cable:segment:principalAxis' in fields:
        selected[fields.get('cable:segmentIndices', slice(None))] = True
    normal = np.cross(tangent[selected], axes[selected])
    if np.any(np.linalg.norm(normal, axis=1) <= 4 * np.finfo(np.float32).eps):
        raise ValueError('principalAxis parallel to segment')
    axes[selected] = _unit(np.cross(normal, tangent[selected]), 'principalAxis')
    initial = axes[roots].astype(np.float32)
    spin = data['initialTwist'].copy()
    override = selected & ~roots
    if override.any():
        base = cable_frame_transport.run(position[None], edges, initial)
        spin[override] += np.arctan2(np.sum(axes[override] * base.binormal[0, override], axis=1),
                                    np.sum(axes[override] * base.reference[0, override], axis=1))
    material = cable_frame_transport.run(position[None], edges, initial, spin)
    middle = start[~roots]
    if not material.frame_valid.all() or not material.hinge_valid[0, middle].all():
        raise ValueError('undefined material transport at degenerate segment or reversal')
    right = np.flatnonzero(~roots)
    left = right - 1
    bisector = _unit(tangent[left] + tangent[right], 'tangent bisector')
    half = material.twist[0, middle, None] / 2
    radial = np.cos(half) * material.director[0, left] + np.sin(half) * material.binormal[0, left]
    mirror = _unit(tangent[left] + bisector, 'transport axis')
    first = radial - 2 * np.sum(radial * mirror, axis=1, keepdims=True) * mirror
    frame = np.zeros((len(position), 2, 3), dtype=np.float32)
    frame[middle, 0] = first
    frame[middle, 1] = np.cross(bisector, first)
    return initial, spin, frame


def _table(path, fields, world):
    required = {'type', 'curveVertexCounts', 'points', 'cable:principalAxis',
                'cable:bendingStiffness', 'cable:torsionStiffness'}
    if missing := required - fields.keys():
        raise ValueError(f'missing {sorted(missing)}')
    if fields['type'] != 'linear' or fields.get('wrap', 'nonperiodic') != 'nonperiodic':
        raise NotImplementedError('expected linear nonperiodic BasisCurves')
    counts = fields['curveVertexCounts']
    if not counts or min(counts) < 2 or sum(counts) != len(fields['points']):
        raise ValueError('invalid curveVertexCounts for points')
    linear = world[:3, :3]
    position = (np.asarray(fields['points']) @ linear.T + world[:3, 3]).astype(np.float32)
    if not np.isfinite(position).all():
        raise ValueError('nonfinite world points')
    curve = np.repeat(np.arange(len(counts), dtype=np.int32), np.array(counts) - 1)
    start = np.arange(len(curve), dtype=np.int32) + curve
    edges = np.column_stack((start, start + 1))
    segment = start - np.cumsum([0, *counts[:-1]], dtype=np.int32)[curve]
    data = _materials(fields, len(edges))
    initial, spin, frame = _frames(position, edges, segment == 0, linear, fields, data)
    right = np.flatnonzero(segment)
    left = right - 1

    def hinges(values):
        result = np.zeros((len(position), *values.shape[1:]), dtype=np.float32)
        result[start[right]] = 0.5 * values[left] + 0.5 * values[right]
        return result

    bending, torsion = data['bendingStiffness'], data['torsionStiffness']
    return CableMaterials(path, position, edges, curve, segment, initial, spin, data['initialTwist'],
                          bending, torsion, frame, hinges(bending), hinges(torsion))


def parse_usd_cable_materials(text: str) -> list[CableMaterials]:
    """Read self-contained USDA 1.0 text in declaration order, in metres.

    Scope and Xform containers are supported. Ordered translate, rotateXYZ
    (degrees), scale and affine matrix4d ops apply to points; directions use
    only the linear part, then project onto the world transverse plane.
    """
    if not isinstance(text, str):
        raise TypeError('expected USDA text')
    header = re.match(r'\s*#usda[ \t]+1\.0[ \t]*(?:(?:#|//)[^\r\n]*)?(?:[\r\n]|$)', text)
    if not header:
        raise ValueError('expected #usda 1.0 header')
    reader = _Reader(text[header.end():])
    tables = []

    def visit(prim, parent):
        path, kind, fields, children = prim
        try:
            world = _world(parent, fields)
            if kind == 'BasisCurves':
                tables.append(_table(path, fields, world))
        except ValueError as error:
            raise ValueError(f'{path}: {error}') from error
        for child in children:
            visit(child, world)

    roots = set()
    with np.errstate(over='ignore', invalid='ignore'):
        while reader.current:
            visit(reader.prim('', roots), np.eye(4))
    return tables
