"""Read static linear USDA BasisCurves as local directed cable graphs."""

import re
from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import _NUMBER, _Parser
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_linear_curves",
    summary="Build directed cable graphs with node radii and edge lengths from linear USDA BasisCurves.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdLinearCurves", "parse_usda_linear_curves"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class UsdLinearCurves:
    name: str
    path: str
    points: np.ndarray
    curve_vertex_counts: np.ndarray
    wrap: str
    edges: np.ndarray
    radius: np.ndarray
    edge_length: np.ndarray


_ARRAYS = {'points': 'point3f', 'curveVertexCounts': 'int', 'widths': 'float'}


def _curves(name, path, fields):
    if fields.get('type', 'cubic') != 'linear':
        raise NotImplementedError(f'{path}: only explicit linear BasisCurves are supported')
    wrap = fields.get('wrap', 'nonperiodic')
    if wrap not in ('nonperiodic', 'periodic'):
        raise NotImplementedError(f'{path}: unsupported wrap {wrap}')
    missing = _ARRAYS.keys() - fields.keys()
    if missing:
        raise ValueError(f'{path}: missing {sorted(missing)}')
    counts = fields['curveVertexCounts']
    size = len(fields['points'])
    if any(count < 2 for count in counts) or sum(counts) != size:
        raise ValueError(f'{path}: curveVertexCounts must partition points into curves of at least two nodes')
    mode = fields.get('interpolation', 'vertex')
    sizes = {'constant': 1, 'uniform': len(counts), 'vertex': size, 'varying': size}
    if mode not in sizes:
        raise NotImplementedError(f'{path}: unsupported widths interpolation {mode}')
    widths = fields['widths']
    if len(widths) != sizes[mode] or any(width < 0 for width in widths):
        raise ValueError(f'{path}: invalid {mode} widths')
    with np.errstate(over='ignore'):
        points = np.asarray(fields['points'], dtype=np.float32).reshape(-1, 3)
        widths = np.asarray(widths, dtype=np.float32)
    if not np.isfinite(points).all() or not np.isfinite(widths).all():
        raise ValueError(f'{path}: points and widths must be finite in float32')
    counts = np.asarray(counts, dtype=np.int32)
    if mode == 'constant':
        widths = np.full(size, widths[0], dtype=np.float32)
    elif mode == 'uniform':
        widths = np.repeat(widths, counts)

    last = np.cumsum(counts) - 1
    start = np.arange(size, dtype=np.int32)
    if wrap == 'periodic':
        end = start + 1
        end[last] -= counts
    else:
        start = np.delete(start, last)
        end = start + 1
    edges = np.column_stack((start, end))
    with np.errstate(over='ignore'):
        length = np.hypot.reduce(points[end] - points[start], axis=1)
    if not np.isfinite(length).all():
        raise ValueError(f'{path}: edge length exceeds float32 range')
    return UsdLinearCurves(name, path, points, counts, wrap, edges, widths / 2, length)


class _CurveParser(_Parser):
    def token_value(self):
        value = self.take()
        if not re.fullmatch(r'"\w+"', value):
            raise ValueError(f'expected quoted token, got {value}')
        return value[1:-1]

    def widths(self):
        self.take('[')
        values = []
        while self.current != ']':
            value = self.take()
            if not _NUMBER.fullmatch(value):
                raise ValueError(f'expected numeric widths, got {value}')
            values.append(float(value))
            if self.current != ']':
                self.take(',')
        self.take(']')
        return values

    def property(self, fields):
        if self.current == 'uniform':
            self.take()
        dtype = self.take()
        if dtype != 'token':
            self.take('[')
            self.take(']')
        field = self.take()
        expected = 'token' if field in ('type', 'wrap', 'basis') else _ARRAYS.get(field)
        if expected is None:
            raise NotImplementedError(f'unsupported BasisCurves property: {field}')
        if dtype != expected or field in fields:
            raise ValueError(f'invalid type or duplicate declaration for {field}')
        self.take('=')
        if dtype == 'token':
            fields[field] = self.token_value()
        elif field == 'widths':
            fields[field] = self.widths()
            if self.current == '(':
                self.take('(')
                self.take('interpolation')
                self.take('=')
                fields['interpolation'] = self.token_value()
                self.take(')')
        else:
            fields[field] = self.array(field)
        if self.current == ';':
            self.take()

    KINDS = ('BasisCurves',)

    def prim(self, parent, siblings):
        started = self.begin(parent, siblings)
        if started is None:
            return []
        kind, name, path = started
        fields = {}
        children = set()
        descendants = []
        while self.current and self.current != '}':
            if self.current == 'def':
                descendants.extend(self.prim(path, children))
            elif kind == 'BasisCurves':
                self.property(fields)
            else:
                raise NotImplementedError(f'unsupported property on {path}: {self.current}')
        self.take('}')
        if kind == 'BasisCurves':
            descendants.insert(0, _curves(name, path, fields))
        return descendants


def parse_usda_linear_curves(text: str) -> list[UsdLinearCurves]:
    """Return one local graph per linear BasisCurves prim in declaration order.

    Points (N, 3), node radii (N,) and edge lengths (E,) are float32 in authored
    units. Counts and directed edges (E, 2) are int32. Widths are diameters;
    interpolation defaults to vertex and wrap to nonperiodic. BasisCurves are
    read under plain Scope/Xform containers; other prims are skipped, and a
    BasisCurves under a skipped (transformed, annotated or foreign) prim raises
    NotImplementedError. The layer metadata of a rigid stage is accepted:
    upAxis must be "Z", and metersPerUnit, when authored, must be 1. Invalid
    data raises ValueError and unsupported USD features raise
    NotImplementedError.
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
    parser = _CurveParser(text[header.end():], mixed=True)
    parser.unit_layer()
    roots = set()
    curves = []
    while parser.current:
        curves.extend(parser.prim('', roots))
    return curves
