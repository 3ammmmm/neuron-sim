"""Static USDA Points as per-prim particle initial conditions."""

import re
from dataclasses import dataclass

import numpy as np

from neuron_sim.io.usd_geometry.usda_mesh import _Parser
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usd_particle_points",
    summary="Read USDA Points prims as particle positions, velocities, widths and sorted ids.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdParticlePoints", "parse_usd_particle_points"),
    device_entry=None,
    status="reference",
    internal=False,
)

_TYPES = {'points': 'point3f', 'velocities': 'vector3f', 'widths': 'float', 'ids': 'int64'}


@dataclass(frozen=True, eq=False)
class UsdParticlePoints:
    """Rows keyed by (path, ids[row]); source_index maps back to authored rows."""

    path: str
    ids: np.ndarray
    source_index: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    widths: np.ndarray | None


def _scaled(values, scale, field):
    with np.errstate(over='ignore', invalid='ignore'):
        result = (np.asarray(values, dtype=np.float64) * scale).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f'{field} must be finite in float32 after conversion')
    return result


def _record(path, fields, scale):
    if 'points' not in fields:
        raise ValueError('missing points')
    position = _scaled(fields['points'], scale, 'points').reshape(-1, 3)
    count = len(position)
    for field in ('ids', 'velocities'):
        if field in fields and len(fields[field]) != count:
            raise ValueError(f'{field} length must match points')
    if 'ids' in fields:
        try:
            ids = np.asarray(fields['ids'], dtype=np.int64)
        except OverflowError as error:
            raise ValueError('ids outside signed int64 range') from error
    else:
        ids = np.arange(count, dtype=np.int64)
    order = np.argsort(ids)
    ids = ids[order]
    if np.any(ids[1:] == ids[:-1]):
        raise ValueError('duplicate ids')

    velocity = np.zeros_like(position)
    if 'velocities' in fields:
        velocity = _scaled(fields['velocities'], scale, 'velocities').reshape(-1, 3)[order]
    widths = None
    if 'widths' in fields:
        values = fields['widths']
        mode = fields.get('interpolation')
        constant = mode == 'constant' or (mode is None and len(values) == 1)
        if len(values) != (1 if constant else count):
            raise ValueError('widths length incompatible with points or interpolation')
        if any(value < 0 for value in values):
            raise ValueError('widths must be nonnegative')
        widths = np.broadcast_to(_scaled(values, scale, 'widths'), (count,))[order]
    return UsdParticlePoints(path, ids, order, position[order], velocity, widths)


class _PointsParser(_Parser):
    KINDS = ('Points',)

    def stage_scale(self):
        """The stage's metres per unit (default 0.01), from the layer metadata a rigid stage carries."""
        return self.layer().get('metersPerUnit', 0.01)

    def widths(self, fields):
        self.take('[')
        values = []
        while self.current != ']':
            values.append(self.coordinate())
            if self.current != ']':
                self.take(',')
        self.take(']')
        if self.current == '(':
            self.take('(')
            self.take('interpolation')
            self.take('=')
            mode = self.take()
            if mode not in ('"constant"', '"vertex"', '"varying"'):
                raise NotImplementedError(f'unsupported widths interpolation: {mode}')
            fields['interpolation'] = mode[1:-1]
            self.take(')')
        return values

    def property(self, fields):
        if self.current == 'uniform':
            self.take()
        dtype = self.take()
        self.take('[')
        self.take(']')
        field = self.take()
        if field not in _TYPES:
            raise NotImplementedError(f'unsupported Points property: {field}')
        if dtype != _TYPES[field]:
            raise ValueError(f'type mismatch for {field}: expected {_TYPES[field]}[], got {dtype}[]')
        if field in fields:
            raise ValueError(f'duplicate declaration for {field}')
        self.take('=')
        try:
            if field == 'widths':
                fields[field] = self.widths(fields)
            else:
                fields[field] = self.array('ids' if field == 'ids' else 'points')
        except ValueError as error:
            raise ValueError(f'{field}: {error}') from error
        if self.current == ';':
            self.take()

    def prim(self, parent, siblings):
        started = self.begin(parent, siblings)
        if started is None:
            return []
        kind, _, path = started
        fields = {}
        children = set()
        records = []
        while self.current and self.current != '}':
            if self.current == 'def':
                records.extend(self.prim(path, children))
            elif kind == 'Points':
                try:
                    self.property(fields)
                except ValueError as error:
                    raise ValueError(f'{path}: {error}') from error
            else:
                raise NotImplementedError(f'unsupported property on {path}: {self.current}')
        self.take('}')
        if kind == 'Points':
            try:
                records.insert(0, _record(path, fields, self.scale))
            except ValueError as error:
                raise ValueError(f'{path}: {error}') from error
        return records


def parse_usd_particle_points(text: str) -> list[UsdParticlePoints]:
    """Read self-contained USDA in declaration order, sorting each set by signed int64 ID.

    Local float32 position and velocity are (N, 3) in m and m/s. USD velocities
    are per second, not per time code. Default units are centimeters. Missing
    IDs use source rows, missing velocities are zero, absent widths stay None.
    Authored widths are visual diameters in meters, never mass or material.
    Points are read under plain Scope/Xform containers; other prims (rigid
    bodies, physics prims, meshes, curves) are skipped, so one stage can feed
    every reader, and a Points prim under a skipped prim raises
    NotImplementedError. The layer metadata of a rigid stage is accepted;
    upAxis must be "Z".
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
    parser = _PointsParser(text[header.end():], mixed=True)
    parser.scale = parser.stage_scale()
    roots = set()
    records = []
    while parser.current:
        records.extend(parser.prim('', roots))
    return records
