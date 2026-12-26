"""Read local triangle data from a small, self-contained USDA subset."""

import re
from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="usda_mesh",
    summary="Read local triangle data from a small, self-contained USDA subset.",
    reference=(),
    kernel=(),
    static=(),
    host=("UsdaMesh", "parse_usda_meshes"),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class UsdaMesh:
    name: str
    path: str
    points: np.ndarray
    triangles: np.ndarray


_TOKEN = re.compile(r'\s+|#[^\r\n]*|//[^\r\n]*|"[^"\r\n]*"|[\w.:+-]+|.')
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
_FIELDS = {'points': 'point3f', 'faceVertexCounts': 'int', 'faceVertexIndices': 'int'}


_COMPOSITION = frozenset({'references', 'payload', 'payloads', 'subLayers', 'inherits', 'specializes', '@'})
_CONTAINERS = ('Scope', 'Xform')
_CLOSE = {'(': ')', '{': '}', '[': ']'}
# The layer metadata a rigid stage carries (the rigid reader of ns.usd.compile accepts the same keys).
_LAYER_KEYS = ('upAxis', 'metersPerUnit', 'kilogramsPerUnit', 'defaultPrim', 'framesPerSecond', 'timeCodesPerSecond')


def _words(text):
    for match in _TOKEN.finditer(text):
        token = match.group()
        if not token.isspace() and not token.startswith(('#', '//')):
            yield token


def _check(token, transforms=True):
    """Refuse a USD feature the readers do not read; ``transforms=False`` lets transform operations through."""
    if token in _COMPOSITION:
        raise NotImplementedError(f'unsupported USDA composition: {token}')
    if token in {'instanceable', 'PointInstancer', 'prototypes'}:
        raise NotImplementedError(f'unsupported USDA instancing: {token}')
    if token.endswith(('.timeSamples', '.spline')) or token in {'clips', 'startTimeCode', 'endTimeCode'}:
        raise NotImplementedError(f'unsupported USDA animation: {token}')
    if transforms and token.startswith('xformOp'):
        raise NotImplementedError(f'unsupported USDA transform: {token}')


def _tokens(text):
    for token in _words(text):
        _check(token)
        yield token


class _Parser:
    """Token reader of the USDA subset.

    With ``mixed=True`` a stage may hold prims this reader does not read, so one stage can hold rigid bodies,
    tetrahedral meshes, particles and curves together. A ``Scope`` or ``Xform`` with no metadata and no
    properties is a container whose children are read; any other prim this reader does not read (``KINDS``),
    and a container with metadata or properties (a transformed or physics prim), is skipped with its whole
    body. A skipped prim that holds a prim of ``KINDS`` raises NotImplementedError, since its transform or
    schema would be lost. Composition, instancing and animation are refused anywhere in the stage; transform
    operations only on the prims that are read. Without ``mixed`` every prim must be a container or a mesh.
    """

    KINDS = ('Mesh',)

    def __init__(self, text, *, mixed=False):
        self.mixed = mixed
        if mixed:
            self._list = list(_words(text))
            for token in self._list:
                _check(token, transforms=False)
            self._at = 0
        else:
            self.tokens = iter(list(_tokens(text)))
        self.current = self._next()
        self.meshes = []

    def _next(self):
        if not self.mixed:
            return next(self.tokens, '')
        if self._at >= len(self._list):
            return ''
        token = self._list[self._at]
        self._at += 1
        _check(token)
        return token

    def _close(self, index, opening):
        """The index after the token that closes ``opening``, whose body starts at ``index``."""
        closing, depth = _CLOSE[opening], 1
        while depth:
            if index >= len(self._list):
                raise ValueError(f'expected {closing}, got end of input')
            token = self._list[index]
            index += 1
            depth += (token == opening) - (token == closing)
        return index

    def _plain(self):
        """True when the current ``{`` opens a body that holds child ``def`` prims only (a plain container)."""
        if self.current != '{':
            return False
        words, index = self._list, self._at
        while index < len(words) and words[index] != '}':
            if words[index] != 'def':
                return False
            index += 3
            if index < len(words) and words[index] == '(':
                index = self._close(index + 1, '(')
            if index >= len(words) or words[index] != '{':
                return False
            index = self._close(index + 1, '{')
        return True

    def _skip(self, path, kind):
        """Skip the prim whose metadata or body starts at the current token, refusing one that holds ``KINDS``."""
        if self.current == '(':
            self._at = self._close(self._at, '(')
            self.current = self._next()
        if self.current != '{':
            raise ValueError(f'{path}: expected {{, got {self.current or "end of input"}')
        end = self._close(self._at, '{')
        body = self._list[self._at:end - 1]
        self._at = end
        self.current = self._next()
        for index, token in enumerate(body[:-1]):
            if token == 'def' and body[index + 1] in self.KINDS:
                raise NotImplementedError(
                    f'{path}: a {body[index + 1]} prim inside a {kind} with metadata, properties or a type this '
                    'reader skips is not read (its transform or schema would be lost); author it under a plain '
                    'Scope or Xform, in its own frame')

    def begin(self, parent, siblings):
        """Start the next prim: ``(kind, name, path)`` with its ``{`` taken, or None when it was skipped."""
        self.take('def')
        kind = self.take()
        known = kind in _CONTAINERS or kind in self.KINDS
        if not known and not self.mixed:
            raise NotImplementedError(f'unsupported USDA prim: {kind}')
        quoted = self.take()
        if not re.fullmatch(r'"[A-Za-z_][A-Za-z_0-9]*"', quoted):
            raise ValueError(f'invalid prim name: {quoted}')
        name = quoted[1:-1]
        path = f'{parent}/{name}'
        if name in siblings:
            raise ValueError(f'duplicate prim: {path}')
        siblings.add(name)
        if self.mixed and (not known or (kind in _CONTAINERS and not self._plain())):
            self._skip(path, kind)
            return None
        self.take('{')
        return kind, name, path

    def layer(self):
        """Read the optional layer metadata of a mixed stage: a dict of the keys of ``_LAYER_KEYS``.

        Numbers must be positive and finite. ``upAxis`` must be ``"Z"``: the deformable readers return the
        authored axes, while the rigid reader turns a Y-up stage to Z-up, so a Y-up stage would put the two
        apart. Other keys raise NotImplementedError.
        """
        metadata = {}
        if self.current != '(':
            return metadata
        self.take('(')
        while self.current != ')':
            key = self.take()
            if key not in _LAYER_KEYS:
                raise NotImplementedError(f'unsupported stage metadata: {key}')
            if key in metadata:
                raise ValueError(f'duplicate {key}')
            self.take('=')
            if key in ('upAxis', 'defaultPrim'):
                value = self.take()
                if not re.fullmatch(r'"[A-Za-z_][A-Za-z_0-9]*"', value):
                    raise ValueError(f'invalid {key}: {value}')
                value = value[1:-1]
                if key == 'upAxis' and value != 'Z':
                    raise NotImplementedError(
                        f'upAxis = "{value}": the deformable readers return the authored axes and do not turn a '
                        'stage to Z up; author the stage with upAxis = "Z"')
            else:
                try:
                    value = self.coordinate()
                except ValueError as error:
                    raise ValueError(f'invalid {key}') from error
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f'{key} must be positive and finite')
            metadata[key] = value
            if self.current == ';':
                self.take()
        self.take(')')
        return metadata

    def unit_layer(self):
        """``layer()`` for readers that return authored units: ``metersPerUnit``, when authored, must be 1."""
        metadata = self.layer()
        scale = metadata.get('metersPerUnit', 1.)
        if scale != 1:
            raise NotImplementedError(
                f'metersPerUnit = {scale:g}: this reader returns the values as authored and applies no unit; '
                'author the stage with metersPerUnit = 1 or leave it out and scale the arrays yourself')
        return metadata

    def take(self, expected=None):
        token = self.current
        if not token or (expected is not None and token != expected):
            raise ValueError(f'expected {expected or "token"}, got {token or "end of input"}')
        self.current = self._next()
        return token

    def coordinate(self):
        token = self.take()
        if not _NUMBER.fullmatch(token):
            raise ValueError(f'points require finite numeric coordinates, got {token}')
        return float(token)

    def array(self, field):
        self.take('[')
        values = []
        while self.current != ']':
            if field == 'points':
                self.take('(')
                point = [self.coordinate()]
                for _ in range(2):
                    self.take(',')
                    point.append(self.coordinate())
                self.take(')')
                values.append(point)
            else:
                token = self.take()
                if not re.fullmatch(r'[+-]?[0-9]+', token):
                    raise ValueError(f'{field} requires integers, got {token}')
                values.append(int(token))
            if self.current != ']':
                self.take(',')
        self.take(']')
        return values

    def property(self, fields):
        if self.current == 'uniform':
            self.take()
        dtype = self.take()
        if self.current != '[' and dtype not in ('point3f', 'int'):
            raise NotImplementedError(f'unsupported USDA property type: {dtype}')
        self.take('[')
        self.take(']')
        field = self.take()
        if field not in _FIELDS:
            raise NotImplementedError(f'unsupported USDA property: {field}')
        if dtype != _FIELDS[field] or field in fields:
            raise ValueError(f'invalid type or duplicate declaration for {field}')
        self.take('=')
        fields[field] = self.array(field)
        if self.current == ';':
            self.take()

    def prim(self, parent, siblings):
        started = self.begin(parent, siblings)
        if started is None:
            return
        kind, name, path = started
        fields = {}
        children = set()
        position = len(self.meshes)
        while self.current and self.current != '}':
            if self.current == 'def':
                self.prim(path, children)
            elif kind == 'Mesh':
                self.property(fields)
            else:
                raise NotImplementedError(f'unsupported property on {path}: {self.current}')
        self.take('}')
        if kind == 'Mesh':
            self.meshes.insert(position, _mesh(name, path, fields))


def _mesh(name, path, fields):
    missing = _FIELDS.keys() - fields.keys()
    if missing:
        raise ValueError(f'{path}: missing {sorted(missing)}')
    counts = fields['faceVertexCounts']
    indices = fields['faceVertexIndices']
    if any(count != 3 for count in counts):
        raise NotImplementedError(f'{path}: non-triangle faceVertexCounts are unsupported')
    if len(indices) != 3 * len(counts):
        raise ValueError(f'{path}: faceVertexIndices length does not match faceVertexCounts')
    with np.errstate(over='ignore'):
        points = np.asarray(fields['points'], dtype=np.float32).reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError(f'{path}: points must be finite in float32')
    if any(index < 0 or index >= len(points) for index in indices):
        raise ValueError(f'{path}: faceVertexIndices out of range')
    triangles = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    return UsdaMesh(name, path, points, triangles)


def parse_usda_meshes(text: str) -> list[UsdaMesh]:
    """Parse USDA 1.0 text in declaration order, without scene composition.

    Mesh prims with the three geometry arrays are read, under plain Scope/Xform
    containers. Other prims (rigid bodies, physics prims, other geometry) are
    skipped, so the stage may also hold what the other readers read; a Mesh
    under a skipped prim raises NotImplementedError. The layer metadata of a
    rigid stage is accepted (upAxis must be "Z"; metersPerUnit, when authored,
    must be 1, since points are returned as authored). Return independent
    (N, 3) float32 points and (F, 3) int32 local triangles. Malformed data
    raises ValueError; unsupported features raise NotImplementedError. No
    files are opened.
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
    parser = _Parser(text[header.end():], mixed=True)
    parser.unit_layer()
    roots = set()
    while parser.current:
        parser.prim('', roots)
    return parser.meshes
