"""Static, z-fastest MPM grid boundary indices for explicit scene declarations."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from math import isfinite, prod
from numbers import Integral, Real
from types import MappingProxyType

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scene_mpm_boundary",
    summary="Static MPM grid boundary node indices and conflict tables for declared scene regions.",
    reference=(),
    kernel=(),
    static=(),
    host=("Region", "BoundaryIndex", "load_mpm_boundary"),
    device_entry=None,
    status="reference",
    internal=False,
)

_FACES = ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')
_Span = tuple[int, int]
_Key = tuple[int, int]


@dataclass(frozen=True)
class Region:
    """Half-open node spans on the two remaining axes in xyz order; None covers the face.

    normal blocks inward relative motion; sticky prescribes the entire velocity.
    motion names a velocity source (None means stationary). Mask bit i selects
    material i; None selects all. Periodic declarations take only face and kind.
    """

    face: str
    kind: str
    bounds: tuple[_Span, _Span] | None = None
    motion: str | None = None
    material_mask: int | None = None
    priority: int = 0
    friction: float = 0.0


@dataclass(frozen=True)
class BoundaryIndex:
    grid_shape: tuple[int, int, int]
    nmaterial: int
    motions: Mapping[str, tuple[float, float, float]]
    regions: tuple[Region, ...]
    periodic: tuple[bool, bool, bool]
    region_nodes: tuple[tuple[int, ...], ...]
    active: Mapping[_Key, tuple[int, ...]]
    conflicts: Mapping[_Key, tuple[int, ...]]


def _integer(value, field):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f'{field} must be an integer')
    return int(value)


def _real(value, field):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f'{field} must be finite and real')
    return float(value)


def _source_table(motions):
    table = {}
    for name, velocity in motions.items():
        if not isinstance(name, str) or not name.strip() or len(velocity) != 3:
            raise ValueError('motion needs a nonempty name and three velocity components')
        table[name] = tuple(_real(component, 'velocity') for component in velocity)
    return MappingProxyType(table)


def _normalize(region, shape, nmaterial, motions):
    if not isinstance(region, Region) or region.face not in _FACES:
        raise ValueError('expected a Region on x-, x+, y-, y+, z- or z+')
    priority = _integer(region.priority, 'priority')
    friction = _real(region.friction, 'friction')
    if region.kind == 'periodic':
        if region != Region(region.face, 'periodic'):
            raise ValueError('periodic face cannot have local constraints')
        return region
    if region.kind not in ('normal', 'sticky'):
        raise ValueError('unknown boundary kind')
    if friction < 0 or (friction and region.kind != 'normal'):
        raise ValueError('only normal boundaries accept nonnegative friction')
    if region.motion is not None and region.motion not in motions:
        raise ValueError(f'unknown motion: {region.motion}')
    mask = (1 << nmaterial) - 1 if region.material_mask is None else _integer(region.material_mask, 'material_mask')
    if mask <= 0 or mask.bit_length() > nmaterial:
        raise ValueError('material_mask is empty or out of range')
    axis = _FACES.index(region.face) // 2
    sizes = shape[:axis] + shape[axis + 1:]
    bounds = region.bounds if region.bounds is not None else tuple((0, size) for size in sizes)
    spans = []
    for span, size in zip(bounds, sizes, strict=True):
        start, stop = (_integer(index, 'bounds') for index in span)
        if not 0 <= start < stop <= size:
            raise ValueError(f'invalid bounds on {region.face}')
        spans.append((start, stop))
    return Region(region.face, region.kind, tuple(spans), region.motion, mask, priority, friction)


def _nodes(region, shape):
    axis, side = divmod(_FACES.index(region.face), 2)
    ranges = [range(*span) for span in region.bounds]
    ranges.insert(axis, (side * (shape[axis] - 1),))
    return tuple((ix * shape[1] + iy) * shape[2] + iz for ix, iy, iz in product(*ranges))


def _resolve(key, ids, regions):
    winners = {}
    for index in ids:
        current = regions[index]
        if current.priority != regions[ids[0]].priority:
            break
        if current.face in winners:
            other = winners[current.face]
            previous = regions[other]
            if (current.kind, current.motion, current.friction) != (previous.kind, previous.motion, previous.friction):
                raise ValueError(f'conflicting regions {other}, {index} at node/material {key}')
            continue
        for other in winners.values():
            previous = regions[other]
            coupled = 'sticky' in (previous.kind, current.kind) or previous.face[0] == current.face[0]
            if coupled and previous.motion != current.motion:
                raise ValueError(f'incompatible motions at node/material {key}')
        winners[current.face] = index
    return tuple(winners.values())


def load_mpm_boundary(grid_shape, nmaterial, regions, motions=None) -> BoundaryIndex:
    """Snapshot named constant velocities and regions, without allocating grid state.

    Region IDs are declaration offsets. Periodic pairs set axis flags, not wall
    nodes. For each (flat node, material), conflicts lists all overlapping IDs
    by descending priority, then input order. Only the top tier is active;
    identical same-face conditions coalesce, distinct faces coexist in order.
    Sticky or coincident opposite walls require a common motion source.
    """
    shape = tuple(_integer(size, 'grid_shape') for size in grid_shape)
    if len(shape) != 3 or min(shape) <= 0 or prod(shape) > 2**31 - 1:
        raise ValueError('grid_shape needs three positive dimensions with int32 node count')
    nmaterial = _integer(nmaterial, 'nmaterial')
    if nmaterial <= 0:
        raise ValueError('nmaterial must be positive')
    sources = _source_table({} if motions is None else motions)
    regions = tuple(_normalize(region, shape, nmaterial, sources) for region in regions)
    faces = [region.face for region in regions if region.kind == 'periodic']
    periodic = tuple(axis + '-' in faces for axis in 'xyz')
    if len(set(faces)) != len(faces) or periodic != tuple(axis + '+' in faces for axis in 'xyz'):
        raise ValueError('periodic faces must form unique opposite pairs')
    if any(region.face in faces and region.kind != 'periodic' for region in regions):
        raise ValueError('periodic face cannot also be constrained')

    nodes = tuple(() if region.kind == 'periodic' else _nodes(region, shape) for region in regions)
    candidates = defaultdict(list)
    for index, region in enumerate(regions):
        mask = region.material_mask
        while mask:
            bit = mask & -mask
            material = bit.bit_length() - 1
            for node in nodes[index]:
                candidates[node, material].append(index)
            mask ^= bit
    active, conflicts = {}, {}
    for key, ids in candidates.items():
        ids.sort(key=lambda index: -regions[index].priority)
        if len(ids) > 1:
            conflicts[key] = tuple(ids)
        active[key] = _resolve(key, ids, regions)
    return BoundaryIndex(shape, nmaterial, sources, regions, periodic, nodes,
                         MappingProxyType(active), MappingProxyType(conflicts))
