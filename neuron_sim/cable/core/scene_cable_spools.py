"""Load explicit cable spool descriptions into static, environment-free tables."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="scene_cable_spools",
    summary="Validate cable spool descriptions and pack them into static path tables.",
    reference=(),
    kernel=(),
    static=(),
    host=("CableSpools", "load_cable_spools"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class CableSpools:
    axis: np.ndarray
    winding: np.ndarray
    spool_end: np.ndarray
    length: np.ndarray
    min_length: np.ndarray
    max_length: np.ndarray
    pathadr: np.ndarray
    pathnum: np.ndarray
    pathnode: np.ndarray


def _sequence(value, field, size=None):
    if (not isinstance(value, (Sequence, np.ndarray)) or isinstance(value, (str, bytes))
            or getattr(value, 'ndim', 1) != 1):
        raise ValueError(f'{field}: expected an ordered vector')
    if size is not None and len(value) != size:
        raise ValueError(f'{field}: expected {size} entries')
    return tuple(value)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _number(value, field):
    if _integer(value) or isinstance(value, (float, np.floating)):
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f'{field}: number out of range') from error
        if isfinite(number):
            return number
    raise ValueError(f'{field}: expected a finite real number')


def load_cable_spools(spools, nnode: int) -> CableSpools:
    """Load one mapping per path, preserving declaration order.

    ``ends`` is a pair of node IDs; optional ``guides`` lists intermediate
    node IDs from ends[0] to ends[1], all in [0, nnode). ``spool_end`` selects
    end 0 or 1. ``winding`` is +1 if positive right-hand rotation about
    ``axis`` pays out, -1 if it reels in. It never changes guide order.
    ``min_length <= length <= max_length`` specifies closed payout limits
    and initial payout in the same nonnegative length units.

    For row i, pathadr[i, 0] starts at the spool and pathadr[i, 1] at the
    other end. Each references pathnum[i] consecutive IDs in pathnode,
    including both ends. Reversing a route does not make it a new path.
    """
    if not _integer(nnode) or not 0 <= nnode <= np.iinfo(np.int32).max:
        raise ValueError('nnode: expected a nonnegative int32 count')
    spools = _sequence(spools, 'spools')
    count = len(spools)
    axis = np.empty((count, 3), np.float32)
    winding = np.empty(count, np.int32)
    spool_end = np.empty(count, np.int32)
    lengths = np.empty((3, count), np.float32)
    pathadr = np.empty((count, 2), np.int32)
    pathnum = np.empty(count, np.int32)
    nodes = []
    seen = {}
    required = {'ends', 'spool_end', 'axis', 'winding', 'length', 'min_length', 'max_length'}
    for index, spec in enumerate(spools):
        label = f'spools[{index}]'
        if not isinstance(spec, Mapping):
            raise ValueError(f'{label}: expected a mapping')
        if missing := required.difference(spec):
            raise ValueError(f'{label}: missing {sorted(missing)}')
        if extra := set(spec) - required - {'guides'}:
            raise ValueError(f'{label}: unknown fields {extra}')

        values = _sequence(spec['axis'], f'{label}.axis', 3)
        vector = np.array([_number(value, f'{label}.axis') for value in values])
        scale = np.max(np.abs(vector))
        if scale == 0:
            raise ValueError(f'{label}.axis: zero vector')
        vector /= scale
        axis[index] = vector / np.linalg.norm(vector)
        sign = _number(spec['winding'], f'{label}.winding')
        if sign not in (-1, 1):
            raise ValueError(f'{label}.winding: expected -1 or +1')
        winding[index] = sign

        lower, initial, upper = (
            _number(spec[key], f'{label}.{key}') for key in ('min_length', 'length', 'max_length')
        )
        if not 0 <= lower <= initial <= upper <= float(np.finfo(np.float32).max):
            raise ValueError(f'{label}: expected 0 <= min_length <= length <= max_length within float32 range')
        lengths[:, index] = lower, initial, upper

        end = spec['spool_end']
        if not _integer(end) or end not in (0, 1):
            raise ValueError(f'{label}.spool_end: expected 0 or 1')
        spool_end[index] = end
        first, last = _sequence(spec['ends'], f'{label}.ends', 2)
        guides = _sequence(spec.get('guides', ()), f'{label}.guides')
        path = (first, *guides, last)
        if any(not _integer(node) or not 0 <= node < nnode for node in path):
            raise ValueError(f'{label}.path: ends and guides must be integer IDs in [0, {nnode})')
        if len(set(path)) != len(path):
            raise ValueError(f'{label}.path: repeated node')
        key = min(path, path[::-1])
        if key in seen:
            raise ValueError(f'{label}: duplicate path of spools[{seen[key]}]')
        seen[key] = index
        if end == 1:
            path = path[::-1]
        pathadr[index] = len(nodes), len(nodes) + len(path)
        pathnum[index] = len(path)
        nodes.extend(path)
        nodes.extend(reversed(path))

    lower, initial, upper = lengths
    return CableSpools(axis, winding, spool_end, initial, lower, upper, pathadr, pathnum, np.asarray(nodes, np.int32))
