"""Static directed cable topology from sampled branches and explicit endpoint ties."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_scene_layout",
    summary="Static directed cable topology built from sampled branches and endpoint ties.",
    reference=(),
    kernel=(),
    static=(),
    host=("CableCurve", "CableSceneLayout", "build_cable_scene_layout"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True, eq=False)
class CableCurve:
    """Ordered (n, 3) samples and positive cross-sectional area, scalar or per segment."""

    points: ArrayLike
    area: ArrayLike
    closed: bool = False


@dataclass(frozen=True, eq=False)
class CableSceneLayout:
    reference_position: np.ndarray
    edges: np.ndarray
    rest_length: np.ndarray
    area: np.ndarray
    fixed: np.ndarray
    branch_id: np.ndarray
    segment_id: np.ndarray
    sample_node: tuple[np.ndarray, ...]


def _real(value, name):
    try:
        raw = np.asarray(value)
    except ValueError as error:
        raise ValueError(f'{name}: inconsistent array shape') from error
    if raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name}: expected real numbers')
    return raw


def _pair(value):
    return isinstance(value, (tuple, list, np.ndarray)) and getattr(value, 'ndim', 1) > 0 and len(value) == 2


def build_cable_scene_layout(curves, connections=(), fixed=(), *, dtype=np.float64) -> CableSceneLayout:
    """Build one static layout, numbering nodes by first occurrence, not by position.

    Each CableCurve is one branch. Closed curves omit the repeated first sample;
    the final segment runs back to sample 0. Connections are pairs of (branch,
    sample) endpoints at identical input positions; fixed lists endpoints.
    Use zero-based first/last indices (only 0 for a closed seam). Ties are
    transitive and fixing any member fixes the shared node. sample_node maps
    every input sample to its node; branch_id and segment_id index each edge
    by input curve and local starting sample, respectively.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('expected float32 or float64')
    curves = tuple(curves)
    points, areas, counts = [], [], []
    endpoint_positions = {}
    offsets = [0]
    for branch, curve in enumerate(curves):
        name = f'curve {branch}'
        if not isinstance(curve.closed, (bool, np.bool_)):
            raise ValueError(f'{name}: closed must be boolean')
        source = _real(curve.points, name)
        with np.errstate(over='ignore'):
            samples = source.astype(dtype, copy=False)
            area = _real(curve.area, f'{name} area').astype(dtype, copy=False)
        minimum = 3 if curve.closed else 2
        if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) < minimum:
            raise ValueError(f'{name}: expected (n, 3) points with n >= {minimum}')
        bad = np.flatnonzero(~np.isfinite(samples).all(axis=1))
        if bad.size:
            raise ValueError(f'{name} sample {bad[0]}: nonfinite position')
        count = len(samples) if curve.closed else len(samples) - 1
        if area.shape not in ((), (count,)):
            raise ValueError(f'{name}: expected scalar area or {count} areas')
        area = np.broadcast_to(area, (count,))
        bad = np.flatnonzero(~np.isfinite(area) | (area <= 0))
        if bad.size:
            raise ValueError(f'{name} segment {bad[0]}: area must be finite and positive')
        areas.append(area)
        points.append(samples)
        counts.append(count)
        endpoint_positions[offsets[-1]] = source[0]
        offsets.append(offsets[-1] + len(samples))
        endpoint_positions[offsets[-1] - 1] = source[-1]

    positions = np.concatenate(points) if points else np.empty((0, 3), dtype)
    parent = np.arange(len(positions))

    def endpoint(ref, context):
        if not _pair(ref) or not all(
            isinstance(index, (int, np.integer)) and not isinstance(index, bool) for index in ref
        ):
            raise ValueError(f'{context}: expected integer (curve, sample) endpoint')
        branch, sample = map(int, ref)
        if not 0 <= branch < len(curves):
            raise ValueError(f'{context}: unknown curve {branch}')
        if sample != 0 and (curves[branch].closed or sample != len(points[branch]) - 1):
            raise ValueError(f'{context}: curve {branch} sample {sample} is not an endpoint')
        return offsets[branch] + sample

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for number, pair in enumerate(connections):
        context = f'connection {number}'
        if not _pair(pair):
            raise ValueError(f'{context}: expected two endpoints')
        left, right = (endpoint(ref, context) for ref in pair)
        if left == right:
            raise ValueError(f'{context}: self connection {pair}')
        if not np.array_equal(endpoint_positions[left], endpoint_positions[right]):
            raise ValueError(f'{context}: conflicting reference positions for {pair}')
        first, second = sorted((root(left), root(right)))
        parent[second] = first

    roots = np.fromiter((root(index) for index in range(len(parent))), dtype=np.intp)
    representatives, node = np.unique(roots, return_inverse=True)
    reference = positions[representatives]
    pinned = np.zeros(len(reference), dtype=bool)
    for number, ref in enumerate(fixed):
        pinned[node[endpoint(ref, f'fixed {number}')]] = True

    sample_node = tuple(node[start:stop].astype(np.int32) for start, stop in pairwise(offsets))
    edges = np.empty((sum(counts), 2), dtype=np.int32)
    segment_id = np.empty(len(edges), dtype=np.int32)
    cursor = 0
    for ids, count in zip(sample_node, counts, strict=True):
        span = slice(cursor, cursor + count)
        edges[span, 0] = ids[:count]
        edges[span, 1] = np.roll(ids, -1)[:count]
        segment_id[span] = np.arange(count)
        cursor += count
    branch_id = np.repeat(np.arange(len(curves), dtype=np.int32), counts)
    with np.errstate(over='ignore'):
        length = np.hypot.reduce(reference[edges[:, 1]] - reference[edges[:, 0]], axis=1)
    bad = np.flatnonzero(~np.isfinite(length) | (length == 0))
    if bad.size:
        edge = bad[0]
        raise ValueError(f'curve {branch_id[edge]} segment {segment_id[edge]}: zero or nonfinite length')
    area = np.concatenate(areas) if areas else np.empty(0, dtype)
    return CableSceneLayout(reference, edges, length, area, pinned, branch_id, segment_id, sample_node)
