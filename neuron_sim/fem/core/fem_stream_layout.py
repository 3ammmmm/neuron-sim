"""The streamed FEM stages: groups, windows and loop segments that walk one environment's mesh through SBUF.

The wide path (``fem_wide_layout``, design note ``docs/design/device-scene-size.md`` section 5.4) keeps one
environment's whole mesh in SBUF, spread over the 128 partitions of a launch, so its ``material`` stage binds at
about 73,000 tetrahedra. The streamed path (design note section 5.1, step 13) keeps the fields in HBM, exactly
as the wide path stores them (``layout.Placement(128, "wide")``, mesh order), and walks them through SBUF a few
rows at a time with ``nl.fori_loop``. This module is its host side: NumPy only, no device toolchain. Only the
streamed stages of ``fem_resident`` and the builder's size check call it; a mesh that fits one partition, and a
mesh whose wide stages fit, never reach it.

Passes
------
Each stage walks one pass. A pass has ``rows`` target rows (rows of 128 elements or nodes), visited in groups of
``block`` rows. Group ``g`` covers rows ``starts[g] .. starts[g] + block - 1``: ``g * block``, except the last
group, which ends at the last row (``rows - block``) and so may repeat rows of the group before it. A repeated
row is computed again from the same inputs and written again with the same bits, so the overlap changes no
value.

- ``"rows"``: a per-row pass with no exchange (``material`` over element rows, ``advance`` over node rows).
- ``"elements"``: element groups that read a window of node rows (``deform`` and ``load``: the corner gathers).
- ``"nodes"``: node groups that read a window of element rows (``reduce``: the corner-to-node sums, as a
  gather-sum in node order, so no node row is written by two groups with different values).

Windows
-------
A group of an exchange pass reads ``window`` consecutive source rows starting at ``lows[g]``; the window holds
every source row the group's items meet (``fem_wide_layout``'s schedules). The device takes the corner table
rows of the group (element pass) or of the window (node pass), subtracts ``128 * base`` from the local slots
(``base``: the window start for an element pass, the group's first node row for a node pass), and runs the
exchange ops of ``runtime.exchange_ops`` on the group and its window as on a small wide mesh. The relative
schedules are the union over all groups of the blocks each group meets, relative to its window, so one op
stream serves every group. A block in the union that a group does not meet adds exact zeros when the window's
values are finite: then gathers and sums equal the wide path's, signed zeros aside (see ``gather`` and
``scatter``). A NaN or an infinity in a window row reaches, through ``0 * NaN``, every output of every group whose
union visits that row's block, outputs the wide path (which visits only the blocks a row meets) can leave
finite; it stays inside its environment, which has all 128 partitions to itself.

Segments
--------
``nl.fori_loop`` runs one op stream with offsets that are affine in the loop counter. So the groups are split
into segments: within a segment, group ``first + k`` starts at target row ``target + k * block`` and window row
``low + k * stride``. The windows are chosen greedily: the narrowest window (plus a slack of at most
``Blocks.slack`` rows, tried in turn until the pass needs few segments) for which every group fits, then
segments as long as one integer stride keeps every window of the segment around its group's rows. A wider
window costs SBUF, more segments cost instructions: ``Blocks.slack`` 0 keeps the narrowest windows, which the
builder falls back to when the wider ones do not fit one partition. A regular mesh in mesh order needs a handful
of segments; a group alone in its segment runs once, unrolled.

Host models
-----------
``gather`` and ``scatter`` run the device's group order on the host with ``exchange_ops.reference``: they are
what the streamed stages compute, and agree with ``fem_wide_layout.gather`` and ``scatter`` (the wide host
model), exactly up to the sign of zero, for finite values (they refuse others). ``check`` replays the windows
and schedules and refuses a plan in which a group's items meet a source row outside its window or outside the
union schedules. ``mesh_plan`` is the checked plan of a mesh, kept for the last few meshes, so that the builder's
size check, ``step_fem``'s choice and the kernel build of one mesh lay it out and plan it once.
"""

import hashlib
from typing import NamedTuple

import numpy as np

from neuron_sim.fem.core import fem_wide_layout
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.exchange_ops import reference as exchange
from neuron_sim.runtime.exchange_ops import static

OPERATOR = Operator(
    name="fem_stream_layout",
    summary="Plan the streamed FEM stages: groups of rows, source windows, loop segments and union schedules.",
    reference=("gather", "scatter"),
    kernel=(),
    static=("KINDS", "Blocks", "DEFAULT_BLOCKS", "Segment", "StreamPass", "FemStreamPlan", "StreamCounts",
            "rows_pass", "element_pass", "node_pass", "plan", "mesh_plan", "check", "exchange_counts", "gather",
            "scatter"),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

_BLOCK = static.BLOCK
KINDS = ('rows', 'elements', 'nodes')
# Window slack tried in turn, in source rows, up to ``Blocks.slack``: the first that needs at most
# ``_segment_limit`` segments wins.
_SLACKS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
# Largest window stride tried, in source rows per group. Below it, the largest step of the windows' first rows
# (plus one) is enough: if some stride keeps a run of groups inside their windows, one no larger does too.
_MAX_STRIDE = 64
# Meshes whose layout (``fem_wide_layout.build``) and plans ``mesh_plan`` keeps, most recent last.
_LAYOUTS_KEPT, _PLANS_KEPT = 2, 16
_LAYOUTS, _PLANS = {}, {}


class Blocks(NamedTuple):
    """Target rows per group of each pass, and the SBUF buffers per stage.

    elements  element rows per group of ``deform`` and ``load`` (the corner gathers).
    nodes     node rows per group of ``reduce`` (the corner sums).
    rows      rows per group of ``material`` (element rows) and ``advance`` (node rows).
    buffers   1, or 2: two sets of SBUF tiles, and each loop iteration runs two groups, one on each set, so the
              loads of one group can overlap the operations of the other.
    slack     the most source rows a window of ``deform``, ``load`` and ``reduce`` may add past the narrowest
              one to cut the loop segments (fewer instructions, more SBUF); 0 keeps the narrowest windows.

    A block larger than its pass's rows is clamped to them. Kept in ``model.stat`` (``step_fem.STREAM_KEY``) as
    a plain tuple.
    """

    elements: int = 4
    nodes: int = 2
    rows: int = 64
    buffers: int = 2
    slack: int = _SLACKS[-1]


DEFAULT_BLOCKS = Blocks()


class Segment(NamedTuple):
    """Groups ``first .. first + count - 1`` of a pass: group ``first + k`` starts at target row
    ``target + k * block`` and reads source rows from ``low + k * stride`` (``low`` and ``stride`` are 0 for a
    ``"rows"`` pass)."""

    first: int
    count: int
    target: int
    low: int
    stride: int


class StreamPass(NamedTuple):
    """One pass of the streamed stages (see the module docstring).

    kind         one of :data:`KINDS`.
    rows         target rows; ``block`` target rows per group (at most ``rows``).
    source_rows  rows of the windowed source (0 for ``"rows"``); ``window`` source rows per group.
    starts       first target row of each group; ``lows`` first window row of each group.
    segments     the :class:`Segment` s, in group order, that cover every group once.
    schedules    ``"elements"``: four gather schedules (one per corner), each with ``block`` entries of window
                 rows; ``"nodes"``: one scatter schedule of ``block`` entries of window rows; ``"rows"``: ().
    """

    kind: str
    rows: int
    block: int
    source_rows: int
    window: int
    starts: tuple
    lows: tuple
    segments: tuple
    schedules: tuple

    @property
    def groups(self):
        return len(self.starts)

    @property
    def bases(self):
        """The row whose slots the device subtracts from the corner table of each group: the window start of an
        element pass, the first target row of a node pass (empty for a ``"rows"`` pass)."""
        if self.kind == 'elements':
            return self.lows
        return self.starts if self.kind == 'nodes' else ()

    def base_stride(self, segment):
        """Rows ``bases`` advances from one group of ``segment`` to the next."""
        return segment.stride if self.kind == 'elements' else self.block


class FemStreamPlan(NamedTuple):
    """The passes of the five streamed stages of one mesh at 128 partitions per environment.

    ``layout`` is the step-7 layout in mesh order (``fem_wide_layout.build(order="none")``); ``elements`` serves
    ``deform`` and ``load``, ``material`` and ``advance`` are ``"rows"`` passes over element and node rows,
    ``nodes`` serves ``reduce``. ``blocks`` are the :class:`Blocks` asked for.
    """

    layout: fem_wide_layout.FemWideLayout
    blocks: Blocks
    elements: StreamPass
    material: StreamPass
    nodes: StreamPass
    advance: StreamPass


class StreamCounts(NamedTuple):
    """Matrix-engine work of one step of the streamed stages, against the wide stages' (one environment).

    ``gather``: matmuls of one four-corner gather (``deform`` runs two, ``load`` one; each with a transpose).
    ``scatter``: matmuls of one four-term scatter (``reduce`` runs three). ``wide_gather`` and ``wide_scatter``:
    the same on the wide stages. ``groups``: groups of the five stages; ``segments``: their segments.
    """

    gather: int
    scatter: int
    wide_gather: int
    wide_scatter: int
    groups: tuple
    segments: tuple


def _count(value, name, low=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < low:
        raise ValueError(f'{name} must be an int >= {low}, got {value!r}')
    return int(value)


def _blocks(blocks):
    if not isinstance(blocks, (tuple, list)) or len(blocks) > len(Blocks._fields):
        raise ValueError(f'blocks must be a Blocks or a tuple of at most {len(Blocks._fields)} ints, got {blocks!r}')
    blocks = Blocks(*blocks)
    for name, value in blocks._asdict().items():
        _count(value, f'blocks.{name}', 0 if name == 'slack' else 1)
    if blocks.buffers not in (1, 2):
        raise ValueError(f'blocks.buffers must be 1 or 2, got {blocks.buffers}')
    return Blocks(*(int(value) for value in blocks))


def _starts(rows, block):
    """``(block, starts)``: the block clamped to ``rows`` and the first row of every group, the last one
    ending at the last row."""
    rows = _count(rows, 'rows')
    block = min(_count(block, 'block'), rows)
    count = -(-rows // block)
    return block, tuple(group * block for group in range(count - 1)) + (rows - block,)


def rows_pass(rows, block):
    """A ``"rows"`` pass over ``rows`` target rows in groups of ``block``: one segment for the groups at
    ``g * block``, and the last group alone when it overlaps the one before it."""
    block, starts = _starts(rows, block)
    affine = len(starts) if rows % block == 0 else len(starts) - 1
    segments = [Segment(0, affine, 0, 0, 0)] if affine else []
    if affine < len(starts):
        segments.append(Segment(affine, 1, starts[-1], 0, 0))
    return StreamPass('rows', rows, block, 0, 0, starts, (0,) * len(starts), tuple(segments), ())


def _row_spans(schedules, rows):
    """Per target row, the first and last source block any of ``schedules`` visits (-1, -1 for none)."""
    spans = np.full((rows, 2), -1, np.int64)
    for schedule in schedules:
        for row, blocks in enumerate(schedule):
            if not blocks:
                continue
            low, high = min(blocks), max(blocks)
            if spans[row, 0] < 0:
                spans[row] = low, high
            else:
                spans[row] = min(spans[row, 0], low), max(spans[row, 1], high)
    return spans


def _group_needs(spans, starts, block):
    """Per group, the first and last source row its target rows meet (-1, -1 for none)."""
    needs = np.full((len(starts), 2), -1, np.int64)
    for group, start in enumerate(starts):
        part = spans[start:start + block]
        live = part[:, 0] >= 0
        if live.any():
            needs[group] = part[live, 0].min(), part[live, 1].max()
    return needs


def _segment_limit(groups):
    return max(4, groups // 32)


def _segments(needs, starts, block, source_rows, window):
    """``(lows, segments)`` for windows of ``window`` source rows: greedy segments, each as long as one integer
    stride keeps every window of the segment around its group's needs and inside the source."""
    groups = len(starts)
    top = source_rows - window
    live = needs[:, 0] >= 0
    lower = np.where(live, np.maximum(needs[:, 1] - window + 1, 0), 0)
    upper = np.where(live, np.minimum(needs[:, 0], top), top)
    steps = np.abs(np.diff(needs[live, 0])) if live.sum() > 1 else np.zeros(1, np.int64)
    largest = min(top, _MAX_STRIDE, int(steps.max(initial=0)) + 1)
    strides = np.arange(max(largest, 0) + 1)
    lows, segments, group = [0] * groups, [], 0
    while group < groups:
        low, high = np.full(len(strides), lower[group]), np.full(len(strides), upper[group])
        count = 1
        while group + count < groups and starts[group + count] == starts[group] + count * block:
            other = group + count
            new_low = np.maximum(low, lower[other] - count * strides)
            new_high = np.minimum(high, upper[other] - count * strides)
            if not (new_low <= new_high).any():
                break
            ok = new_low <= new_high
            low, high = np.where(ok, new_low, low), np.where(ok, new_high, high)
            strides, low, high = strides[ok], low[ok], high[ok]
            count += 1
        if count == 1:
            choice, stride = int(lower[group]), 0
        else:
            best = int(np.argmax(high - low))                 # the widest margin, the smallest stride on a tie
            choice, stride = int(low[best]), int(strides[best])
        for k in range(count):
            lows[group + k] = choice + k * stride
        segments.append(Segment(group, count, starts[group], choice, stride))
        group += count
        strides = np.arange(max(largest, 0) + 1)
    return tuple(lows), tuple(segments)


def _slacks(slack):
    """The window slacks tried in turn, up to ``slack`` source rows."""
    slack = _count(slack, 'slack', 0)
    return tuple(value for value in _SLACKS if value < slack) + (slack,)


def _windowed(kind, rows, block, source_rows, schedules, slack):
    block, starts = _starts(rows, block)
    spans = _row_spans(schedules, rows)
    needs = _group_needs(spans, starts, block)
    live = needs[:, 0] >= 0
    narrowest = int((needs[live, 1] - needs[live, 0] + 1).max()) if live.any() else 1
    limit = _segment_limit(len(starts))
    for extra in _slacks(slack):
        window = min(source_rows, narrowest + extra)
        lows, segments = _segments(needs, starts, block, source_rows, window)
        if len(segments) <= limit or window == source_rows:
            break
    relative = []
    for schedule in schedules:
        union = [set() for _ in range(block)]
        for group, start in enumerate(starts):
            for row in range(block):
                union[row].update(source - lows[group] for source in schedule[start + row])
        relative.append(tuple(tuple(sorted(entry)) for entry in union))
    return StreamPass(kind, rows, block, source_rows, window, starts, lows, segments, tuple(relative))


def element_pass(layout, block, slack=DEFAULT_BLOCKS.slack):
    """The ``"elements"`` pass of ``layout`` (a ``fem_wide_layout.FemWideLayout`` at P = 128): groups of
    ``block`` element rows, each reading a window of node rows that holds every node its corners meet, at most
    ``slack`` rows wider than the narrowest such window."""
    return _windowed('elements', layout.tet_rows, block, layout.node_rows, layout.gather, slack)


def node_pass(layout, block, slack=DEFAULT_BLOCKS.slack):
    """The ``"nodes"`` pass of ``layout``: groups of ``block`` node rows, each reading a window of element rows
    that holds every element whose corners add into the group's nodes, at most ``slack`` rows wider than the
    narrowest such window."""
    return _windowed('nodes', layout.node_rows, block, layout.tet_rows, (layout.scatter,), slack)


def plan(layout, blocks=DEFAULT_BLOCKS):
    """The :class:`FemStreamPlan` of ``layout`` (P = 128, mesh order) with :class:`Blocks` ``blocks``."""
    if layout.partitions != _BLOCK:
        raise ValueError(f'the streamed stages run one environment over {_BLOCK} partitions, got '
                         f'{layout.partitions}')
    if not (np.array_equal(layout.tet_order, np.arange(layout.ntet))
            and np.array_equal(layout.node_order, np.arange(layout.nnode))):
        raise ValueError('the streamed stages read fields stored in mesh order: build the layout with order="none"')
    blocks = _blocks(blocks)
    return FemStreamPlan(layout, blocks, element_pass(layout, blocks.elements, blocks.slack),
                         rows_pass(layout.tet_rows, blocks.rows), node_pass(layout, blocks.nodes, blocks.slack),
                         rows_pass(layout.node_rows, blocks.rows))


def _kept(cache, key, make, kept):
    """``cache[key]``, made by ``make()`` when missing; the ``kept`` most recently used entries stay."""
    if key in cache:
        cache[key] = cache.pop(key)
        return cache[key]
    value = cache[key] = make()
    while len(cache) > kept:
        cache.pop(next(iter(cache)))
    return value


def mesh_plan(tets, nnode, blocks=DEFAULT_BLOCKS):
    """``check(plan(fem_wide_layout.build(tets, nnode, 128, order="none"), blocks))`` for a mesh ``tets``
    ``(T, 4)`` over ``nnode`` nodes.

    The layouts and plans of the last few meshes are kept (keyed by a digest of ``tets``, ``nnode`` and the
    blocks; the plan does not depend on ``blocks.buffers``), so the builder's size check
    (``build_fem._stream_choice``), ``step_fem``'s choice and the kernel build (``fem_resident._build_stream``)
    lay one mesh out and plan it once: at about a million tetrahedra each takes seconds of Python. The returned
    plan is shared: treat it as read-only.
    """
    blocks = _blocks(blocks)
    tets = np.asarray(tets)
    if tets.dtype.kind not in 'iu':
        raise ValueError(f'tets must be integer node indices, got {tets.dtype}')
    tets = np.ascontiguousarray(tets, dtype=np.int64)
    nnode = _count(nnode, 'nnode')
    mesh = (tets.shape, nnode, hashlib.blake2b(tets.tobytes(), digest_size=16).digest())
    layout = _kept(_LAYOUTS, mesh, lambda: fem_wide_layout.build(tets, nnode, _BLOCK, order='none'), _LAYOUTS_KEPT)
    single = blocks._replace(buffers=1)
    shared = _kept(_PLANS, (mesh, single), lambda: check(plan(layout, single)), _PLANS_KEPT)
    return shared._replace(blocks=blocks)


def _check_segments(stream):
    expected = 0
    for segment in stream.segments:
        if segment.first != expected or segment.count < 1:
            raise ValueError(f'{stream.kind}: segments must cover the groups in order, got {segment}')
        for k in range(segment.count):
            group = segment.first + k
            if stream.starts[group] != segment.target + k * stream.block:
                raise ValueError(f'{stream.kind}: group {group} starts at row {stream.starts[group]}, its segment '
                                 f'says {segment.target + k * stream.block}')
            if stream.window and stream.lows[group] != segment.low + k * segment.stride:
                raise ValueError(f'{stream.kind}: the window of group {group} starts at {stream.lows[group]}, its '
                                 f'segment says {segment.low + k * segment.stride}')
        expected += segment.count
    if expected != stream.groups:
        raise ValueError(f'{stream.kind}: the segments cover {expected} of {stream.groups} groups')
    covered = np.zeros(stream.rows, bool)
    for start in stream.starts:
        covered[start:start + stream.block] = True
    if not covered.all() or stream.starts[-1] + stream.block != stream.rows:
        raise ValueError(f'{stream.kind}: the groups do not cover the {stream.rows} target rows')


def _check_windows(stream, schedules):
    for group, (start, low) in enumerate(zip(stream.starts, stream.lows, strict=True)):
        if not 0 <= low <= stream.source_rows - stream.window:
            raise ValueError(f'{stream.kind}: the window of group {group} ({low} + {stream.window} rows) is outside '
                             f'the {stream.source_rows} source rows')
        for schedule, union in zip(schedules, stream.schedules, strict=True):
            for row in range(stream.block):
                for source in schedule[start + row]:
                    if not low <= source < low + stream.window:
                        raise ValueError(f'{stream.kind}: group {group} meets source row {source}, outside its '
                                         f'window {low} .. {low + stream.window - 1}')
                    if source - low not in union[row]:
                        raise ValueError(f'{stream.kind}: group {group} meets source row {source}, missing from the '
                                         f'union schedule of row {row}')


def check(stream_plan):
    """Return ``stream_plan`` when every pass covers its target rows, its segments are affine, and every group's
    items meet only source rows inside its window and its union schedules; else raise ValueError."""
    layout = stream_plan.layout
    for stream in stream_plan:
        if not isinstance(stream, StreamPass):
            continue
        _check_segments(stream)
        if stream.kind == 'elements':
            _check_windows(stream, layout.gather)
        elif stream.kind == 'nodes':
            _check_windows(stream, (layout.scatter,))
    return stream_plan


def exchange_counts(stream_plan):
    """The :class:`StreamCounts` of ``stream_plan``."""
    elements, nodes = stream_plan.elements, stream_plan.nodes
    gather = elements.groups * sum(len(entry) for schedule in elements.schedules for entry in schedule)
    scatter = nodes.groups * 4 * sum(len(entry) for entry in nodes.schedules[0])
    wide = fem_wide_layout.exchange_counts(stream_plan.layout)
    stages = (elements, stream_plan.material, elements, nodes, stream_plan.advance)
    return StreamCounts(gather, scatter, wide.gather, wide.scatter, tuple(stage.groups for stage in stages),
                        tuple(len(stage.segments) for stage in stages))


def _floats(values, shape, name):
    values = np.asarray(values)
    if values.dtype.kind != 'f' or values.ndim != len(shape) + 2 or values.shape[1:-1] != shape:
        raise ValueError(f'{name} must be float (nenv, {", ".join(map(str, shape))}, width), got '
                         f'{values.dtype} {values.shape}')
    if not np.isfinite(values).all():
        raise ValueError(f'{name} must be finite')
    if values.shape[-1] > static.PSUM_BANK_FLOATS:
        raise ValueError(f'{name} is wider than {static.PSUM_BANK_FLOATS}')
    return values.astype(np.float32)


def _table(layout):
    """The ``(128, 1, tet_rows, 4)`` corner table of one launch (one environment), padded with ``NONE``."""
    return fem_wide_layout.index_tile(layout)[:, None]


def _rebased(table, base):
    """Local slots minus ``128 * base``, in float32, as the device subtracts them (``NONE`` stays negative)."""
    return np.subtract(table, np.float32(_BLOCK * base), dtype=np.float32)


def gather(stream_plan, nodes):
    """Host model of one four-corner gather of the streamed stages: ``nodes`` ``(nenv, N, width)`` float in mesh
    order gives ``(nenv, T, 4, width)`` float32 corner values, group by group as the device runs the
    ``"elements"`` pass: each group's corner table rows less ``128 * window start``, its node window, and the
    union schedules. Equal to ``fem_wide_layout.gather`` (and to ``nodes[:, tets]``), signed zeros aside.
    """
    layout, stream = stream_plan.layout, stream_plan.elements
    T, N = layout.ntet, layout.nnode
    nodes = _floats(nodes, (N,), 'nodes')
    nenv, _, width = nodes.shape
    table = _table(layout)
    out = np.empty((nenv, T, 4, width), np.float32)
    for env in range(nenv):
        node_tile = static.pack(nodes[env], _BLOCK)[:, None]
        corners = np.zeros((_BLOCK, 1, layout.tet_rows, 4 * width), np.float32)
        for start, low in zip(stream.starts, stream.lows, strict=True):
            window = node_tile[:, :, low:low + stream.window]
            index = _rebased(table[:, :, start:start + stream.block], low)
            for corner in range(4):
                got = exchange.gather(window, index[..., corner:corner + 1], stream.schedules[corner])
                corners[:, :, start:start + stream.block, corner * width:(corner + 1) * width] = got
        out[env] = static.unpack(corners[:, 0], T).reshape(T, 4, width)
    return out


def scatter(stream_plan, corners):
    """Host model of one four-term scatter of the streamed stages: ``corners`` ``(nenv, T, 4, width)`` float in
    mesh order gives the node sums ``(nenv, N, width)`` float32, group by group as the device runs the
    ``"nodes"`` pass: each group's element window, the window's corner table less ``128 * first node row``, and
    the union schedule. Equal to ``fem_wide_layout.scatter`` up to the sign of a zero sum: the extra blocks of
    the union add exact zeros.
    """
    layout, stream = stream_plan.layout, stream_plan.nodes
    T, N = layout.ntet, layout.nnode
    corners = _floats(corners, (T, 4), 'corners')
    nenv, width = corners.shape[0], corners.shape[-1]
    table = _table(layout)
    out = np.empty((nenv, N, width), np.float32)
    for env in range(nenv):
        items = static.pack(corners[env].reshape(T, 4 * width), _BLOCK)[:, None]
        sums = np.zeros((_BLOCK, 1, layout.node_rows, width), np.float32)
        for start, low in zip(stream.starts, stream.lows, strict=True):
            window = items[:, :, low:low + stream.window]
            index = _rebased(table[:, :, low:low + stream.window], start)
            terms = [(window[..., corner * width:(corner + 1) * width], index[..., corner:corner + 1])
                     for corner in range(4)]
            dst = np.zeros((_BLOCK, 1, stream.block, width), np.float32)
            sums[:, :, start:start + stream.block] = exchange.scatter(dst, terms, stream.schedules[0])
        out[env] = static.unpack(sums[:, 0], N)
    return out
