# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/light/background.h, intern/cycles/scene/light.cpp (background CDF).
# Changes: NKI tile emission batched over ray lanes; the cumulative tables and the texels are SBUF-resident per
#   partition and read with GpSimd gathers; the row and column searches are dense compares and row sums instead of
#   binary searches; the environment rotation is a compile-time constant.
"""Sampling and evaluation of the environment light as NKI kernels (devices "simulator" and "trainium").

The kernels compute the formulas of the reference role (see ``reference.py``) in float32.

Tables. ``constants(table)`` gives the float32 rows a kernel holds in SBUF: ``row_cdf (1, H + 1)`` and ``packed
(1, H (W + 1) + 4 H W)``, the column tables row after row, then ``[r, g, b, density]`` per texel in row-major order.
Each row is copied into every partition, once per launch, with the ``'table'`` op (group 0 of its tile holds it;
every group reads group 0). A table that does not fit in SBUF raises ``conv.CapacityError`` naming
``PathEnvironment.texels``.

Search. ``emit_sample`` picks the row as ``sum_k [u0 >= row_cdf[k]]`` over ``k = 1 .. H`` (one compare of the whole
row against the lane's uniform and one row sum), gathers the column table of that row from ``packed`` and picks the
column the same way with ``u1``; one more gather reads the two column bounds and the texel. ``emit_evaluate`` finds
the nearest texel of a direction with ``atan2`` and ``acos`` and gathers it.

Ops. Besides the ops of ``pathtrace_math.kernel.execute_ops`` the emitters append two ops that this module's
``execute_ops`` runs, so a kernel that emits them must use it as its executor:

- ``'env_lookup'``: per group, ``nisa.nc_n_gather`` from group 0 of a table tile by uint32 indices (GpSimd engine);
- ``'env_bcast'``: per group, a compare (``data <= scalar``) or an add (``data + scalar``) of a row against the
  lane's scalar (Vector engine); the row comes from the same group or from group 0 of a shared tile.

What runs where: the formulas run in the kernel, in the NKI simulator for "simulator" or on a NeuronCore for
"trainium". The standalone entries ``sample`` and ``evaluate`` pack one ray per lane, 128 by ``G`` per launch, and
launch through ``Kernel.simulate_batch``; the host checks the arguments, packs the lanes and zeros invalid lanes.
Inputs must be float32.
"""

import hashlib
from math import pi
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives import prim_trig
from neuron_sim.render.pathtrace.pathtrace_environment import reference as _reference
from neuron_sim.render.pathtrace.pathtrace_environment.static import EVALUATE, SAMPLE
from neuron_sim.render.pathtrace.pathtrace_math import kernel as _math
from neuron_sim.runtime import conv

_BUILT = {}
_LANES = 128
_LARGEST_G = 8
_KINDS = {'sample': SAMPLE, 'evaluate': EVALUATE}
_WIDTHS = {'u': 2, 'direction': 3, 'radiance': 3, 'pdf': 1}
_PDF_SCALE = 1. / (2. * pi * pi)
_SCRATCH = 64  # bytes per partition kept free for the scalar tiles of the emitters, per group
_LARGE = float(np.finfo(np.float32).max)


def _bytes(rows, cols):
    """SBUF bytes per partition and group of the tables and the row scratch of ``emit_sample``."""
    tables = (rows + 1) + rows * (cols + 1) + 4 * rows * cols
    scratch = 4 * (cols + 1) + cols + rows
    return 4 * (tables + scratch) + _SCRATCH


def _capacity_error(rows, cols, detail):
    return conv.CapacityError(f'pathtrace_environment: the {rows} x {cols} environment table does not fit in SBUF '
                              f'({detail}); lower PathEnvironment.texels or use the reference device')


def constants(table):
    """Float32 rows of an ``EnvironmentTable`` for ``'table'`` ops: ``{'row_cdf': (1, H + 1), 'packed': (1, n)}``.

    ``packed`` holds ``col_cdf`` row after row (``H (W + 1)`` values), then ``[r, g, b, density]`` per texel in
    row-major order (``4 H W`` values). A caller allocates a ``(1, n)`` tile per row and fills it in every
    partition with ``cx.ops.append(('table', tile.slot, 128, np.repeat(values, 128, axis=0)))``. Raises
    ``conv.CapacityError`` naming ``texels`` when the table alone does not fit in SBUF. Host only.
    """
    rows, cols = _reference._table(table, 'constants')
    needed = _bytes(rows, cols)
    if needed > conv.CAPACITY:
        raise _capacity_error(rows, cols, f'{needed} bytes per partition, at most {conv.CAPACITY}')
    texels = np.concatenate([np.asarray(table.image, np.float32).reshape(rows, cols, 3),
                             np.asarray(table.density, np.float32).reshape(rows, cols, 1)], axis=2)
    packed = np.concatenate([np.asarray(table.col_cdf, np.float32).reshape(-1), texels.reshape(-1)])
    return {'row_cdf': np.ascontiguousarray(np.asarray(table.row_cdf, np.float32).reshape(1, rows + 1)),
            'packed': np.ascontiguousarray(packed.reshape(1, -1))}


# Emission helpers


def _check(tiles, table, function):
    """``(H, W)`` of the table after checking the shapes of the caller's table tiles."""
    rows, cols = _reference._table(table, function)
    expected = {'row_cdf': (1, rows + 1), 'packed': (1, rows * (cols + 1) + 4 * rows * cols)}
    for name, shape in expected.items():
        tile = tiles.get(name) if hasattr(tiles, 'get') else None
        if not isinstance(tile, conv.Tile) or tile.shape != shape:
            raise ValueError(f'{function}: tiles[{name!r}] must be a tile of shape {shape}')
    return rows, cols


def _scalar(tile, name, function):
    if not isinstance(tile, conv.Tile) or tile.shape != (1, 1):
        raise ValueError(f'{function}: {name} must be a (1, 1) tile')
    return tile


def _not(work, mask):
    return work.op('lt', mask, 0.5)


def _finite(work, value):
    """1 where ``|value| <= _LARGE`` (every finite float32), 0 for infinities and NaN."""
    return work.op('mul', work.op('ge', value, -_LARGE), work.op('le', value, _LARGE))


def _positive(work, value):
    """1 where ``value > 0``, else 0 (also 0 for NaN, as the reference's ``value > 0``)."""
    return work.op('gt', value, 0.)


def _bcast(work, function, data, scalar, shared):
    """Row ``data <= scalar`` (``'le'``) or ``data + scalar`` (``'add'``) per lane, a new float32 tile."""
    cx = work.cx
    out = work.keep(cx.temp(*data.shape))
    cx.ops.append(('env_bcast', out.ref(), data.ref(), (scalar.ref(), function, shared)))
    cx.instructions['Vector'] += cx.G
    return out


def _count_below(work, data, scalar, shared):
    """``sum_k [data[k] <= scalar]`` per lane, a ``(1, 1)`` tile."""
    cx = work.cx
    mask = _bcast(work, 'le', data, scalar, shared)
    count = work.keep(cx.temp(1, 1))
    cx.issue('sum_cols', count, mask)
    return count


def _indices(work, entries):
    """A ``(1, len(entries))`` uint32 index tile; entry ``(base, offset)`` gives ``base + offset``."""
    cx = work.cx
    index = work.keep(cx.temp(1, len(entries), nl.uint32))
    for column, (base, offset) in enumerate(entries):
        cx.issue('offset', index.cols(column), base, float(offset))
    return index


def _lookup(work, table, index):
    """Gather ``table[index]`` per lane from group 0 of a table tile: a float32 tile shaped like ``index``."""
    cx = work.cx
    out = work.keep(cx.temp(*index.shape))
    cx.ops.append(('env_lookup', out.ref(), table.ref(), index.ref()))
    cx.instructions['GpSimd'] += cx.G
    return out


def _iota(work, count):
    """A ``(1, count)`` tile whose group 0 holds ``0 .. count - 1``."""
    cx = work.cx
    axis = work.keep(cx.temp(1, count))
    cx.ops.append(('iota', axis.slot, count, None))
    cx.instructions['GpSimd'] += 1
    return axis


def _floor(work, value):
    """``floor(value)`` of a non-negative tile, as float32."""
    cx = work.cx
    rounded = work.keep(cx.temp(*value.shape, nl.int32))
    cx.issue('copy', rounded, value)
    over = work.op('greater', rounded, value)
    result = work.keep(cx.temp(*value.shape))
    cx.issue('sub', result, rounded, over)
    return result


def _inside(work, u, low, high):
    """Position of ``u`` inside ``[low, high)`` clipped to [0, 1]; 0.5 for an empty step (as the reference)."""
    width = work.op('sub', high, low)
    filled = _positive(work, width)
    ratio = work.div(work.op('sub', u, low), work.select(filled, width, 1.))
    return work.clip(work.select(filled, ratio, 0.5), 0., 1.)


def _rotate(work, matrix, vector):
    """``matrix @ vector`` with a constant 3 x 3 matrix; three new tiles."""
    out = []
    for row in np.asarray(matrix, np.float64):
        total = None
        for coefficient, part in zip(row, vector, strict=True):
            if coefficient == 0.:
                continue
            term = work.op('scale', part, float(coefficient))
            total = term if total is None else work.op('add', total, term)
        out.append(work.const(vector[0], 0.) if total is None else total)
    return tuple(out)


def _pdf(work, density, sine):
    """``density / (2 pi^2 sine)`` where ``sine > 0``, else 0."""
    positive = _positive(work, sine)
    value = work.div(work.op('scale', density, _PDF_SCALE), work.select(positive, sine, 1.))
    return work.select(positive, value, 0.)


def emit_sample(work, tiles, table, u0, u1):
    """Emit one environment sample per lane from the uniforms ``u0``, ``u1`` (``(1, 1)`` tiles).

    ``work`` is a ``pathtrace_math.kernel.PathWork``; ``tiles`` maps ``'row_cdf'`` and ``'packed'`` to the caller's
    tiles of ``constants(table)``, filled before these ops; ``table`` is the ``EnvironmentTable`` (its shape and
    rotation are compile-time constants). Returns ``(direction, radiance, pdf)``: the world direction and the
    radiance as 3-tuples of ``(1, 1)`` tiles and the solid-angle pdf as a tile, all kept by ``work``. The ops need
    this module's ``execute_ops``.
    """
    rows, cols = _check(tiles, table, 'emit_sample')
    _scalar(u0, 'u0', 'emit_sample')
    _scalar(u1, 'u1', 'emit_sample')
    row_cdf, packed = tiles['row_cdf'], tiles['packed']
    row = work.minimum(_count_below(work, row_cdf.cols(1, rows), u0, True), float(rows - 1))
    bounds = _lookup(work, row_cdf, _indices(work, ((row, 0), (row, 1))))
    v = work.op('scale', work.op('add', row, _inside(work, u0, bounds.cols(0), bounds.cols(1))), 1. / rows)
    base = work.op('scale', row, float(cols + 1))
    index = work.keep(work.cx.temp(1, cols + 1, nl.uint32))
    work.cx.issue('copy', index, _bcast(work, 'add', _iota(work, cols + 1), base, True))
    steps = _lookup(work, packed, index)
    col = work.minimum(_count_below(work, steps.cols(1, cols), u1, False), float(cols - 1))
    start = work.op('add', base, col)
    texel = work.op('offset', work.op('scale', work.op('add', work.op('scale', row, float(cols)), col), 4.),
                    float(rows * (cols + 1)))
    values = _lookup(work, packed, _indices(work, ((start, 0), (start, 1), *((texel, k) for k in range(4)))))
    u = work.op('scale', work.op('add', col, _inside(work, u1, values.cols(0), values.cols(1))), 1. / cols)
    sin_phi, cos_phi = _math.emit_sincos_turn(work, u)
    sin_theta, cos_theta = work.sincos(work.op('scale', v, pi))
    local = (work.op('mul', sin_theta, cos_phi), work.op('mul', sin_theta, sin_phi), cos_theta)
    direction = _rotate(work, table.axes, local)
    radiance = tuple(work.op('copy', values.cols(2 + channel)) for channel in range(3))
    return direction, radiance, _pdf(work, values.cols(5), sin_theta)


def emit_evaluate(work, tiles, table, direction):
    """Emit the radiance and solid-angle pdf of the environment in a world ``direction`` per lane.

    ``direction`` is a 3-tuple of ``(1, 1)`` tiles (unit); ``work``, ``tiles`` and ``table`` as for ``emit_sample``.
    Returns ``(radiance, pdf)``: a 3-tuple of tiles and a tile, kept by ``work``. The ops need this module's
    ``execute_ops``.
    """
    rows, cols = _check(tiles, table, 'emit_evaluate')
    if not isinstance(direction, tuple) or len(direction) != 3:
        raise ValueError('emit_evaluate: direction must be a 3-tuple of (1, 1) tiles')
    for part in direction:
        _scalar(part, 'direction', 'emit_evaluate')
    x, y, z = _rotate(work, np.asarray(table.axes, np.float64).T, direction)
    z = work.clip(z, -1., 1.)
    phi = work.keep(prim_trig.emit_atan2(work.cx, y, x))
    theta = work.keep(prim_trig.emit_acos(work.cx, z))
    across = work.op('scale', work.op('offset', phi, pi), cols / (2. * pi))
    across = work.select(_not(work, work.op('ge', across, float(cols))), across, 0.)
    # A NaN direction gives NaN angles; NaN through min and max is not defined on every engine, so the texel
    # coordinates are zeroed first: such a lane reads texel [0, 0] (as the reference) and never indexes past the table.
    across = work.select(_finite(work, across), across, 0.)
    down = work.op('scale', theta, rows / pi)
    down = work.select(_finite(work, down), down, 0.)
    col = _floor(work, work.clip(across, 0., float(cols - 1)))
    row = _floor(work, work.clip(down, 0., float(rows - 1)))
    texel = work.op('offset', work.op('scale', work.op('add', work.op('scale', row, float(cols)), col), 4.),
                    float(rows * (cols + 1)))
    values = _lookup(work, tiles['packed'], _indices(work, tuple((texel, k) for k in range(4))))
    sine = work.sqrt(work.op('add', work.op('mul', x, x), work.op('mul', y, y)))
    radiance = tuple(work.op('copy', values.cols(channel)) for channel in range(3))
    return radiance, _pdf(work, values.cols(3), sine)


def execute_ops(slots, ops):
    """Run emitted ops: ``'env_lookup'`` and ``'env_bcast'`` here, everything else as ``pathtrace_math`` does."""
    for instruction in ops:
        op, dst, left, right = instruction
        if op == 'env_lookup':
            out, data, index = conv._view(slots, dst), conv._view(slots, left), conv._view(slots, right)
            for group in range(out.shape[1]):
                nisa.nc_n_gather(dst=out[:, group, :, :], data=data[:, 0, 0, :], indices=index[:, group, :, :])
        elif op == 'env_bcast':
            scalar, function, shared = right
            out, data, value = conv._view(slots, dst), conv._view(slots, left), conv._view(slots, scalar)
            func = nl.less_equal if function == 'le' else nl.add
            for group in range(out.shape[1]):
                nisa.tensor_scalar(dst=out[:, group, 0, :], data=data[:, 0 if shared else group, 0, :], op0=func,
                                   operand0=value[:, group, 0, :], engine=nisa.vector_engine)
        else:
            _math.execute_ops(slots, (instruction,))


# Standalone kernels


def _fill(work, table):
    """Table tiles of ``constants(table)``, filled in every partition by ``'table'`` ops."""
    cx = work.cx
    tiles = {}
    for name, values in constants(table).items():
        tile = work.keep(cx.temp(1, values.shape[1]))
        cx.ops.append(('table', tile.slot, _LANES, np.repeat(values, _LANES, axis=0)))
        cx.instructions['DMA'] += 1
        tiles[name] = tile
    return tiles


def _function(shapes, dtypes, ops, outputs):
    @nki.jit
    def environment_kernel(values):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=values)
        execute_ops(slots, ops)
        results = [nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for result, slot in zip(results, outputs, strict=True):
            nisa.dma_copy(dst=result, src=slots[slot])
        return tuple(results)

    return environment_kernel


def _build(table, kind, G):
    binding = _KINDS[kind]
    rows, cols = table.density.shape
    cx = conv.Context(G)
    try:
        port, = binding.reads
        cx.fields[port] = cx.temp(1, _WIDTHS[port])
        for name in binding.writes:
            cx.fields['out_' + name] = cx.temp(1, _WIDTHS[name])
        work = _math.PathWork(cx)
        tiles = _fill(work, table)
        if kind == 'sample':
            u = cx.fields['u']
            direction, radiance, pdf = emit_sample(work, tiles, table, u.cols(0), u.cols(1))
            results = {'direction': direction, 'radiance': radiance, 'pdf': (pdf,)}
        else:
            given = cx.fields['direction']
            radiance, pdf = emit_evaluate(work, tiles, table, tuple(given.cols(axis) for axis in range(3)))
            results = {'radiance': radiance, 'pdf': (pdf,)}
        for name, parts in results.items():
            out = cx.fields['out_' + name]
            for axis, part in enumerate(parts):
                cx.issue('copy', out.cols(axis), part)
        work.finish()
    except conv.CapacityError as error:
        raise _capacity_error(rows, cols, f'G={G}: {error}') from error
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields['out_' + name].slot for name in binding.writes)
    cx.instructions['DMA'] += 1 + len(binding.writes)
    return conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.peak,
                       _function(shapes, dtypes, ops, outputs), shapes[:1], (np.float32,))


def build(table_key, table, kind, G=1):
    """Build the ``'sample'`` or ``'evaluate'`` kernel of an environment table for ``128 * G`` lanes per launch.

    One lane is one ray: ``'sample'`` reads ``u (1, 2)`` and writes ``direction (1, 3)``, ``radiance (1, 3)``,
    ``pdf (1, 1)``; ``'evaluate'`` reads ``direction (1, 3)`` and writes ``radiance`` and ``pdf``. The table is a
    compile-time constant: ``table_key`` (hashable) must identify it, as kernels are kept per ``(table_key, kind,
    G)`` for the process. Raises ``conv.CapacityError`` naming ``texels`` when the table does not fit with ``G``.
    """
    if kind not in _KINDS:
        raise ValueError(f'build: kind must be one of {tuple(_KINDS)}, got {kind!r}')
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    _reference._table(table, 'build')
    key = (table_key, kind, G)
    if key not in _BUILT:
        _BUILT[key] = _build(table, kind, G)
    return _BUILT[key]


# Device entries


def _key(table):
    """A digest of the table's arrays, the cache key of its kernels."""
    digest = hashlib.sha256()
    for array in table:
        array = np.ascontiguousarray(array)
        digest.update(f'{array.dtype.str}{array.shape}'.encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _group(lanes):
    """The smallest power of two ``G`` with ``128 * G >= lanes``, at most ``_LARGEST_G``."""
    G = 1
    while _LANES * G < lanes and G < _LARGEST_G:
        G *= 2
    return G


def _launch(table, kind, lanes, data):
    """Run ``lanes`` rows of ``data`` through the kernel; return ``{name: (lanes, width) float32}``."""
    key = _key(table)
    G = _group(lanes)
    while True:
        try:
            kernel = build(key, table, kind, G)
            break
        except conv.CapacityError:
            if G == 1:
                raise
            G //= 2
    writes = _KINDS[kind].writes
    parts = {name: [] for name in writes}
    for args in kernel.batches(SimpleNamespace(nenv=lanes, **data)):
        outputs = kernel.simulate_batch(*args)
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)
        for name, output in zip(writes, outputs, strict=True):
            parts[name].append(np.asarray(output, np.float32).reshape(-1, _WIDTHS[name]))
    return {name: np.concatenate(chunks)[:lanes] for name, chunks in parts.items()}


def _float32(name, array, function):
    if array.dtype != np.float32:
        raise TypeError(f'{function}: the kernel takes float32 only, {name} is {array.dtype}')


def sample(table, u, valid):
    """Sample the environment with the kernel; same arguments, checks and result as ``reference.sample``.

    ``u`` must be float32 (TypeError otherwise). One ray per lane, 128 by ``G`` lanes per launch, each launch
    through ``simulate_batch`` (simulator, or a NeuronCore under the trainium device). Invalid lanes are zeroed on
    the host. Returns float32 arrays.
    """
    _reference._table(table, 'sample')
    u = _reference._float(u, 'u', 'sample', 2)
    valid = _reference._valid(valid, u.shape[:-1], 'sample')
    _float32('u', u, 'sample')
    shape = valid.shape
    if not valid.size:
        return np.zeros((*shape, 3), np.float32), np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
    lanes = np.where(valid[..., None], u, np.float32(0)).reshape(-1, 2)
    out = _launch(table, 'sample', valid.size, {'u': np.ascontiguousarray(lanes, np.float32)})
    keep = valid.reshape(-1, 1)
    direction = np.where(keep, out['direction'], np.float32(0)).reshape(*shape, 3)
    radiance = np.where(keep, out['radiance'], np.float32(0)).reshape(*shape, 3)
    pdf = np.where(keep, out['pdf'], np.float32(0)).reshape(shape)
    return direction.astype(np.float32), radiance.astype(np.float32), pdf.astype(np.float32)


def evaluate(table, direction, valid):
    """Radiance and pdf of directions with the kernel; same arguments, checks and result as ``reference.evaluate``.

    ``direction`` must be float32 (TypeError otherwise). Packing and launches as ``sample``. Returns float32
    arrays.
    """
    _reference._table(table, 'evaluate')
    direction = _reference._float(direction, 'direction', 'evaluate', 3)
    valid = _reference._valid(valid, direction.shape[:-1], 'evaluate')
    _float32('direction', direction, 'evaluate')
    shape = valid.shape
    if not valid.size:
        return np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
    lanes = np.where(valid[..., None], direction, np.float32(0)).reshape(-1, 3)
    out = _launch(table, 'evaluate', valid.size, {'direction': np.ascontiguousarray(lanes, np.float32)})
    keep = valid.reshape(-1, 1)
    radiance = np.where(keep, out['radiance'], np.float32(0)).reshape(*shape, 3)
    pdf = np.where(keep, out['pdf'], np.float32(0)).reshape(shape)
    return radiance.astype(np.float32), pdf.astype(np.float32)
