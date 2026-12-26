"""Denoising of path-traced images as NKI kernels (devices "simulator" and "trainium").

Every launch goes through ``Kernel.simulate_batch``, so it runs in the NKI simulator, or as a standalone launch on
a NeuronCore inside ``runtime.executor.using('trn')``. The host prepares the inputs and reassembles the outputs in
NumPy; ``atrous`` loops over its passes on the host and launches one kernel per pass.

``'atrous'``: one pass of the edge-avoiding filter (Dammertz et al. 2010). One partition holds one image row;
group ``g`` of a launch holds one band of 128 rows of one image and one block of ``width`` columns. Each lane
gets five inputs, the image rows ``-2 step, -step, 0, step, 2 step`` away, each a planar tile ``(10, width + 4
step)``: colour in rows 0..2, albedo in rows 3..5, normal in rows 6..8 and depth in row 9, with ``2 step``
columns of margin on both sides. Pixels outside the image are padding with depth -2, so they weigh 0. Horizontal
taps are column slices of these tiles. The weights use ``exp`` and the final division ``div`` of ``PathWork``.

``'temporal'``: the running-mean blend. One lane holds ``width`` consecutive pixels as planar tiles (colour and
history ``(3, width)``, count and accept ``(1, width)``).

The entries take float32 only (TypeError otherwise) and return float32; ``temporal`` returns ``counted`` with
the dtype of ``count``. ``reproject`` has no kernel: ``reference.reproject`` runs on the host for every device.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.pathtrace.pathtrace_denoise import reference as _reference
from neuron_sim.render.pathtrace.pathtrace_denoise.static import ATROUS, EPSILON, TEMPORAL, WEIGHTS
from neuron_sim.render.pathtrace.pathtrace_math import kernel as _math
from neuron_sim.runtime import conv

_BUILT = {}
_BAND = 128
_LARGEST_G = 64
# Bytes per partition a planned atrous launch aims for; a build that still does not fit is retried smaller.
_BUDGET = 3 * conv.CAPACITY // 4
# Per-lane float32 temporaries of one atrous launch, per output column (an estimate used for planning).
_ATROUS_TEMPS = 48
_PAD_DEPTH = -2.
# Taps with a depth below this are padding: misses have depth -1, padding -2.
_PAD_LIMIT = -1.5
_PLANES = 10
_COLOR, _ALBEDO, _NORMAL, _DEPTH = 0, 3, 6, 9
_SHIFTS = ('rows_minus2', 'rows_minus1', 'rows', 'rows_plus1', 'rows_plus2')
_SIGMAS = ('sigma_color', 'sigma_normal', 'sigma_depth', 'sigma_albedo')
_TEMPORAL_WIDTH = 64
_TEMPORAL_G = 8
# Counts travel as float32: whole numbers are exact up to 2^24.
_LARGEST_FRAMES = 1 << 24


def _squared(cx, a, b):
    """Squared distance of two ``(3, width)`` planar tiles as a new ``(1, width)`` tile the caller releases."""
    work = _math.PathWork(cx)
    difference = work.op('sub', a, b)
    square = work.op('mul', difference, difference)
    total = work.op('add', square.rows(0, 1), square.rows(1, 1))
    cx.issue('add', total, total, square.rows(2, 1))
    work.finish(total)
    return total


def _emit_atrous(cx, width, step, factors):
    """Emit one filter pass over the fields of ``cx``.

    ``rows``: the five input tiles ``(10, width + 4 step)`` (rows shifted by ``-2 step .. 2 step``);
    ``out_filtered``: the ``(3, width)`` output tile. ``factors``: ``1 / sigma^2`` of colour, normal, depth and
    albedo. Intermediates are released before returning.
    """
    k_color, k_normal, k_depth, k_albedo = factors
    shifted = cx.fields['rows']
    out = cx.fields['out_filtered']

    def plane(tile, first, count, dx):
        return tile.rows(first, count).cols(2 * step + dx * step, width)

    centre = shifted[2]
    color_p, albedo_p, normal_p = (plane(centre, first, 3, 0) for first in (_COLOR, _ALBEDO, _NORMAL))
    depth_p = plane(centre, _DEPTH, 1, 0)
    setup = _math.PathWork(cx)
    hit_p = setup.op('ge', depth_p, 0.)
    scale_p = setup.div(setup.const(depth_p, 1.), setup.maximum(depth_p, EPSILON))
    setup.finish(hit_p, scale_p)
    total = cx.binary('fill', out, 0.)
    weight = cx.binary('fill', depth_p, 0.)
    for dy in range(-2, 3):
        source = shifted[dy + 2]
        for dx in range(-2, 3):
            work = _math.PathWork(cx)
            color_q, albedo_q, normal_q = (plane(source, first, 3, dx) for first in (_COLOR, _ALBEDO, _NORMAL))
            depth_q = plane(source, _DEPTH, 1, dx)
            exponent = work.op('scale', work.keep(_squared(cx, color_q, color_p)), k_color)
            relative = work.op('mul', work.op('sub', depth_p, depth_q), scale_p)
            guides = work.op('scale', work.keep(_squared(cx, normal_q, normal_p)), k_normal)
            guides = work.op('add', guides, work.op('scale', work.op('mul', relative, relative), k_depth))
            guides = work.op('add', guides, work.op('scale', work.keep(_squared(cx, albedo_q, albedo_p)), k_albedo))
            hit_q = work.op('ge', depth_q, 0.)
            exponent = work.op('add', exponent, work.select(work.op('mul', hit_p, hit_q), guides, 0.))
            value = work.op('scale', work.exp(work.op('neg', exponent)), WEIGHTS[dy + 2] * WEIGHTS[dx + 2])
            same = work.op('lt', work.op('abs', work.op('sub', hit_p, hit_q)), 0.5)
            usable = work.op('mul', same, work.op('ge', depth_q, _PAD_LIMIT))
            value = work.select(usable, value, 0.)
            cx.issue('add', weight, weight, value)
            product = work.keep(cx.temp(3, width))
            cx.issue('mul_rows', product, color_q, value)
            cx.issue('add', total, total, product)
            work.finish()
    final = _math.PathWork(cx)
    positive = final.op('lt', final.op('le', weight, 0.), 0.5)
    safe = final.select(positive, weight, 1.)
    for channel in range(3):
        cx.issue('copy', out.rows(channel, 1), final.div(total.rows(channel, 1), safe))
    final.finish()
    for tile in (hit_p, scale_p, total, weight):
        cx.release(tile)


def _emit_temporal(cx, max_frames):
    """Emit the temporal blend over the fields ``color``, ``history`` ``(3, width)``, ``count`` and ``accept``
    ``(1, width)`` (0/1) of ``cx``; writes ``out_blended`` and ``out_counted``. Intermediates are released.
    """
    fields = cx.fields
    accept = fields['accept']
    work = _math.PathWork(cx)
    counted = work.select(accept, work.minimum(work.op('offset', fields['count'], 1.), float(max_frames)), 1.)
    cx.issue('copy', fields['out_counted'], counted)
    for channel in range(3):
        color = fields['color'].rows(channel, 1)
        history = fields['history'].rows(channel, 1)
        mixed = work.op('add', history, work.div(work.op('sub', color, history), counted))
        cx.issue('copy', fields['out_blended'].rows(channel, 1), work.select(accept, mixed, color))
    work.finish()


def _run(shapes, dtypes, ops, outputs, inputs):
    """Kernel body: DMA the inputs into SBUF slots, run the ops, DMA the outputs to HBM."""
    slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
    for index, field in enumerate(inputs):
        nisa.dma_copy(dst=slots[index], src=field)
    _math.execute_ops(slots, ops)
    results = []
    for index in outputs:
        result = nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[index])
        results.append(result)
    return tuple(results)


def _build_atrous(width, G, constants):
    step = constants['step']
    cx = conv.Context(G)
    cx.fields['rows'] = tuple(cx.temp(_PLANES, width + 4 * step) for _ in _SHIFTS)
    cx.fields['out_filtered'] = cx.temp(3, width)
    factors = tuple(1. / (constants[name] * constants[name]) for name in _SIGMAS)
    _emit_atrous(cx, width, step, factors)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = (cx.fields['out_filtered'].slot,)
    cx.instructions['DMA'] += len(_SHIFTS) + 1

    @nki.jit
    def atrous_kernel(rows_minus2, rows_minus1, rows, rows_plus1, rows_plus2):
        filtered, = _run(shapes, dtypes, ops, outputs, (rows_minus2, rows_minus1, rows, rows_plus1, rows_plus2))
        return filtered

    inputs = len(_SHIFTS)
    return conv.Kernel(ATROUS.segment, ATROUS.reads, ATROUS.writes, G, cx.instructions, cx.slot_bytes,
                       atrous_kernel, shapes[:inputs], (np.float32,) * inputs, input_names=_SHIFTS,
                       output_names=ATROUS.writes)


def _build_temporal(width, G, constants):
    cx = conv.Context(G)
    for name, rows in (('color', 3), ('history', 3), ('count', 1), ('accept', 1)):
        cx.fields[name] = cx.temp(rows, width)
    cx.fields['out_blended'] = cx.temp(3, width)
    cx.fields['out_counted'] = cx.temp(1, width)
    _emit_temporal(cx, constants['max_frames'])
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[f'out_{name}'].slot for name in TEMPORAL.writes)
    inputs = len(TEMPORAL.reads)
    cx.instructions['DMA'] += inputs + len(outputs)

    @nki.jit
    def temporal_kernel(color, history, count, accept):
        return _run(shapes, dtypes, ops, outputs, (color, history, count, accept))

    return conv.Kernel(TEMPORAL.segment, TEMPORAL.reads, TEMPORAL.writes, G, cx.instructions, cx.slot_bytes,
                       temporal_kernel, shapes[:inputs], (np.float32,) * inputs, output_names=TEMPORAL.writes)


_BUILDERS = {'atrous': _build_atrous, 'temporal': _build_temporal}


def _constants(kind, given):
    """The normalised compile-time constants of ``kind`` as an ordered tuple of ``(name, value)`` pairs."""
    names = ('step', *_SIGMAS) if kind == 'atrous' else ('max_frames',)
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise TypeError(f'build: unexpected constants for {kind}: {", ".join(unknown)}')
    missing = [name for name in names if name not in given]
    if missing:
        raise TypeError(f'build: {kind} needs the constants {", ".join(missing)}')
    if kind == 'atrous':
        step = _reference._whole(given['step'], 'step', 'build', 1)
        return (('step', step), *zip(_SIGMAS, _reference._sigmas(given, 'build'), strict=True))
    max_frames = _reference._whole(given['max_frames'], 'max_frames', 'build', 1)
    if max_frames > _LARGEST_FRAMES:
        raise ValueError(f'build: max_frames must be <= {_LARGEST_FRAMES} on a kernel device, got {max_frames}')
    return (('max_frames', max_frames),)


def build(kind, width, G=1, **constants):
    """Build the ``'atrous'`` or ``'temporal'`` kernel; ``width`` columns per lane, ``128 * G`` lanes per launch.

    ``'atrous'``: one filter pass; ``width`` output columns per image row, constants ``step`` (integer >= 1)
    and ``sigma_color``, ``sigma_normal``, ``sigma_depth``, ``sigma_albedo`` (as ``reference.atrous_step``).
    ``'temporal'``: ``width`` pixels per lane, constant ``max_frames`` (integer, 1 .. 2^24). Built once per kind,
    width, ``G`` and constants and kept for the process. Raises ``conv.CapacityError`` when the tiles do not fit
    in SBUF.
    """
    if kind not in _BUILDERS:
        raise ValueError(f'build: kind must be one of {tuple(_BUILDERS)}, got {kind!r}')
    if type(width) is not int or width < 1:
        raise ValueError('build: width must be a positive integer')
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    normal = _constants(kind, constants)
    key = (kind, width, G, normal)
    if key not in _BUILT:
        _BUILT[key] = _BUILDERS[kind](width, G, dict(normal))
    return _BUILT[key]


def _float32(function, **arrays):
    for name, array in arrays.items():
        if array.dtype != np.float32:
            raise TypeError(f'{function}: the kernel takes float32 only, {name} is {array.dtype}')


def _atrous_bytes(width, step, G):
    """Estimated SBUF bytes per partition of an atrous launch."""
    return 4 * G * (len(_SHIFTS) * _PLANES * (width + 4 * step) + _ATROUS_TEMPS * width)


def _plan(images, height, width, step):
    """``(block, G)``: output columns per lane and image bands per launch for an atrous pass."""
    parts, block = 1, width
    while block > 1 and _atrous_bytes(block, step, 1) > _BUDGET:
        parts += 1
        block = -(-width // parts)
    items = images * -(-height // _BAND) * -(-width // block)
    G = 1
    while G < _LARGEST_G and 2 * G <= items and _atrous_bytes(block, step, 2 * G) <= _BUDGET:
        G *= 2
    return block, G


def _atrous_kernel(images, height, width, step, sigmas):
    """The planned atrous kernel and its block width, smaller when a build does not fit."""
    block, G = _plan(images, height, width, step)
    constants = dict(zip(_SIGMAS, sigmas, strict=True))
    while True:
        try:
            return block, build('atrous', block, G, step=step, **constants)
        except conv.CapacityError:
            if G > 1:
                G //= 2
            elif block > 1:
                block = (block + 1) // 2
            else:
                raise


def _planes(color, albedo, normal, depth, step, bands, block, blocks):
    """Padded planar images ``(B, bands * 128 + 4 step, 10, blocks * block + 4 step)`` float32.

    Image pixel ``(y, x)`` sits at ``(y + 2 step, x + 2 step)``; every other pixel is padding (zeros, depth -2).
    """
    images, height, width = depth.shape
    reach = 2 * step
    planes = np.zeros((images, bands * _BAND + 2 * reach, _PLANES, blocks * block + 2 * reach), np.float32)
    planes[:, :, _DEPTH, :] = _PAD_DEPTH
    rows, cols = slice(reach, reach + height), slice(reach, reach + width)
    for first, image in ((_COLOR, color), (_ALBEDO, albedo), (_NORMAL, normal)):
        planes[:, rows, first:first + 3, cols] = image.transpose(0, 1, 3, 2)
    planes[:, rows, _DEPTH, cols] = depth
    return planes


def _filter(color, albedo, normal, depth, step, sigmas):
    """One filter pass on float32 ``(B, H, W, 3)`` images (depth ``(B, H, W)``); returns float32 ``(B, H, W, 3)``."""
    images, height, width = depth.shape
    if not color.size:
        return np.zeros(color.shape, np.float32)
    if step >= max(height, width):
        return color.copy()
    depth = np.where(depth >= 0, depth, np.float32(-1.)).astype(np.float32)
    block, kernel = _atrous_kernel(images, height, width, step, sigmas)
    G = kernel.G
    bands, blocks = -(-height // _BAND), -(-width // block)
    span = block + 4 * step
    planes = _planes(color, albedo, normal, depth, step, bands, block, blocks)
    blank = np.zeros((_BAND, _PLANES, span), np.float32)
    blank[:, _DEPTH, :] = _PAD_DEPTH
    items = [(image, band, column) for image in range(images) for band in range(bands) for column in range(blocks)]
    filtered = np.zeros((images, bands * _BAND, blocks * block, 3), np.float32)
    for start in range(0, len(items), G):
        chunk = items[start:start + G]
        args = []
        for shift in range(len(_SHIFTS)):
            stack = np.empty((G, _BAND, _PLANES, span), np.float32)
            for group in range(G):
                if group < len(chunk):
                    image, band, column = chunk[group]
                    first = band * _BAND + shift * step
                    stack[group] = planes[image, first:first + _BAND, :, column * block:column * block + span]
                else:
                    stack[group] = blank
            args.append(np.ascontiguousarray(stack.transpose(1, 0, 2, 3)))
        output = kernel.simulate_batch(*args)
        if isinstance(output, (tuple, list)):
            output, = output
        output = np.asarray(output, np.float32).reshape(_BAND, G, 3, block)
        for group, (image, band, column) in enumerate(chunk):
            filtered[image, band * _BAND:(band + 1) * _BAND, column * block:(column + 1) * block] = \
                output[:, group].transpose(0, 2, 1)
    return filtered[:, :height, :width]


def _flat(color, albedo, normal, depth):
    height, width = depth.shape[-2:]
    return (tuple(np.ascontiguousarray(image.reshape(-1, height, width, 3)) for image in (color, albedo, normal))
            + (np.ascontiguousarray(depth.reshape(-1, height, width)),))


def atrous_step(color, albedo, normal, depth, step, *, sigma_color, sigma_normal, sigma_depth, sigma_albedo):
    """One pass of the edge-avoiding à-trous filter, as ``reference.atrous_step``; returns float32.

    The four images must be float32 (TypeError otherwise). One kernel launch per group of image bands. A step
    of at least the image height and width leaves only the centre tap inside the image, so the colour is
    returned unchanged without a launch.
    """
    color, albedo, normal, depth = _reference._images(color, albedo, normal, depth, 'atrous_step')
    _float32('atrous_step', color=color, albedo=albedo, normal=normal, depth=depth)
    step = _reference._whole(step, 'step', 'atrous_step', 1)
    sigmas = _reference._sigmas(dict(sigma_color=sigma_color, sigma_normal=sigma_normal, sigma_depth=sigma_depth,
                                     sigma_albedo=sigma_albedo), 'atrous_step')
    return _filter(*_flat(color, albedo, normal, depth), step, sigmas).reshape(color.shape)


def atrous(color, albedo, normal, depth, *, iterations, sigma_color, sigma_normal, sigma_depth, sigma_albedo,
           demodulate):
    """The edge-avoiding à-trous filter over ``iterations`` passes, as ``reference.atrous``; returns float32.

    The four images must be float32 (TypeError otherwise). The host loops over the passes and launches the
    ``'atrous'`` kernel once per pass (per group of image bands); demodulation divides and multiplies on the
    host in float64.
    """
    color, albedo, normal, depth = _reference._images(color, albedo, normal, depth, 'atrous')
    _float32('atrous', color=color, albedo=albedo, normal=normal, depth=depth)
    iterations = _reference._whole(iterations, 'iterations', 'atrous', 0)
    sigma_color, *guides = _reference._sigmas(dict(sigma_color=sigma_color, sigma_normal=sigma_normal,
                                                   sigma_depth=sigma_depth, sigma_albedo=sigma_albedo), 'atrous')
    if not isinstance(demodulate, (bool, np.bool_)):
        raise TypeError(f'atrous: demodulate must be True or False, got {type(demodulate).__name__}')
    image, albedo, normal, depth = _flat(color, albedo, normal, depth)
    divisor = _reference._demodulation(albedo, depth) if demodulate else None
    image = np.array(image / divisor if divisor is not None else image, np.float32)
    for step, sigma in _reference._schedule(iterations, sigma_color):
        image = _filter(image, albedo, normal, depth, step, (sigma, *guides))
    if divisor is not None:
        image = (image * divisor).astype(np.float32)
    return image.reshape(color.shape)


def _temporal_shape(pixels):
    """``(width, G)``: pixels per lane and lane groups per launch for ``pixels`` pixels."""
    width = 1
    while width < _TEMPORAL_WIDTH and 128 * width < pixels:
        width *= 2
    rows = -(-pixels // width)
    G = 1
    while G < _TEMPORAL_G and 128 * G < rows:
        G *= 2
    return width, G


def temporal(color, history, count, accept, max_frames):
    """Blend a new frame into the running mean, as ``reference.temporal``; returns ``(blended, counted)``.

    ``color`` and ``history`` must be float32 (TypeError otherwise); ``blended`` is float32, ``counted`` has the
    dtype of ``count``. max_frames is at most 2^24 here. Pixels are packed ``width`` to a lane.
    """
    color, history, count, accept, max_frames = _reference._temporal_inputs(color, history, count, accept,
                                                                             max_frames)
    _float32('temporal', color=color, history=history)
    pixels = count.size
    if not pixels:
        return np.zeros(color.shape, np.float32), np.zeros(count.shape, count.dtype)
    width, G = _temporal_shape(pixels)
    kernel = build('temporal', width, G, max_frames=max_frames)
    lanes = 128 * G
    rows = -(-pixels // (lanes * width)) * lanes

    def planar(array, channels):
        flat = np.zeros((rows * width, channels), np.float32)
        flat[:pixels] = array.reshape(pixels, channels)
        return flat.reshape(rows, width, channels).transpose(0, 2, 1)

    capped = np.minimum(count.astype(np.float64), max_frames).astype(np.float32)
    data = (planar(color, 3), planar(history, 3), planar(capped, 1), planar(accept.astype(np.float32), 1))
    blended, counted = [], []
    for start in range(0, rows, lanes):
        args = tuple(np.ascontiguousarray(part[start:start + lanes]).reshape(128, G, part.shape[1], width)
                     for part in data)
        mixed, number = kernel.simulate_batch(*args)
        blended.append(np.asarray(mixed, np.float32).reshape(lanes, 3, width))
        counted.append(np.asarray(number, np.float32).reshape(lanes, width))
    blended = np.concatenate(blended).transpose(0, 2, 1).reshape(-1, 3)[:pixels].reshape(color.shape)
    counted = np.rint(np.concatenate(counted).reshape(-1)[:pixels]).astype(count.dtype).reshape(count.shape)
    return blended, counted
