"""Film of the path tracer as NKI kernels (devices "simulator" and "trainium").

One lane holds one pixel: the ``(nenv, nray)`` lanes are flattened into rows and packed 128 by ``G`` per launch;
every launch goes through ``Kernel.simulate_batch``, so it runs in the NKI simulator, or as a standalone launch on
a NeuronCore inside ``runtime.executor.using('trn')``. ``valid`` and ``hit`` travel as float32 0/1 lanes.

``accumulate`` is a masked add on the Vector engine and equals the reference bit for bit. ``resolve`` multiplies by
the float32 factor ``exposure / count``, a compile-time constant of its kernel, and also equals the reference.
``accumulate_aov`` is the same masked add over the eight AOV columns and equals the reference bit for bit.
``tonemap`` evaluates the filmic curve on the Vector engine; its one division takes a Scalar-engine reciprocal
refined on the Vector engine, so it agrees with the reference to about 1e-6 relative. Every kernel gives finite
outputs for lanes whose inputs are all zero, and masks are applied with predicated copies, never multiplies.

The sRGB encoding and the AOV resolve have no kernel: ``reference.encode_srgb`` and ``reference.resolve_aov`` run
on the host for every device.
"""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.pathtrace.pathtrace_film import reference as _reference
from neuron_sim.render.pathtrace.pathtrace_film.static import ACCUMULATE, AOV, AOV_WIDTH, RESOLVE, TONEMAP
from neuron_sim.render.pathtrace.pathtrace_math import kernel as _math
from neuron_sim.runtime import conv

_BUILT = {}
_LARGEST_G = 64
_KINDS = {'accumulate': ACCUMULATE, 'resolve': RESOLVE, 'aov': AOV, 'tonemap': TONEMAP}
_WIDTHS = {'total': 3, 'value': 3, 'valid': 1, 'linear': 3}
_AOV_WIDTHS = {'total': AOV_WIDTH, 'albedo': 3, 'normal': 3, 'depth': 1, 'hit': 1}


def _factor(count, exposure):
    """The float32 value of ``exposure / count`` as a Python float."""
    return float(np.float32(_reference._scale(count, exposure)))


def _emit_aov(cx):
    """``out_total = total + [albedo, normal, depth, 1]`` on lanes where ``hit`` is 1, else ``total``."""
    fields = cx.fields
    hit = fields['hit']
    added = cx.temp(1, AOV_WIDTH)
    cx.issue('fill', added, added, 0.)
    for axis in range(3):
        cx.issue('copy_if', added.cols(axis), fields['albedo'].cols(axis), hit)
        cx.issue('copy_if', added.cols(3 + axis), fields['normal'].cols(axis), hit)
    cx.issue('copy_if', added.cols(6), fields['depth'], hit)
    cx.issue('copy_if', added.cols(7), hit, hit)
    cx.issue('add', fields['out_total'], fields['total'], added)
    cx.release(added)


def _emit_tonemap(cx, curve):
    """``out_display`` = the tone curve ``curve`` of ``linear``, with the operation order of the reference."""
    fields = cx.fields
    if curve == 'none':
        cx.issue('copy', fields['out_display'], fields['linear'])
        return
    a, b, c, d, e = _reference._FILMIC
    work = _math.PathWork(cx)
    x = work.clip(fields['linear'], 0., _reference._FILMIC_CAP)
    numerator = work.op('mul', x, work.op('offset', work.op('scale', x, a), b))
    denominator = work.op('offset', work.op('mul', x, work.op('offset', work.op('scale', x, c), d)), e)
    display = work.clip(work.div(numerator, denominator), 0., 1.)
    cx.issue('copy', fields['out_display'], display)
    work.finish()


def emit(cx, kind, **constants):
    """Emit one film step on the per-lane fields of ``cx``.

    ``'accumulate'``: float32 fields ``total``, ``value`` ``(1, 3)`` and ``valid`` ``(1, 1)`` (0/1); writes
    ``out_total`` = ``total + value`` where valid, else ``total``. ``'resolve'``: field ``total`` ``(1, 3)``;
    writes ``out_linear`` = ``total * float32(exposure / count)``, with ``count`` and ``exposure`` given as
    constants. ``'aov'``: fields ``total`` ``(1, 8)``, ``albedo``, ``normal`` ``(1, 3)``, ``depth`` and ``hit``
    ``(1, 1)`` (0/1, already combined with the lane mask); writes ``out_total`` = ``total + [albedo, normal, depth,
    1]`` where ``hit``, else ``total``. ``'tonemap'``: field ``linear`` ``(1, 3)``; writes ``out_display`` = the
    curve given by the constant ``curve`` (``'none'`` copies). The ``'tonemap'`` ops include ``'minimum'`` and
    ``'maximum'``, so a kernel that emits it runs its ops with ``pathtrace_math.kernel.execute_ops``; the other
    kinds emit plain ``runtime.conv`` ops.
    """
    fields = cx.fields
    if kind == 'accumulate':
        if constants:
            raise TypeError(f'emit: accumulate takes no constants, got {", ".join(sorted(constants))}')
        added = cx.temp(1, 3)
        cx.issue('fill', added, added, 0.)
        for axis in range(3):
            cx.issue('copy_if', added.cols(axis), fields['value'].cols(axis), fields['valid'])
        cx.issue('add', fields['out_total'], fields['total'], added)
        cx.release(added)
    elif kind == 'resolve':
        if set(constants) != {'count', 'exposure'}:
            raise TypeError('emit: resolve takes the constants count and exposure')
        cx.issue('scale', fields['out_linear'], fields['total'], _factor(constants['count'], constants['exposure']))
    elif kind == 'aov':
        if constants:
            raise TypeError(f'emit: aov takes no constants, got {", ".join(sorted(constants))}')
        _emit_aov(cx)
    elif kind == 'tonemap':
        if set(constants) != {'curve'}:
            raise TypeError('emit: tonemap takes the constant curve')
        _emit_tonemap(cx, _reference._curve(constants['curve'], 'emit'))
    else:
        raise ValueError(f'emit: kind must be one of {tuple(_KINDS)}, got {kind!r}')


def _build_accumulate(G, constants):
    cx = conv.Context(G)
    for name in ACCUMULATE.reads:
        cx.fields[name] = cx.temp(1, _WIDTHS[name])
    cx.fields['out_total'] = cx.temp(1, 3)
    emit(cx, 'accumulate', **constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output = cx.fields['out_total'].slot
    cx.instructions['DMA'] += len(ACCUMULATE.reads) + 1

    @nki.jit
    def accumulate_kernel(total, value, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((total, value, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    inputs = len(ACCUMULATE.reads)
    return conv.Kernel(ACCUMULATE.segment, ACCUMULATE.reads, ACCUMULATE.writes, G, cx.instructions, cx.slot_bytes,
                       accumulate_kernel, shapes[:inputs], (np.float32,) * inputs)


def _build_resolve(G, constants):
    cx = conv.Context(G)
    cx.fields['total'] = cx.temp(1, 3)
    cx.fields['out_linear'] = cx.temp(1, 3)
    emit(cx, 'resolve', **constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output = cx.fields['out_linear'].slot
    cx.instructions['DMA'] += 2

    @nki.jit
    def resolve_kernel(total):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=total)
        conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return conv.Kernel(RESOLVE.segment, RESOLVE.reads, RESOLVE.writes, G, cx.instructions, cx.slot_bytes,
                       resolve_kernel, shapes[:1], (np.float32,))


def _build_aov(G, constants):
    cx = conv.Context(G)
    for name in AOV.reads:
        cx.fields[name] = cx.temp(1, _AOV_WIDTHS[name])
    cx.fields['out_total'] = cx.temp(1, AOV_WIDTH)
    emit(cx, 'aov', **constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output = cx.fields['out_total'].slot
    cx.instructions['DMA'] += len(AOV.reads) + 1

    @nki.jit
    def aov_kernel(total, albedo, normal, depth, hit):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((total, albedo, normal, depth, hit)):
            nisa.dma_copy(dst=slots[index], src=field)
        conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    inputs = len(AOV.reads)
    return conv.Kernel(AOV.segment, AOV.reads, AOV.writes, G, cx.instructions, cx.slot_bytes, aov_kernel,
                       shapes[:inputs], (np.float32,) * inputs)


def _build_tonemap(G, constants):
    cx = conv.Context(G)
    cx.fields['linear'] = cx.temp(1, 3)
    cx.fields['out_display'] = cx.temp(1, 3)
    emit(cx, 'tonemap', **constants)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output = cx.fields['out_display'].slot
    cx.instructions['DMA'] += 2

    @nki.jit
    def tonemap_kernel(linear):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[0], src=linear)
        _math.execute_ops(slots, ops)
        result = nl.ndarray(shapes[output], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[output])
        return result

    return conv.Kernel(TONEMAP.segment, TONEMAP.reads, TONEMAP.writes, G, cx.instructions, cx.slot_bytes,
                       tonemap_kernel, shapes[:1], (np.float32,))


_BUILDERS = {'accumulate': _build_accumulate, 'resolve': _build_resolve, 'aov': _build_aov,
             'tonemap': _build_tonemap}


def _constants(kind, given):
    """The normalised compile-time constants of ``kind`` as an ordered tuple of ``(name, value)`` pairs."""
    if kind in ('accumulate', 'aov'):
        if given:
            raise TypeError(f'build: {kind} takes no constants, got {", ".join(sorted(given))}')
        return ()
    if kind == 'tonemap':
        if set(given) != {'curve'}:
            raise TypeError(f'build: tonemap takes exactly the constant curve, got {", ".join(sorted(given))}')
        return ('curve', _reference._curve(given['curve'], 'build')),
    unknown = sorted(set(given) - {'count', 'exposure'})
    if unknown:
        raise TypeError(f'build: unexpected constants for resolve: {", ".join(unknown)}')
    if set(given) != {'count', 'exposure'}:
        raise TypeError('build: resolve needs the constants count and exposure')
    _reference._scale(given['count'], given['exposure'])
    return ('count', float(given['count'])), ('exposure', float(given['exposure']))


def build(kind, G=1, **constants):
    """Build the ``'accumulate'``, ``'resolve'``, ``'aov'`` or ``'tonemap'`` kernel for ``128 * G`` pixel lanes.

    ``accumulate`` and ``aov`` take no constants; ``resolve`` needs ``count`` (> 0) and ``exposure`` (>= 0);
    ``tonemap`` needs ``curve`` (``'none'`` or ``'filmic'``). The input ports follow the binding of the kind
    (``ACCUMULATE``, ``RESOLVE``, ``AOV``, ``TONEMAP``), one lane per pixel. Built once per kind, ``G`` and
    constants and kept for the process.
    """
    if kind not in _BUILDERS:
        raise ValueError(f'build: kind must be one of {tuple(_BUILDERS)}, got {kind!r}')
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    normal = _constants(kind, constants)
    key = (kind, G, normal)
    if key not in _BUILT:
        _BUILT[key] = _BUILDERS[kind](G, dict(normal))
    return _BUILT[key]


def _group(rows):
    """The smallest power of two ``G`` with ``128 * G >= rows``, at most ``_LARGEST_G``."""
    G = 1
    while 128 * G < rows and G < _LARGEST_G:
        G *= 2
    return G


def _run(kernel, rows, data, width=3):
    """Launch ``kernel`` over ``rows`` lanes of ``data`` and return the ``(rows, width)`` output."""
    parts = []
    for args in kernel.batches(SimpleNamespace(nenv=rows, **data)):
        output = kernel.simulate_batch(*args)
        if isinstance(output, (tuple, list)):
            output, = output
        parts.append(np.asarray(output, np.float32).reshape(-1, width))
    return np.concatenate(parts)[:rows]


def _float32(name, array, function, width=3):
    if array.dtype != np.float32:
        raise TypeError(f'{function}: the kernel takes float32 only, {name} is {array.dtype}')
    return np.ascontiguousarray(array.reshape(-1, width))


def accumulate(total, value, valid):
    """Return ``total + where(valid, value, 0)`` as float32 ``(nenv, nray, 3)``.

    Same arguments and result as the reference ``accumulate``; ``total`` and ``value`` must be float32
    (TypeError otherwise).
    """
    total, value, valid = _reference._accumulate_inputs(total, value, valid)
    data = {'total': _float32('total', total, 'accumulate'), 'value': _float32('value', value, 'accumulate'),
            'valid': np.ascontiguousarray(valid.reshape(-1, 1), dtype=np.float32)}
    rows = valid.size
    if not rows:
        return np.zeros(total.shape, np.float32)
    kernel = build('accumulate', _group(rows))
    return _run(kernel, rows, data).reshape(total.shape)


def resolve(total, count, exposure):
    """Return the linear image ``total * (exposure / count)`` as float32 ``(nenv, nray, 3)``.

    Same arguments and result as the reference ``resolve``; ``total`` must be float32 (TypeError otherwise).
    ``count`` and ``exposure`` select the compiled kernel.
    """
    total = _reference._float(total, 'total', 'resolve')
    _reference._scale(count, exposure)
    data = {'total': _float32('total', total, 'resolve')}
    rows = total.shape[0] * total.shape[1]
    if not rows:
        return np.zeros(total.shape, np.float32)
    kernel = build('resolve', _group(rows), count=count, exposure=exposure)
    return _run(kernel, rows, data).reshape(total.shape)


def accumulate_aov(total, albedo, normal, depth, hit, valid):
    """Return the AOV sums after one more sample as float32 ``(nenv, nray, 8)``.

    Same arguments and result as the reference ``accumulate_aov``; ``total``, ``albedo``, ``normal`` and ``depth``
    must be float32 (TypeError otherwise). The host combines ``valid & hit`` into the one 0/1 lane the kernel takes.
    """
    total, albedo, normal, depth, hit, valid = _reference._aov_inputs(total, albedo, normal, depth, hit, valid)
    data = {'total': _float32('total', total, 'accumulate_aov', AOV_WIDTH),
            'albedo': _float32('albedo', albedo, 'accumulate_aov'),
            'normal': _float32('normal', normal, 'accumulate_aov'),
            'depth': _float32('depth', depth, 'accumulate_aov', 1),
            'hit': np.ascontiguousarray((valid & hit).reshape(-1, 1), dtype=np.float32)}
    rows = valid.size
    if not rows:
        return np.zeros(total.shape, np.float32)
    kernel = build('aov', _group(rows))
    return _run(kernel, rows, data, AOV_WIDTH).reshape(total.shape)


def tonemap(linear, curve):
    """Map linear radiance ``(..., 3)`` to display radiance with the tone curve ``curve``.

    Same arguments and result as the reference ``tonemap``; ``linear`` must be float32 (TypeError otherwise).
    ``'none'`` returns ``linear`` itself without a launch; ``'filmic'`` runs the tonemap kernel over every pixel
    and returns float32 of the input shape.
    """
    curve = _reference._curve(curve, 'tonemap')
    linear = _reference._linear(linear, 'tonemap')
    if linear.dtype != np.float32:
        raise TypeError(f'tonemap: the kernel takes float32 only, linear is {linear.dtype}')
    if curve == 'none':
        return linear
    rows = linear.size // 3
    if not rows:
        return np.zeros(linear.shape, np.float32)
    data = {'linear': _float32('linear', linear, 'tonemap')}
    kernel = build('tonemap', _group(rows), curve=curve)
    return _run(kernel, rows, data).reshape(linear.shape)
