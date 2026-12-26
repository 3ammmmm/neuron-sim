# Copyright 2011-2022 Blender Foundation
# Adapted from https://projects.blender.org/blender/cycles; upstream terms apply to the original portions.
# Upstream files: intern/cycles/kernel/integrator/shade_surface.h, intern/cycles/kernel/integrator/shade_background.h,
#   intern/cycles/kernel/integrator/path_state.h, intern/cycles/kernel/light/common.h (power heuristic).
# Changes: NKI kernels batched over ray lanes, mirroring the NumPy forms of the reference role; a constant or per-ray
#   background; one light sample per vertex; Russian roulette on the largest throughput component; a fixed-epsilon
#   ray offset.
"""Path-tracing integrator steps as NKI kernels (devices "simulator" and "trainium").

One lane holds one ray: the ``(nenv, nray)`` lanes of every environment are flattened into rows and packed 128 by
``G`` per launch; every launch goes through ``Kernel.simulate_batch``, so it runs in the NKI simulator, or as a
standalone launch on a NeuronCore inside ``runtime.executor.using('trn')``. Boolean inputs travel as float32 0/1
lanes. The host only checks the arguments, packs the lanes and turns the 0/1 outputs back into booleans.

The options of each step are compile-time constants of its kernel: ``mis``, ``clamp`` and ``background`` for the
emission step, ``mis`` and ``clamp`` for the direct step, ``rr_depth``, ``epsilon`` and ``bounce`` for the advance
step. ``build`` keeps one kernel per step, ``G`` and constants for the life of the process. A per-ray background
selects the emission kernel built with ``background='input'``: its input ports are those of ``EMISSION.reads``
followed by ``'background'``, ``(1, 3)`` per lane.

Every kernel gives finite outputs on lanes whose inputs are all zero (every division has a denominator that a
select keeps away from zero), and every lane mask reaches radiance and path state through a predicated copy, never
through a multiply, so a NaN on a masked lane cannot leak into the result.

Engines: arithmetic, comparisons, selects, minimum and maximum run on the Vector engine; the divisions of the
power heuristic, the light estimate, the clamp and the Russian roulette correction take a Scalar-engine reciprocal
refined on the Vector engine. Results agree with the reference to about 1e-6 relative; the Russian roulette
decision ``rr < q`` can differ only where ``rr`` is within that distance of ``q``.
"""

from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.pathtrace.pathtrace_integrate import reference as _reference
from neuron_sim.render.pathtrace.pathtrace_integrate.static import ADVANCE, DIRECT, EMISSION, PathUpdate
from neuron_sim.render.pathtrace.pathtrace_math import kernel as _math
from neuron_sim.runtime import conv

_BUILT = {}
_LARGEST_G = 64
_VECTORS = frozenset(('throughput', 'radiance', 'emitted', 'light_radiance', 'bsdf_value', 'position', 'normal', 'wi',
                      'weight', 'origin', 'direction', 'background'))
_INPUT = 'input'
_BACKGROUND_PORTS = ('background',)
_DEFAULTS = {
    'emission': (('mis', True), ('clamp', 0.), ('background', (0., 0., 0.))),
    'direct': (('mis', True), ('clamp', 0.)),
    'advance': (('rr_depth', None), ('epsilon', None), ('bounce', None)),
}


def _width(name):
    return 3 if name in _VECTORS else 1


def _is_input(background):
    """True when ``background`` is the constant ``'input'``: the background arrives per lane."""
    return isinstance(background, str) and background == _INPUT


def _background(background):
    """The normalised background constant: ``'input'`` or three finite floats >= 0."""
    if _is_input(background):
        return _INPUT
    if isinstance(background, str):
        raise ValueError(f"build: background must be three numbers or 'input', got {background!r}")
    return _reference._background(background)


def _vector(tile):
    """The three ``(1, 1)`` column views of a ``(1, 3)`` field."""
    return tuple(tile.cols(axis) for axis in range(3))


def _largest(work, parts):
    """The largest of three tiles."""
    return work.maximum(work.maximum(parts[0], parts[1]), parts[2])


def _greater(work, tile, value):
    """1 where ``tile > value`` (an immediate), else 0; also 0 for NaN."""
    return work.op('greater', tile, work.const(tile, float(value)))


def _not(work, mask):
    return work.op('lt', mask, 0.5)


def _clamp(work, term, clamp):
    """Scale an RGB 3-tuple so that its largest component is at most ``clamp`` (0: unchanged)."""
    if clamp <= 0:
        return term
    largest = _largest(work, term)
    over = _greater(work, largest, clamp)
    scale = work.div(work.const(largest, clamp), work.select(over, largest, 1.))
    return tuple(work.select(over, work.op('mul', part, scale), part) for part in term)


def _store(cx, out, parts, mask):
    """Write ``parts`` into the columns of ``out`` where ``mask`` holds, zero elsewhere."""
    cx.issue('fill', out, out, 0.)
    for axis, part in enumerate(parts):
        cx.issue('copy_if', out.cols(axis), part, mask)


def _term(work, throughput, weight, light):
    """``(throughput * weight) * light`` per component; ``weight`` None means 1."""
    return tuple(work.op('mul', part if weight is None else work.op('mul', part, weight), value)
                 for part, value in zip(throughput, light, strict=True))


def emit_emission(cx, *, mis=True, clamp=0., background=(0., 0., 0.)):
    """Emit the emission step on the per-lane fields of ``cx``.

    Expects float32 fields named like ``EMISSION.reads`` (``(1, 3)`` for vectors, ``(1, 1)`` otherwise; ``hit``,
    ``delta`` and ``valid`` hold 0/1) and writes ``out_radiance`` ``(1, 3)``. ``mis``, ``clamp`` and
    ``background`` are compile-time constants with the meaning of the reference; ``background='input'`` reads the
    background of each lane from the field ``background`` ``(1, 3)`` instead of three numbers.
    """
    mis, clamp = _reference._weights('emission', mis, clamp)
    background = _background(background)
    fields = cx.fields
    work = _math.PathWork(cx)
    hit = fields['hit']
    weight = None
    if mis:
        light_pdf = fields['light_pdf']
        heuristic = _math.emit_power_heuristic(work, fields['bsdf_pdf'], light_pdf)
        unweighted = work.maximum(fields['delta'], work.op('le', light_pdf, 0.))
        weighted = work.op('mul', hit, _not(work, unweighted))
        weight = work.select(weighted, heuristic, 1.)
    sources = _vector(fields['background']) if _is_input(background) else background
    light = tuple(work.select(hit, part, value) for part, value in zip(_vector(fields['emitted']), sources,
                                                                        strict=True))
    term = _clamp(work, _term(work, _vector(fields['throughput']), weight, light), clamp)
    total = tuple(work.op('add', part, value) for part, value in zip(_vector(fields['radiance']), term, strict=True))
    _store(cx, fields['out_radiance'], total, fields['valid'])
    work.finish()


def emit_direct(cx, *, mis=True, clamp=0.):
    """Emit the direct-light step on the per-lane fields of ``cx``.

    Expects float32 fields named like ``DIRECT.reads`` (``(1, 3)`` for vectors, ``(1, 1)`` otherwise; ``unoccluded``,
    ``light_delta`` and ``valid`` hold 0/1) and writes ``out_radiance`` ``(1, 3)``. ``mis`` and ``clamp`` are
    compile-time constants with the meaning of the reference.
    """
    mis, clamp = _reference._weights('direct', mis, clamp)
    fields = cx.fields
    work = _math.PathWork(cx)
    light_pdf = fields['light_pdf']
    reached = work.op('mul', fields['unoccluded'], _greater(work, light_pdf, 0.))
    safe = work.select(reached, light_pdf, 1.)
    light = tuple(work.select(reached, work.div(work.op('mul', value, radiance), safe), 0.)
                  for value, radiance in zip(_vector(fields['bsdf_value']), _vector(fields['light_radiance']),
                                             strict=True))
    weight = None
    if mis:
        heuristic = _math.emit_power_heuristic(work, light_pdf, fields['bsdf_pdf'])
        weight = work.select(_not(work, fields['light_delta']), heuristic, 1.)
    term = _clamp(work, _term(work, _vector(fields['throughput']), weight, light), clamp)
    total = tuple(work.op('add', part, value) for part, value in zip(_vector(fields['radiance']), term, strict=True))
    _store(cx, fields['out_radiance'], total, fields['valid'])
    work.finish()


def emit_advance(cx, *, rr_depth, epsilon, bounce):
    """Emit the advance step on the per-lane fields of ``cx``.

    Expects float32 fields named like ``ADVANCE.reads`` (``(1, 3)`` for vectors, ``(1, 1)`` otherwise; ``delta``,
    ``hit`` and ``valid`` hold 0/1) and writes ``out_throughput``, ``out_origin``, ``out_direction`` ``(1, 3)``
    and ``out_pdf``, ``out_delta``, ``out_alive`` ``(1, 1)``. ``rr_depth``, ``epsilon`` and ``bounce`` are
    compile-time constants; Russian roulette is emitted only when ``bounce >= rr_depth``.
    """
    rr_depth, epsilon, bounce = _reference._roulette(rr_depth, epsilon, bounce)
    fields = cx.fields
    work = _math.PathWork(cx)
    weight = _vector(fields['weight'])
    alive = work.op('mul', work.op('mul', fields['valid'], fields['hit']), _greater(work, _largest(work, weight), 0.))
    throughput = tuple(work.op('mul', part, value) for part, value in zip(_vector(fields['throughput']), weight,
                                                                          strict=True))
    if bounce >= rr_depth:
        q = work.minimum(_largest(work, throughput), 1.)
        alive = work.op('mul', alive, work.op('greater', q, fields['rr']))
        safe = work.select(_greater(work, q, 0.), q, 1.)
        throughput = tuple(work.div(part, safe) for part in throughput)
    wi = _vector(fields['wi'])
    origin = _math.emit_offset_origin(work, _vector(fields['position']), _vector(fields['normal']), wi, epsilon)
    _store(cx, fields['out_throughput'], throughput, alive)
    _store(cx, fields['out_origin'], origin, alive)
    _store(cx, fields['out_direction'], wi, alive)
    _store(cx, fields['out_pdf'], (fields['pdf'],), alive)
    _store(cx, fields['out_delta'], (fields['delta'],), alive)
    cx.issue('copy', fields['out_alive'], alive)
    work.finish()


def _context(G, binding, extra=()):
    """A fresh context with the input fields in read order, then ``extra`` inputs (slots ``0 ..``), then the
    ``out_`` fields."""
    cx = conv.Context(G)
    for name in (*binding.reads, *extra):
        cx.fields[name] = cx.temp(1, _width(name))
    for name in binding.writes:
        cx.fields['out_' + name] = cx.temp(1, _width(name))
    return cx


def _program(cx, binding, extra=()):
    """Freeze the emission: ``(shapes, dtypes, ops, output slots)``; counts the DMAs."""
    outputs = tuple(cx.fields['out_' + name].slot for name in binding.writes)
    cx.instructions['DMA'] += len(binding.reads) + len(extra) + len(outputs)
    return tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops), outputs


def _kernel(cx, binding, function, shapes, extra=()):
    """The ``conv.Kernel`` of one step; ``extra`` input ports follow ``binding.reads`` and name the inputs."""
    inputs = len(binding.reads) + len(extra)
    names = {'input_names': (*binding.reads, *extra)} if extra else {}
    return conv.Kernel(binding.segment, binding.reads, binding.writes, cx.G, cx.instructions, cx.slot_bytes,
                       function, shapes[:inputs], (np.float32,) * inputs, **names)


def _build_emission(G, constants):
    if _is_input(constants['background']):
        return _build_emission_input(G, constants)
    cx = _context(G, EMISSION)
    emit_emission(cx, **constants)
    shapes, dtypes, ops, outputs = _program(cx, EMISSION)

    @nki.jit
    def emission_kernel(throughput, radiance, hit, emitted, bsdf_pdf, delta, light_pdf, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((throughput, radiance, hit, emitted, bsdf_pdf, delta, light_pdf, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _math.execute_ops(slots, ops)
        result = nl.ndarray(shapes[outputs[0]], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[outputs[0]])
        return result

    return _kernel(cx, EMISSION, emission_kernel, shapes)


def _build_emission_input(G, constants):
    """The emission kernel with a per-lane background port after the ``EMISSION.reads`` ports."""
    cx = _context(G, EMISSION, _BACKGROUND_PORTS)
    emit_emission(cx, **constants)
    shapes, dtypes, ops, outputs = _program(cx, EMISSION, _BACKGROUND_PORTS)

    @nki.jit
    def emission_input_kernel(throughput, radiance, hit, emitted, bsdf_pdf, delta, light_pdf, valid, background):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((throughput, radiance, hit, emitted, bsdf_pdf, delta, light_pdf, valid,
                                       background)):
            nisa.dma_copy(dst=slots[index], src=field)
        _math.execute_ops(slots, ops)
        result = nl.ndarray(shapes[outputs[0]], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[outputs[0]])
        return result

    return _kernel(cx, EMISSION, emission_input_kernel, shapes, _BACKGROUND_PORTS)


def _build_direct(G, constants):
    cx = _context(G, DIRECT)
    emit_direct(cx, **constants)
    shapes, dtypes, ops, outputs = _program(cx, DIRECT)

    @nki.jit
    def direct_kernel(throughput, radiance, unoccluded, light_radiance, light_pdf, light_delta, bsdf_value, bsdf_pdf,
                      valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((throughput, radiance, unoccluded, light_radiance, light_pdf, light_delta,
                                       bsdf_value, bsdf_pdf, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _math.execute_ops(slots, ops)
        result = nl.ndarray(shapes[outputs[0]], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[outputs[0]])
        return result

    return _kernel(cx, DIRECT, direct_kernel, shapes)


def _build_advance(G, constants):
    cx = _context(G, ADVANCE)
    emit_advance(cx, **constants)
    shapes, dtypes, ops, outputs = _program(cx, ADVANCE)

    @nki.jit
    def advance_kernel(throughput, position, normal, wi, weight, pdf, delta, hit, rr, valid):
        slots = [nl.ndarray(shapes[index], dtype=dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((throughput, position, normal, wi, weight, pdf, delta, hit, rr, valid)):
            nisa.dma_copy(dst=slots[index], src=field)
        _math.execute_ops(slots, ops)
        results = [nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm) for slot in outputs]
        for index in range(len(outputs)):
            nisa.dma_copy(dst=results[index], src=slots[outputs[index]])
        return results[0], results[1], results[2], results[3], results[4], results[5]

    return _kernel(cx, ADVANCE, advance_kernel, shapes)


_BUILDERS = {'emission': _build_emission, 'direct': _build_direct, 'advance': _build_advance}


def _constants(kind, given):
    """The normalised compile-time constants of ``kind`` as an ordered tuple of ``(name, value)`` pairs."""
    defaults = dict(_DEFAULTS[kind])
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise TypeError(f'build: unexpected constants for {kind!r}: {", ".join(unknown)}')
    values = {name: given.get(name, default) for name, default in defaults.items()}
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise TypeError(f'build: {kind!r} needs the constants {", ".join(missing)}')
    if kind == 'advance':
        normal = dict(zip(('rr_depth', 'epsilon', 'bounce'), _reference._roulette(**values), strict=True))
    else:
        normal = dict(zip(('mis', 'clamp'), _reference._weights(kind, values['mis'], values['clamp']), strict=True))
        if kind == 'emission':
            normal['background'] = _background(values['background'])
    return tuple(normal.items())


def build(kind, G=1, **constants):
    """Build the kernel of one step for ``128 * G`` rays per launch.

    ``kind`` is ``'emission'``, ``'direct'`` or ``'advance'``; ``constants`` are that step's options (``mis``,
    ``clamp``, ``background``; ``mis``, ``clamp``; ``rr_depth``, ``epsilon``, ``bounce``), the first two steps with
    the reference defaults, the advance step with all three required. The emission ``background`` is three numbers
    or ``'input'``; ``'input'`` builds a kernel whose input ports are ``EMISSION.reads`` followed by
    ``'background'`` ``(1, 3)`` per lane. Built once per step, ``G`` and constants and kept for the process.
    Raises ``conv.CapacityError`` when the lanes of ``G`` do not fit in SBUF.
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


def _float32(fields, function):
    """Every float input as float32 rows; masks as 0/1 float32 rows. Raises TypeError for other float dtypes."""
    rows = {}
    for name, array in fields.items():
        if array.dtype == np.bool_:
            array = array.astype(np.float32)
        elif array.dtype != np.float32:
            raise TypeError(f'{function}: the kernel takes float32 only, {name} is {array.dtype}')
        rows[name] = np.ascontiguousarray(array.reshape(-1, _width(name)))
    return rows


def _launch(kind, constants, binding, fields, valid):
    """Run one step over every lane; returns the outputs in ``binding.writes`` order, shaped per lane."""
    nenv, nray = valid.shape
    rows = nenv * nray
    data = _float32({**fields, 'valid': valid}, kind)
    G = _group(rows)
    while True:
        try:
            kernel = build(kind, G, **constants)
            break
        except conv.CapacityError:
            if G == 1:
                raise
            G //= 2
    chunks = [[] for _ in binding.writes]
    for args in kernel.batches(SimpleNamespace(nenv=rows, **data)):
        outputs = kernel.simulate_batch(*args)
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)
        for parts, name, array in zip(chunks, binding.writes, outputs, strict=True):
            parts.append(np.asarray(array, np.float32).reshape(-1, _width(name)))
    results = []
    for parts, name in zip(chunks, binding.writes, strict=True):
        array = np.concatenate(parts)[:rows]
        results.append(array.reshape(nenv, nray, 3) if _width(name) == 3 else array.reshape(nenv, nray))
    return results


def emission(throughput, radiance, hit, emitted, background, bsdf_pdf, delta, light_pdf, valid, *, mis=True,
             clamp=0.):
    """Add the light found by the current path rays to their radiance; returns the new radiance ``(nenv, nray, 3)``.

    Same arguments, rules and result as the reference ``emission``; float arrays, a background array included,
    must be float32 (TypeError otherwise). ``mis``, ``clamp`` and three background numbers select the compiled
    kernel; a background array ``(nenv, nray, 3)`` selects the kernel built with ``background='input'`` and is
    uploaded per lane.
    """
    per_ray = _reference._per_ray(background)
    if per_ray:
        constants = {'mis': mis, 'clamp': clamp, 'background': _INPUT}
    else:
        constants = {'mis': mis, 'clamp': clamp, 'background': _reference._background(background)}
    fields, valid = _reference._emission_inputs(throughput, radiance, hit, emitted, bsdf_pdf, delta, light_pdf, valid)
    if per_ray:
        fields['background'] = _reference._background_rays(background, valid.shape)
    _constants('emission', constants)
    if not valid.size:
        return np.zeros((*valid.shape, 3), np.float32)
    radiance, = _launch('emission', constants, EMISSION, fields, valid)
    return radiance


def direct(throughput, radiance, unoccluded, light_radiance, light_pdf, light_delta, bsdf_value, bsdf_pdf, valid, *,
           mis=True, clamp=0.):
    """Add one light sample per ray to the path radiance; returns the new radiance ``(nenv, nray, 3)``.

    Same arguments, rules and result as the reference ``direct``; float arrays must be float32 (TypeError
    otherwise). ``mis`` and ``clamp`` select the compiled kernel.
    """
    constants = {'mis': mis, 'clamp': clamp}
    fields, valid = _reference._direct_inputs(throughput, radiance, unoccluded, light_radiance, light_pdf,
                                              light_delta, bsdf_value, bsdf_pdf, valid)
    _constants('direct', constants)
    if not valid.size:
        return np.zeros((*valid.shape, 3), np.float32)
    radiance, = _launch('direct', constants, DIRECT, fields, valid)
    return radiance


def advance(throughput, position, normal, wi, weight, pdf, delta, hit, rr, bounce, valid, *, rr_depth, epsilon):
    """Advance every path past one scattering event; returns a ``PathUpdate``.

    Same arguments, rules and result as the reference ``advance``; float arrays must be float32 (TypeError
    otherwise). ``rr_depth``, ``epsilon`` and ``bounce`` select the compiled kernel. ``delta`` and ``alive`` come
    back as booleans.
    """
    constants = {'rr_depth': rr_depth, 'epsilon': epsilon, 'bounce': bounce}
    fields, valid = _reference._advance_inputs(throughput, position, normal, wi, weight, pdf, delta, hit, rr, valid)
    _constants('advance', constants)
    if not valid.size:
        vectors = np.zeros((*valid.shape, 3), np.float32)
        scalars = np.zeros(valid.shape, np.float32)
        flags = np.zeros(valid.shape, bool)
        return PathUpdate(vectors, vectors.copy(), vectors.copy(), scalars, flags, flags.copy())
    throughput, origin, direction, pdf, delta, alive = _launch('advance', constants, ADVANCE, fields, valid)
    return PathUpdate(throughput=throughput, origin=origin, direction=direction, pdf=pdf, delta=delta > 0.5,
                      alive=alive > 0.5)
