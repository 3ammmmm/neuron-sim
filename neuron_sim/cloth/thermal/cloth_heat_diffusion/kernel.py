"""In-plane Fourier conduction on a statically indexed triangle mesh."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import _products, _release
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.cloth.core.surface_triangle_deformation.kernel import _norm
from neuron_sim.types import Binding


class ClothHeatDiffusion(NamedTuple):
    gradient: np.ndarray
    heat_flux: np.ndarray
    face_power: np.ndarray
    nodal_capacity: np.ndarray
    nodal_power: np.ndarray
    fixed_power: np.ndarray
    temperature: np.ndarray
    valid: np.ndarray


BINDING = Binding('cloth_heat_diffusion',
                  ('reference', 'warp', 'weft', 'thickness', 'heat_capacity', 'temperature', 'dt', 'source', 'fixed'),
                  ClothHeatDiffusion._fields)


def _inverse(cx, operand, mask):
    return emit_recip_or(cx, operand, mask, 0., seed=lambda context, value: context.binary('recip_exact', value),
                         steps=0)


def _geometry(cx, reference, thickness):
    rows = reference.shape[0]
    first, second = (cx.temp(rows, 3) for _ in range(2))
    for edge, start in ((first, 2), (second, 4)):
        cx.issue('sub', edge.cols(0, 2), reference.cols(start, 2), reference.cols(0, 2))
        cx.issue('fill', edge.cols(2), edge.cols(2), 0.)
    threshold = _norm(cx, first)
    length = _norm(cx, second)
    cx.issue('mul', threshold, threshold, length)
    cx.issue('scale', threshold, threshold, 2.**-23)
    cx.release(length)
    det = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', det, det, cross)
    cx.release(cross)
    magnitude = cx.binary('abs', det)
    valid = cx.binary('greater', magnitude, threshold)
    volume = cx.select(valid, magnitude, 0.)
    cx.issue('scale', volume, volume, .5)
    cx.issue('mul', volume, volume, thickness)
    _release(cx, threshold, magnitude)
    inverse = _inverse(cx, det, valid)
    basis = cx.temp(rows, 4)
    for index, edge in enumerate((second, first)):
        for axis in range(2):
            component = basis.cols(2 * index + axis)
            cx.issue('mul', component, edge.cols(1 - axis), inverse)
            if index != axis:
                cx.issue('neg', component, component)
    _release(cx, first, second, det, inverse)
    return basis, volume, valid


def emit(cx, faces):
    """Read resident inputs and bind all eight outputs, preserving caller tiles."""
    reference, warp, weft, thickness, heat, state, dt, source, fixed = (cx.fields[name] for name in BINDING.reads)
    basis, volume, valid = _geometry(cx, reference, thickness)
    corners = [_conv.gather_static(cx, state, indices) for indices in zip(*faces, strict=True)]
    for end in corners[1:]:
        cx.issue('sub', end, end, corners[0])
    gradient = cx.temp(len(faces), 2)
    flux = cx.temp(len(faces), 2)
    for axis, conductivity in enumerate((warp, weft)):
        _products(cx, gradient.cols(axis), ((corners[1], basis.cols(axis)), (corners[2], basis.cols(axis + 2))))
        cx.issue('mul', flux.cols(axis), gradient.cols(axis), conductivity)
    cx.issue('neg', flux, flux)
    _release(cx, *corners)
    power = cx.temp(len(faces), 3)
    for index in range(2):
        end = power.cols(index + 1)
        _products(cx, end, ((flux.cols(axis), basis.cols(2 * index + axis)) for axis in range(2)))
        cx.issue('mul', end, end, volume)
    cx.issue('add', power.cols(0), power.cols(1), power.cols(2))
    cx.issue('neg', power.cols(0), power.cols(0))
    cx.release(basis)

    share = cx.binary('mul', volume, heat)
    cx.issue('scale', share, share, 1. / 3.)
    cx.release(volume)
    capacity = cx.binary('fill', state, 0.)
    net = cx.binary('copy', source)
    for row, face in enumerate(faces):
        for corner, vertex in enumerate(face):
            target = capacity.rows(vertex, 1)
            cx.issue('add', target, target, share.rows(row, 1))
            target = net.rows(vertex, 1)
            cx.issue('add', target, target, power.rows(row, 1).cols(corner))
    cx.release(share)
    negative = cx.binary('neg', net)
    reaction = cx.select(fixed, negative, 0.)
    cx.release(negative)
    zero = cx.binary('fill', state, 0.)
    active = cx.binary('greater', capacity, zero)
    moving = cx.binary('greater', dt, zero.rows(0, 1))
    cx.issue('mul_rows', active, active, moving)
    cx.release(moving)
    cx.issue('copy_if', active, zero, fixed)
    cx.release(zero)
    inverse = _inverse(cx, capacity, active)
    change = cx.binary('mul_rows', net, dt)
    cx.issue('mul', change, change, inverse)
    cx.issue('add', change, state, change)
    updated = cx.select(active, change, state)
    _release(cx, change, inverse, active)
    cx.fields.update(gradient=gradient, heat_flux=flux, face_power=power, nodal_capacity=capacity,
                     nodal_power=net, fixed_power=reaction, temperature=updated, valid=valid)


def build(faces, nvertex, G=1):
    """Specialize only topology, vertex count and physical batch width."""
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu' or not len(faces):
        raise ValueError('expected nonempty integer faces (face, 3)')
    if (faces < 0).any() or (faces >= nvertex).any():
        raise IndexError('face vertex out of bounds')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        rows = nvertex if name in ('temperature', 'source', 'fixed') else len(faces)
        cx.fields[name] = cx.temp(1 if name == 'dt' else rows, 6 if name == 'reference' else 1,
                                  nl.int32 if name == 'fixed' else nl.float32)
    emit(cx, faces.tolist())
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] = len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(reference, warp, weft, thickness, heat_capacity, temperature, dt, source, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (reference, warp, weft, thickness, heat_capacity, temperature, dt, source, fixed)
        for index, field in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(BINDING.reads)], (np.float32,) * 8 + (np.int32,))


def _pack(reference, faces, warp, weft, thickness, heat_capacity, temperature, dt, source, fixed):
    if temperature.dtype != np.float32 or reference.dtype != np.float32:
        raise TypeError('expected float32 coordinates and temperatures')
    nenv, nvertex = temperature.shape
    if reference.shape == (nvertex, 2):
        reference = reference[faces]
    if reference.shape != (len(faces), 3, 2):
        raise ValueError('expected material coordinates per vertex or face corner')
    fixed = np.broadcast_to(fixed, temperature.shape)
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed mask')

    def parameter(value, shape):
        array = np.broadcast_to(np.asarray(value, np.float32), shape)
        if not np.isfinite(array).all() or (array < 0).any():
            raise ValueError('expected finite nonnegative material parameters and timestep')
        return array

    shape = (nenv, len(faces))
    return SimpleNamespace(nenv=nenv, reference=np.broadcast_to(reference, (*shape, 3, 2)),
                           warp=parameter(warp, shape), weft=parameter(weft, shape),
                           thickness=parameter(thickness, shape), heat_capacity=parameter(heat_capacity, shape),
                           temperature=temperature, dt=parameter(dt, (nenv,)), fixed=fixed,
                           source=np.broadcast_to(np.asarray(source, np.float32), temperature.shape))


def _unpack(batches, nenv, nface, nvertex):
    tails = ((nface, 2), (nface, 2), (nface, 3)) + ((nvertex,),) * 4 + ((nface,),)
    fields = [np.concatenate([batch[index] for batch in batches]).reshape(-1, *tail)[:nenv]
              if batches else np.empty((0, *tail), np.float32) for index, tail in enumerate(tails)]
    fields[-1] = fields[-1].astype(bool)
    return ClothHeatDiffusion(*fields)


def cloth_heat_diffusion(reference, faces, warp, weft, thickness, heat_capacity, temperature, dt, *,
                         source=0, fixed=False, G=1):
    """Simulate one explicit step from the supplied float32 nodal temperatures."""
    if temperature.ndim != 2:
        raise ValueError('expected temperature (env, vertex)')
    program = build(faces, temperature.shape[1], G)
    data = _pack(reference, faces, warp, weft, thickness, heat_capacity, temperature, dt, source, fixed)
    batches = [program.simulate_batch(*args) for args in program.batches(data)]
    return _unpack(batches, data.nenv, len(faces), temperature.shape[1])
