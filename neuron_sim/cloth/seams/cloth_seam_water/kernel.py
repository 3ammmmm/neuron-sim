"""Simultaneous stitch transport and wet membrane loads on a static triangle mesh."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cloth.thermal.cloth_hygrostrain import kernel as cloth_hygrostrain
from neuron_sim.primitives.vector_math.kernel import _release
from neuron_sim.cloth.thermal.cloth_thermal_relaxation.kernel import _reference
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.cloth.seams.cloth_seam_water.static import BINDING

ClothSeamWater = namedtuple('ClothSeamWater', BINDING.writes)


def _issue(cx, name, dst, left, right=None):
    cx.ops.append((name, dst.ref(), left.ref(), None if right is None else right.ref()))
    cx.instructions['Vector'] += 1


def _execute_ops(tiles, ops):
    for instruction in ops:
        name, dest, left, right = instruction
        dst = _conv._view(tiles, dest)
        src = _conv._view(tiles, left)
        if name == 'match':
            ids = _conv._view(tiles, right).permute((0, 1, 3, 2))
            nisa.tensor_tensor(dst=dst, data1=src.broadcast(3, dst.shape[3]), data2=ids.broadcast(2, dst.shape[2]),
                               op=nl.equal, engine=nisa.vector_engine)
        elif name in ('weight', 'weight_transpose'):
            vector = _conv._view(tiles, right).permute((0, 1, 3, 2))
            matrix = src if name == 'weight' else src.permute((0, 1, 3, 2))
            nisa.tensor_tensor(dst=dst, data1=matrix, data2=vector.broadcast(2, dst.shape[2]),
                               op=nl.multiply, engine=nisa.vector_engine)
        else:
            _conv.execute_ops(tiles, (instruction,))


def _apply(cx, matrix, vector, transpose=False):
    rows, width = matrix.shape[::-1] if transpose else matrix.shape
    products = cx.temp(rows, width)
    _issue(cx, 'weight_transpose' if transpose else 'weight', products, matrix, vector)
    result = cx.temp(rows, 1)
    cx.issue('sum_cols', result, products)
    cx.release(products)
    return result


def _inverse(cx, field):
    return emit_recip(cx, field, seed=lambda ctx, arg: ctx.binary('recip_exact', arg), steps=0)


def _dry_inverse(cx, faces, reference, density, water):
    first, second = [cx.binary('sub', reference.cols(start, 2), reference.cols(0, 2)) for start in (2, 4)]
    mass = cx.binary('mul', first.cols(0), second.cols(1))
    cross = cx.binary('mul', first.cols(1), second.cols(0))
    cx.issue('sub', mass, mass, cross)
    _release(cx, first, second, cross)
    cx.issue('abs', mass, mass)
    cx.issue('scale', mass, mass, .5)
    cx.issue('mul', mass, mass, density)
    cx.issue('scale', mass, mass, 1 / 3)
    dry = cx.binary('fill', water, 0.)
    for indices in faces.T:
        _conv.scatter_add_static(cx, dry, indices, mass)
    inverse = _inverse(cx, dry)
    _release(cx, mass, dry)
    return inverse


def _minimum(cx, left, right):
    larger = cx.binary('greater', left, right)
    result = cx.select(larger, right, left)
    cx.release(larger)
    return result


def _share(cx, source, target, forward, reverse, available):
    total = _apply(cx, source, forward, True)
    opposite = _apply(cx, target, reverse, True)
    cx.issue('add', total, total, opposite)
    cx.release(opposite)
    limited = cx.binary('greater', total, available)
    safe = cx.select(limited, total, 1.)
    inverse = _inverse(cx, safe)
    cx.issue('mul', inverse, inverse, available)
    share = cx.select(limited, inverse, 1.)
    _release(cx, total, limited, safe, inverse)
    return share


def _exchange(cx, left, right, request, water, capacity):
    positive = cx.binary('ge', request, 0.)
    forward = cx.select(positive, request, 0.)
    reverse = cx.binary('sub', forward, request)
    free = cx.binary('sub', capacity, water)
    supply = _share(cx, left, right, forward, reverse, water)
    space = _share(cx, right, left, forward, reverse, free)
    _release(cx, forward, reverse, free)
    limits = []
    for donor, receiver in ((left, right), (right, left)):
        outgoing = _apply(cx, donor, supply)
        incoming = _apply(cx, receiver, space)
        limits.append(_minimum(cx, outgoing, incoming))
        _release(cx, outgoing, incoming)
    factor = cx.select(positive, *limits)
    _release(cx, *limits, positive, supply, space)
    transfer = cx.binary('mul', request, factor)
    cx.release(factor)
    exchange = _apply(cx, right, transfer, True)
    debit = _apply(cx, left, transfer, True)
    cx.issue('sub', exchange, exchange, debit)
    cx.release(debit)
    raw = cx.binary('add', water, exchange)
    nonnegative = cx.binary('ge', raw, 0.)
    clipped = cx.select(nonnegative, raw, 0.)
    final = _minimum(cx, clipped, capacity)
    _release(cx, raw, nonnegative, clipped)
    return transfer, exchange, final


def emit(cx, faces):
    fields = cx.fields
    water, pairs = fields['water'], fields['pairs']
    inverse = _dry_inverse(cx, faces, fields['reference'], fields['density'], water)
    ids = cx.temp(water.shape[0], 1, nl.int32)
    for index in range(water.shape[0]):
        row = ids.rows(index, 1)
        cx.issue('fill', row, row, index)
    left, right = [cx.temp(pairs.shape[0], water.shape[0]) for _ in range(2)]
    for side, matrix in enumerate((left, right)):
        _issue(cx, 'match', matrix, pairs.cols(side), ids)
    cx.release(ids)
    increment = cx.binary('mul_rows', fields['damage_rate'], fields['dt'])
    step = cx.select(fields['active'], increment, 0.)
    cx.issue('add', step, fields['damage'], step)
    failed = cx.binary('ge', step, 1.)
    intact = cx.binary('lt', step, 1.)
    damage = cx.select(intact, step, 1.)
    connected = cx.select(fields['active'], intact, 0.)
    _release(cx, step, increment, intact)
    mobility = cx.binary('fill', damage, 1.)
    cx.issue('sub', mobility, mobility, damage)
    cx.issue('mul', mobility, mobility, fields['conductance'])
    ratio = cx.binary('mul', water, inverse)
    start, end = _apply(cx, left, ratio), _apply(cx, right, ratio)
    cx.issue('sub', start, start, end)
    cx.issue('mul', start, start, mobility)
    flux = cx.select(connected, start, 0.)
    _release(cx, ratio, start, end, mobility)
    request = cx.binary('mul_rows', flux, fields['dt'])
    transfer, exchange, final = _exchange(cx, left, right, request, water, fields['capacity'])
    _release(cx, left, right, request)
    wet = cx.binary('mul', final, inverse)
    cx.release(inverse)
    moisture = _conv.gather_static(cx, wet, faces[:, 0])
    for indices in faces[:, 1:].T:
        corner = _conv.gather_static(cx, wet, indices)
        cx.issue('add', moisture, moisture, corner)
        cx.release(corner)
    cx.release(wet)
    cx.issue('scale', moisture, moisture, 1 / 3)
    enabled = cx.binary('fill', moisture, 1.)
    fixed = cx.binary('copy', fields['fixed'])
    response = cloth_hygrostrain.emit(cx, faces, fields['reference'], fields['position'], moisture,
                                    fields['alpha_warp'], fields['alpha_weft'], fields['warp'],
                                    fields['weft'], fields['shear'], fixed, enabled)
    _release(cx, fixed, enabled)
    return damage, failed, connected, flux, transfer, exchange, final, moisture, *response


def build(m=None, G=1, *, faces, vertices, seams):
    faces = np.asarray(faces)
    if m is not None:
        key = (__name__, G, vertices, seams, tuple(map(tuple, faces)))
        return m.cache(key, lambda: build(G=G, faces=faces, vertices=vertices, seams=seams))
    cx = _conv.Context(G)
    count, slots = len(faces), max(1, seams)
    names = tuple(name for name in BINDING.reads if name != 'faces')
    sizes = ((count, 6), (vertices, 3), (slots, 2), (count, 1), (vertices, 1), (vertices, 1),
             (slots, 1), (1, 1), *((count, 1),) * 5, *((slots, 1),) * 3, (vertices, 1))
    types = tuple(np.int32 if name in ('pairs', 'active', 'fixed') else np.float32 for name in names)
    for name, size, dtype in zip(names, sizes, types, strict=True):
        cx.fields[name] = cx.temp(*size, nl.int32 if dtype == np.int32 else nl.float32)
    targets = tuple(tile.slot for tile in emit(cx, faces))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)
    cx.instructions['DMA'] = len(names) + len(targets)

    @nki.jit
    def kernel(reference, position, pairs, density, capacity, water, conductance, dt, alpha_warp,
               alpha_weft, warp, weft, shear, damage, damage_rate, active, fixed):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (reference, position, pairs, density, capacity, water, conductance, dt, alpha_warp,
                  alpha_weft, warp, weft, shear, damage, damage_rate, active, fixed)
        for index, arg in enumerate(inputs):
            nisa.dma_copy(dst=tiles[index], src=arg)
        _execute_ops(tiles, ops)
        outputs = tuple(nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm) for index in targets)
        for index, target in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=tiles[target])
        return outputs

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(names)], types, input_names=names)


def cloth_seam_water(reference, position, faces, pairs, density, capacity, water, conductance, dt,
                     alpha_warp, alpha_weft, warp, weft, shear, damage=0., damage_rate=0., active=True,
                     fixed=False, *, G=1):
    """Run the reference contract in float32; pairs may also vary by environment (E,S,2)."""
    reference, position, water = map(np.asarray, (reference, position, water))
    if any(field.dtype != np.float32 for field in (reference, position, water)):
        raise TypeError('expected float32 coordinates and water')
    if water.ndim != 2 or position.shape != (*water.shape, 3):
        raise ValueError('expected nodal water and 3D positions')
    nenv, vertices = water.shape
    faces, pairs = np.asarray(faces), np.asarray(pairs)
    corners = _reference(reference, faces, vertices)
    if pairs.ndim not in (2, 3) or pairs.shape[-1] != 2 or pairs.dtype.kind not in 'iu':
        raise ValueError('expected integer seam pairs')
    if (pairs < 0).any() or (pairs >= vertices).any():
        raise IndexError('seam vertex out of bounds')
    if (pairs[..., 0] == pairs[..., 1]).any():
        raise ValueError('a stitch requires distinct vertices')
    seams, count = pairs.shape[-2], len(faces)
    shape = (nenv, seams)

    def field(value, size):
        result = np.broadcast_to(np.asarray(value, np.float32), size)
        if not np.isfinite(result).all() or (result < 0).any():
            raise ValueError('expected finite nonnegative transport fields')
        return result

    capacity = field(capacity, water.shape)
    density = field(density, (count,))
    if (density <= 0).any() or len(np.unique(faces)) != vertices:
        raise ValueError('expected positive dry mass at every vertex')
    if not ((water >= 0) & (water <= capacity)).all():
        raise ValueError('water outside capacity')
    active, fixed = np.broadcast_to(active, shape), np.broadcast_to(fixed, water.shape)
    if active.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise TypeError('expected boolean masks')
    damage = field(damage, shape)
    if (damage > 1).any():
        raise ValueError('damage must be in [0, 1]')
    data = SimpleNamespace(nenv=nenv, reference=np.broadcast_to(corners, (nenv, count, 6)), position=position,
                           pairs=np.broadcast_to(pairs, (*shape, 2)), density=np.broadcast_to(density, (nenv, count)),
                           capacity=capacity, water=water, conductance=field(conductance, shape), dt=field(dt, (nenv,)),
                           damage=damage, damage_rate=field(damage_rate, shape), active=active, fixed=fixed)
    for name, value in zip(BINDING.reads[9:14], (alpha_warp, alpha_weft, warp, weft, shear), strict=True):
        setattr(data, name, np.broadcast_to(np.asarray(value, np.float32), (nenv, count)))
    if not seams:
        data.pairs = np.zeros((nenv, 1, 2), np.int32)
        for name in ('conductance', 'damage', 'damage_rate', 'active'):
            setattr(data, name, np.zeros((nenv, 1), getattr(data, name).dtype))
    tails = ((seams,),) * 5 + ((vertices,),) * 2 + ((count,), (count, 2)) + ((count, 2, 2),) * 3
    tails += ((count,), (count, 3, 3), (vertices, 3), (vertices, 3), (count,))
    result = ClothSeamWater(*(np.empty((nenv, *tail), bool if name in ('failed', 'connected', 'valid') else np.float32)
                              for name, tail in zip(BINDING.writes, tails, strict=True)))
    if not nenv or not vertices:
        return result
    program = build(G=G, faces=faces, vertices=vertices, seams=seams)
    batch_size = 128 * G
    for batch, args in enumerate(program.batches(data)):
        start = batch * batch_size
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            if target.size:
                part = target[start:start + batch_size]
                part[:] = output.reshape(batch_size, *target.shape[1:])[:len(part)]
    for stiffness in (data.warp, data.weft, data.shear):
        values = stiffness[result.valid]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('expected finite nonnegative stiffness')
    return result
