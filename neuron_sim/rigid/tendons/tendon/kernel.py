"""Fixed, straight and wrapped tendon paths on resident tiles."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.rigid.tendons.tendon_chain import kernel as _tendon_chain
from neuron_sim.rigid.tendons import tendon_path_from_pose as _tendon_path_from_pose, tendon_path_store as _tendon_path_store
from neuron_sim.rigid.tendons.tendon_spool import kernel as _tendon_spool
from neuron_sim.rigid.tendons.tendon_wrap import kernel as _tendon_wrap
from neuron_sim.primitives.vector_math.kernel import emit_site_jac
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.rigid.tendons.tendon.static import (
    BINDING,
    KERNEL_WRITES,
    MECHANICS_WRITES,
    PATH_WRITES,
    chain_indices,
    geom_indices,
    indices,
    site_dof_mask,
    spool_indices,
)
from neuron_sim.types import EnableBit


def _paths(model):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('tendon: enableflags SLEEP')
    return indices(model)


def _straight(cx, model, fixed, pairs):
    if not model.ntendon:
        return
    length = cx.fields['ten_length']
    cx.issue('fill', length, length, 0.)
    if model.nv:
        moment = cx.fields['ten_J']
        cx.issue('fill', moment, moment, 0.)
    weights = {}
    for tendon, address, dof, coef in zip(*fixed, strict=True):
        row = length.rows(int(tendon), 1)
        term = cx.binary('scale', cx.fields['qpos'].cols(int(address)), float(coef))
        cx.issue('add', row, row, term)
        cx.release(term)
        key = int(tendon), int(dof)
        weights[key] = np.float32(weights.get(key, 0) + coef)
    for (tendon, dof), weight in weights.items():
        target = moment.rows(tendon, 1).cols(dof)
        cx.issue('fill', target, target, float(weight))

    tendons, starts, ends, divisors = pairs
    if not len(tendons):
        return
    points = cx.fields['site_xpos']
    start = conv.gather_static(cx, points, starts)
    end = conv.gather_static(cx, points, ends)
    delta = cx.binary('sub', end, start)
    unit, distance = emit_normalize3(cx, delta)
    cx.release(delta)
    scales = 1. / divisors
    for pair, weight in enumerate(scales):
        value = distance.rows(pair, 1)
        cx.issue('scale', value, value, float(weight))
    conv.scatter_add_static(cx, length, tendons, distance)
    cx.release(distance)
    if model.nv:
        args = model, cx.fields['cdof'], cx.fields['subtree_com']
        first = emit_site_jac(cx, *args, start, model.site_bodyid[starts])
        last = emit_site_jac(cx, *args, end, model.site_bodyid[ends])
        cx.issue('sub', last, last, first)
        cx.release(first)
        mask = site_dof_mask(model)
        for pair, (tendon, weight) in enumerate(zip(tendons, scales, strict=True)):
            rows = last.rows(pair * model.nv, model.nv)
            projected = cx.binary('mul_rows', rows, unit.rows(pair, 1))
            dots = cx.temp(model.nv, 1)
            cx.issue('sum_cols', dots, projected)
            cx.release(projected)
            cx.issue('scale', dots, dots, float(weight))
            for dof in np.flatnonzero(mask[pair]):
                target = moment.rows(int(tendon), 1).cols(int(dof))
                cx.issue('add', target, target, dots.rows(int(dof), 1))
            cx.release(dots)
        cx.release(last)
    for tile in (unit, end, start):
        cx.release(tile)


def _geometry(cx, model, table, rows, sphere, has_side):
    ids, starts, ends, geoms, sides, _, divisors, direct_mask, mask0, mask1 = (col[rows] for col in table)
    site = cx.fields['site_xpos']
    start, end = (conv.gather_static(cx, site, idx) for idx in (starts, ends))
    center, matrix = (conv.gather_static(cx, cx.fields[name], geoms) for name in ('geom_xpos', 'geom_xmat'))
    side = conv.gather_static(cx, site, sides) if has_side else None
    arc, near, far = _tendon_wrap.emit(cx, start, end, center, matrix, side, model.geom_size[geoms, 0], sphere)
    for tile in (center, matrix, side):
        if tile is not None:
            cx.release(tile)
    direct = cx.binary('lt', arc, 0.)
    wrapped = cx.binary('ge', arc, 0.)
    total = cx.select(wrapped, arc, 0.)
    cx.release(arc)
    first, last, obstacle = model.site_bodyid[starts], model.site_bodyid[ends], model.geom_bodyid[geoms]
    for left, right, body0, body1, dofs, active in ((start, end, first, last, direct_mask, direct),
                                                    (start, near, first, obstacle, mask0, wrapped),
                                                    (far, end, obstacle, last, mask1, wrapped)):
        delta = cx.binary('sub', right, left)
        unit, distance = emit_normalize3(cx, delta)
        cx.release(delta)
        cx.issue('mul', distance, distance, active)
        cx.issue('add', total, total, distance)
        cx.release(distance)
        if model.nv:
            args = model, cx.fields['cdof'], cx.fields['subtree_com']
            jac0 = emit_site_jac(cx, *args, left, body0)
            jac1 = emit_site_jac(cx, *args, right, body1)
            cx.issue('sub', jac1, jac1, jac0)
            cx.release(jac0)
            for row, (tendon, divisor) in enumerate(zip(ids, divisors, strict=True)):
                projected = cx.binary('mul_rows', jac1.rows(row * model.nv, model.nv), unit.rows(row, 1))
                dots = cx.temp(model.nv, 1)
                cx.issue('sum_cols', dots, projected)
                cx.release(projected)
                cx.issue('mul_rows', dots, dots, active.rows(row, 1))
                cx.issue('scale', dots, dots, float(1. / divisor))
                for dof in np.flatnonzero(dofs[row]):
                    target = cx.fields['ten_J'].rows(int(tendon), 1).cols(int(dof))
                    cx.issue('add', target, target, dots.rows(int(dof), 1))
                cx.release(dots)
            cx.release(jac1)
        cx.release(unit)
    for row, divisor in enumerate(divisors):
        value = total.rows(row, 1)
        cx.issue('scale', value, value, float(1. / divisor))
    conv.scatter_add_static(cx, cx.fields['ten_length'], ids, total)
    for tile in (start, end, near, far, direct, wrapped, total):
        cx.release(tile)


def emit(cx, model, constants):
    model = model.cast(np.float32)
    _straight(cx, model, *_paths(model))
    table = geom_indices(model)
    for sphere in (False, True):
        for has_side in (False, True):
            rows = np.flatnonzero((table[5] == sphere) & ((table[4] >= 0) == has_side))
            if len(rows):
                _geometry(cx, model, table, rows, sphere, has_side)
    for chain in chain_indices(model):
        _tendon_chain.emit(cx, model, chain)
    for spool in spool_indices(model):
        _tendon_spool.emit(cx, model, spool)


def _build(model, group):
    fixed, pairs = _paths(model)
    cx = conv.Context(group)
    sizes = {'qpos': (1, model.nq), 'site_xpos': (model.nsite, 3),
             'subtree_com': (model.nbody, 3), 'cdof': (model.nv, 6),
             'ten_length': (model.ntendon, 1), 'ten_J': (model.ntendon, model.nv)}
    spools = spool_indices(model)
    geometry = len(geom_indices(model)[0]) or len(chain_indices(model)) or spools
    sizes.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9))
    sizes['xaxis'] = (model.njnt, 3)
    inputs = (('qpos',) if len(fixed[0]) or spools else ()) + (('site_xpos',) if len(pairs[0]) or geometry else ())
    if geometry:
        inputs += ('geom_xpos', 'geom_xmat')
    if spools:
        inputs += ('xaxis',)
    if (len(pairs[0]) or geometry) and model.nv:
        inputs += ('subtree_com', 'cdof')
    outputs = tuple(name for name in MECHANICS_WRITES if all(sizes[name]))
    for name in inputs + outputs:
        cx.fields[name] = cx.temp(*sizes[name])
    emit(cx, model, ())
    if model.ntendon:
        paths = _tendon_path_from_pose.emit(cx, model.cast(np.float32))
        cx.fields.update(zip(PATH_WRITES, paths, strict=True))
        outputs += PATH_WRITES
    if not outputs:
        outputs = ('_empty',)
        marker = cx.temp(1, 1)
        cx.fields['_empty'] = marker
        cx.issue('fill', marker, marker, 0.)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    host_shapes = {'qpos': (128, group, model.nq), 'geom_xmat': (128, group, model.ngeom, 3, 3)}
    input_shapes = tuple(host_shapes.get(name, shapes[cx.fields[name].slot]) for name in inputs)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    host_shapes.update(ten_length=(128, group, model.ntendon), ten_wrapadr=(128, group, model.ntendon),
                       ten_wrapnum=(128, group, model.ntendon), wrap_obj=(128, group, model.nwrap, 2),
                       wrap_xpos=(128, group, model.nwrap, 6))
    output_shapes = tuple(host_shapes.get(name, shapes[index])
                          for index, name in zip(destinations, outputs, strict=True))
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def tendon_kernel(first=None, second=None, third=None, fourth=None, fifth=None, sixth=None, seventh=None):
        args = (first, second, third, fourth, fifth, sixth, seventh)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) if shape[2] else None
                 for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index].reshape(shapes[index]))
        _tendon_path_store.execute_ops(slots, ops)
        results = []
        for number in range(len(destinations)):
            result = nl.ndarray(output_shapes[number], dtype=dtypes[destinations[number]], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[destinations[number]].reshape(output_shapes[number]))
            results.append(result)
        return tuple(results)

    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    return conv.Kernel(BINDING.segment, BINDING.reads, KERNEL_WRITES, group, cx.instructions, cx.slot_bytes,
                       tendon_kernel, input_shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
