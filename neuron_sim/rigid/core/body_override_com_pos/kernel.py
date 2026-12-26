"""Current-frame mass properties from the committed per-environment record."""

from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import launcher
from neuron_sim.runtime import conv
from neuron_sim.rigid.core.com_pos import kernel as com_pos
from neuron_sim.primitives.vector_math.kernel import emit_dot3, emit_mat_mat, emit_mat_vec
from neuron_sim.primitives.prim_recip import emit_recip_or
from neuron_sim.rigid.core.body_override_com_pos.static import BINDING, OVERRIDES
from neuron_sim.rigid.core.com_pos.static import leaves
from neuron_sim.types import EnableBit


def _centers(cx, model, position, mass, com):
    moment = cx.temp(model.nbody, 4)
    for axis in range(3):
        cx.issue('mul', moment.cols(axis), position.cols(axis), mass)
    cx.issue('copy', moment.cols(3), mass)
    total = cx.binary('fill', moment, 0.)
    for ids in conv.for_levels_up(model):
        children = conv.gather_static(cx, total, ids)
        own = conv.gather_static(cx, moment, ids)
        cx.issue('add', children, own, children)
        cx.release(own)
        conv.scatter_static(cx, total, ids, children)
        if ids[0] != 0:
            conv.scatter_add_static(cx, total, model.body_parentid[ids], children)
        cx.release(children)
    cx.release(moment)
    valid = cx.binary('ge', total.cols(3), 1e-15)
    inverse = emit_recip_or(cx, total.cols(3), valid, 0.)
    cx.issue('copy', com, position)
    for axis in range(3):
        average = cx.binary('mul', total.cols(axis), inverse)
        cx.issue('copy_if', com.cols(axis), average, valid)
        cx.release(average)
    for body in leaves(model):
        cx.issue('copy', com.rows(int(body), 1), position.rows(int(body), 1))
    for tile in (valid, inverse, total):
        cx.release(tile)


def _inertias(cx, rotation, central, delta, mass, dst):
    rotated = emit_mat_mat(cx, rotation, central)
    squares = cx.binary('mul', delta, delta)
    for index, (row, col) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        value = emit_dot3(cx, rotated.cols(3 * row, 3), rotation.cols(3 * col, 3))
        if row == col:
            shift = cx.binary('add', squares.cols((row + 1) % 3), squares.cols((row + 2) % 3))
        else:
            shift = cx.binary('mul', delta.cols(row), delta.cols(col))
        cx.issue('mul', shift, shift, mass)
        cx.issue('add' if row == col else 'sub', dst.cols(index), value, shift)
        cx.release(shift)
        cx.release(value)
    cx.release(squares)
    cx.release(rotated)
    for axis in range(3):
        cx.issue('mul', dst.cols(6 + axis), delta.cols(axis), mass)
    cx.issue('copy', dst.cols(9), mass)
    cx.issue('fill', dst.rows(0, 1), dst.rows(0, 1), 0.)


def emit(cx, model, constants=()):
    if model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError('body_override_com_pos: enableflags SLEEP')
    fields = cx.fields
    rotation, com = fields['xmat'], fields['subtree_com']
    mass, ipos, central = (fields[name] for name in OVERRIDES)
    position = emit_mat_vec(cx, rotation, ipos)
    cx.issue('add', position, fields['xpos'], position)
    if 'xipos' in fields:
        # The record centre of mass in world axes, before it is shifted to the root centre of mass below.
        cx.issue('copy', fields['xipos'], position)
    _centers(cx, model, position, mass, com)
    root = conv.gather_static(cx, com, model.body_rootid)
    cx.issue('sub', position, position, root)
    cx.release(root)
    _inertias(cx, rotation, central, position, mass, fields['cinert'])
    cx.release(position)
    if model.nv:
        com_pos._axes(cx, model, com, fields['cdof'])


def _build(model, group):
    cx = conv.Context(group)
    bodies, joints = model.nbody, model.njnt
    tails = ((bodies, 3), (bodies, 3, 3), (joints, 3), (joints, 3), (bodies,), (bodies, 3), (bodies, 3, 3))
    names = tuple(name for name in BINDING.reads if name not in ('xipos', 'ximat'))
    inputs = tuple(name for name, tail in zip(names, tails, strict=True) if tail[0])
    shapes = tuple((128, group, *tail) for tail in tails if tail[0])
    for name, shape in zip(inputs, shapes, strict=True):
        cx.fields[name] = cx.temp(shape[2], prod(shape[3:]))
    outputs = tuple(name for name in BINDING.writes if model.nv or name != 'cdof')
    sizes = {'subtree_com': (bodies, 3), 'cinert': (bodies, 10), 'cdof': (model.nv, 6), 'xipos': (bodies, 3)}
    for name in outputs:
        cx.fields[name] = cx.temp(*sizes[name])
    destinations = tuple(cx.fields[name].slot for name in outputs)
    emit(cx, model)
    slotsizes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)
    if cx.slot_bytes > conv.CAPACITY:
        raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5=None, arg6=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6)
        slots = [nl.ndarray(size, dtype=nl.float32, buffer=nl.sbuf) for size in slotsizes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=slots[index], src=args[index].reshape(slotsizes[index]))
        conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            output = nl.ndarray(slotsizes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                       cx.slot_bytes, kernel, shapes, input_names=inputs, output_names=outputs)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak


def run_segment(m, d, overrides=None):
    """Bind external record ports without extending Data or copying its arrays."""
    if overrides is None:
        return launcher.run_segment(m, d, 'com_pos', device='sim')
    ports = {name: getattr(d, name) for name in (*build(m).input_names, *BINDING.writes) if name not in OVERRIDES}
    for name, tail in zip(OVERRIDES, ((), (3,), (3, 3)), strict=True):
        array = overrides[name]
        if array.shape != (d.nenv, m.nbody, *tail) or array.dtype != d.dtype:
            raise ValueError(f'invalid per-environment {name} layout or dtype')
        ports[name] = array
    frame = SimpleNamespace(nenv=d.nenv, dtype=d.dtype, replace=d.replace, **ports)
    return launcher.run_segment(m, frame, BINDING.segment, device='sim')
