"""Ordered tetrahedral load assembly and semi-implicit nodal integration."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops
from neuron_sim.types import Binding

BINDING = Binding('fem_nodal_step',
                  ('element_force', 'valid', 'external_force', 'inv_mass', 'fixed', 'position', 'velocity', 'dt'),
                  ('internal_force', 'total_force', 'position', 'velocity'))


class FemNodalStep(NamedTuple):
    internal_force: np.ndarray
    total_force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def emit(cx, tets, element_force, valid, external_force, inv_mass, fixed, position, velocity, dt):
    """Borrow the element-force twelve-column tile; return four resident node tiles."""
    internal = cx.temp(*position.shape)
    cx.issue('fill', internal, internal, 0.)
    if len(tets):
        local = cx.temp(len(tets), 12)
        cx.issue('fill', local, local, 0.)
        for col in range(12):
            cx.issue('copy_if', local.cols(col), element_force.cols(col), valid)
        for elem, nodes in enumerate(tets):
            for corner, node in enumerate(nodes):
                target = internal.rows(int(node), 1)
                cx.issue('add', target, target, local.rows(elem, 1).cols(3 * corner, 3))
        cx.release(local)

    total = cx.binary('add', internal, external_force)
    moved = cx.temp(*position.shape)
    speed = cx.temp(*velocity.shape)
    magnitude = cx.binary('mask_bits', dt, 0x7fffffff)
    hold = cx.temp(*dt.shape, nl.int32)
    cx.issue('le', hold, magnitude, 0.)
    cx.release(magnitude)
    cx.issue('copy_if', hold, fixed, fixed)
    for axis in range(3):
        new_v, new_x = speed.cols(axis), moved.cols(axis)
        cx.issue('mul', new_v, inv_mass, total.cols(axis))
        cx.issue('mul', new_v, dt, new_v)
        cx.issue('add', new_v, velocity.cols(axis), new_v)
        cx.issue('mul', new_x, dt, new_v)
        cx.issue('add', new_x, position.cols(axis), new_x)
        cx.issue('copy_if', new_v, velocity.cols(axis), hold)
        cx.issue('copy_if', new_x, position.cols(axis), hold)
    cx.release(hold)
    return internal, total, moved, speed


@dataclass(kw_only=True)
class NodalKernel(Kernel):
    elements: int

    def run(self, element_force, valid, external_force, inv_mass, fixed, position, velocity, dt):
        nenv = len(position)
        nodes = self.shapes[-1][2]
        shape = (nenv, nodes)
        if not position.shape == velocity.shape == external_force.shape == (*shape, 3):
            raise ValueError('expected nodal vectors (env, node, 3)')
        if element_force.shape != (nenv, self.elements, 4, 3):
            raise ValueError('expected element force (env, tet, 4, 3)')
        if any(array.dtype != np.float32 for array in (element_force, external_force, position, velocity)):
            raise TypeError('expected float32 states and forces')
        valid = np.broadcast_to(valid, (nenv, self.elements))
        fixed = np.broadcast_to(fixed, shape)
        if valid.dtype != np.bool_ or fixed.dtype != np.bool_:
            raise TypeError('expected boolean valid and fixed masks')
        data = SimpleNamespace(nenv=nenv, element_force=element_force, valid=valid, external_force=external_force,
                               inv_mass=np.broadcast_to(inv_mass, shape), fixed=fixed, position=position,
                               velocity=velocity, dt=np.broadcast_to(dt, shape))
        result = FemNodalStep(*(np.empty_like(position) for name in self.writes))
        if not position.size:
            return result
        width = 128 * self.G
        for batch, args in enumerate(self.batches(data)):
            for dst, tile in zip(result, self.simulate_batch(*args), strict=True):
                chunk = dst[batch * width:(batch + 1) * width]
                chunk[:] = tile.reshape(width, nodes, 3)[:len(chunk)]
        return result


def build(tets, nnode, G=1):
    """Specialize connectivity, retaining isolated nodes and runtime masks."""
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.dtype.kind not in 'iu':
        raise ValueError('expected integer tetrahedron indices (tet, 4)')
    if np.any(tets < 0) or np.any(tets >= nnode):
        raise IndexError('tetrahedron node index out of bounds')
    cx = Context(G)
    names = BINDING.reads if len(tets) else BINDING.reads[2:]
    inputs = dict.fromkeys(BINDING.reads)
    for name in names:
        rows = len(tets) if name in ('element_force', 'valid') else nnode
        width = {'element_force': 12, 'position': 3, 'velocity': 3, 'external_force': 3}.get(name, 1)
        inputs[name] = cx.temp(rows, width, nl.int32 if name in ('fixed', 'valid') else nl.float32)
    outputs = tuple(tile.slot for tile in emit(cx, tets, **inputs))
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    count = len(names)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(arg0, arg1, arg2, arg3, arg4, arg5, arg6=None, arg7=None):
        args = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7)
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        execute_ops(slots, ops)
        results = []
        for slot in outputs:
            dest = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=dest, src=slots[slot])
            results.append(dest)
        return tuple(results)

    types = tuple(np.int32 if name in ('fixed', 'valid') else np.float32 for name in names)
    return NodalKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:count], types, names, elements=len(tets))


def fem_nodal_step(tets, element_force, valid, external_force, inv_mass, fixed, position, velocity, dt, *, G=1):
    return build(tets, position.shape[1], G).run(element_force, valid, external_force, inv_mass, fixed,
                                                 position, velocity, dt)
