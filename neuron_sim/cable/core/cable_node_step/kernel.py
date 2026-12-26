"""Semi-implicit integration of independent cable nodes from current loads."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding, make_data_class


class CableNodeStep(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    active: np.ndarray


BINDING = Binding(
    'cable_node_step',
    ('position', 'velocity', 'node_force', 'inv_mass', 'external_acceleration', 'dt', 'node_valid', 'fixed'),
    CableNodeStep._fields,
)
_CableData = make_data_class((*BINDING.reads, 'active'))


def emit(cx):
    """Bind fresh state outputs in cx.fields; input tiles remain caller-owned."""
    position, velocity, force, inv_mass, external, dt, valid, fixed = (cx.fields[name] for name in BINDING.reads)
    free = cx.binary('lt', fixed, 1.)
    magnitude = cx.binary('mask_bits', dt, 0x7fffffff)
    moving = cx.select(magnitude, free, 0.)
    cx.release(magnitude)
    cx.release(free)
    active = cx.temp(*dt.shape, nl.int32)
    cx.issue('fill', active, active, 0)
    cx.issue('copy_if', active, valid, moving)
    cx.release(moving)

    next_velocity = cx.binary('copy', velocity)
    next_position = cx.binary('copy', position)
    work = cx.temp(*dt.shape)
    for axis in range(3):
        cx.issue('mul', work, force.cols(axis), inv_mass)
        cx.issue('add', work, work, external.cols(axis))
        cx.issue('mul', work, work, dt)
        cx.issue('add', work, velocity.cols(axis), work)
        cx.issue('copy_if', next_velocity.cols(axis), work, active)
        cx.issue('mul', work, work, dt)
        cx.issue('add', work, position.cols(axis), work)
        cx.issue('copy_if', next_position.cols(axis), work, active)
    cx.release(work)
    cx.fields.update(position=next_position, velocity=next_velocity, active=active)


def build(nnode=1, G=1):
    """Specialize the node count and batch width, not any frame values."""
    if type(nnode) is not int or nnode < 1:
        raise ValueError('expected a positive node count')
    cx = _conv.Context(G)
    for name in BINDING.reads:
        width = 3 if name in ('position', 'velocity', 'node_force', 'external_acceleration') else 1
        dtype = nl.int32 if name in ('node_valid', 'fixed') else nl.float32
        cx.fields[name] = cx.temp(nnode, width, dtype)
    emit(cx)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(BINDING.reads) + len(outputs)

    @nki.jit
    def kernel(position, velocity, node_force, inv_mass, external_acceleration, dt, node_valid, fixed):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        inputs = (position, velocity, node_force, inv_mass, external_acceleration, dt, node_valid, fixed)
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                        cx.slot_bytes, kernel, shapes[:len(BINDING.reads)], (np.float32,) * 6 + (np.int32,) * 2)


def run(position, velocity, node_force, inv_mass, external_acceleration, dt, node_valid, fixed):
    """Pack float32 inputs and simulate all physical batches."""
    if position.ndim != 3 or position.shape[-1] != 3 or not (position.shape == velocity.shape == node_force.shape):
        raise ValueError('expected matching position, velocity and force shapes (nenv, nnode, 3)')
    if not (position.dtype == velocity.dtype == node_force.dtype == np.float32):
        raise ValueError('expected float32 states and forces')
    shape = position.shape[:2]
    node_valid = np.broadcast_to(node_valid, shape)
    fixed = np.broadcast_to(fixed, shape)
    if node_valid.dtype != np.bool_ or fixed.dtype != np.bool_:
        raise ValueError('expected boolean node validity and fixed masks')
    inv_mass = np.broadcast_to(np.asarray(inv_mass, np.float32), shape)
    external = np.broadcast_to(np.asarray(external_acceleration, np.float32), position.shape)
    dt = np.broadcast_to(np.asarray(dt, np.float32), shape)
    data = _CableData(shape[0], position.dtype, position, velocity, node_force, inv_mass, external, dt,
                      node_valid, fixed, np.empty(shape, bool))
    result = build(shape[1]).simulate(data) if position.size else data
    return CableNodeStep(result.position, result.velocity, result.active)
