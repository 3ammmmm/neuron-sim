"""Static cloth incidence, support reactions and semi-implicit integration."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding('cloth_node_step', (
    'external_force', 'mass', 'position', 'velocity', 'fixed', 'target_position', 'dt', 'damping',
    'target_velocity', 'triangle_force', 'bending_force',
), ('total_force', 'reaction', 'velocity', 'position'))


class ClothNodeStep(NamedTuple):
    total_force: np.ndarray
    reaction: np.ndarray
    velocity: np.ndarray
    position: np.ndarray


def emit(cx, model):
    """Borrow input fields; return four new resident tiles in binding order."""
    nodes, triangles, hinges = model
    fields = cx.fields
    fixed = fields['fixed']
    total = cx.temp(nodes, 3)
    for axis in range(3):
        cx.issue('mul', total.cols(axis), fields['velocity'].cols(axis), fields['damping'])
    cx.issue('sub', total, fields['external_force'], total)
    for indices, name in ((triangles, 'triangle_force'), (hinges, 'bending_force')):
        if indices.size:
            conv.scatter_add_static(cx, total, indices.ravel().tolist(), fields[name])

    reaction = cx.binary('fill', total, 0.)
    free = cx.binary('lt', fixed, 0.5)
    safe_mass = cx.select(free, fields['mass'], 1.)
    cx.release(free)
    inverse = emit_recip(cx, safe_mass)
    cx.release(safe_mass)
    velocity = cx.temp(nodes, 3)
    position = cx.temp(nodes, 3)
    for axis in range(3):
        force = total.cols(axis)
        speed = velocity.cols(axis)
        point = position.cols(axis)
        cx.issue('neg', speed, force)
        cx.issue('copy_if', reaction.cols(axis), speed, fixed)
        cx.issue('mul', speed, force, inverse)
        cx.issue('mul', speed, speed, fields['dt'])
        cx.issue('add', speed, fields['velocity'].cols(axis), speed)
        cx.issue('mul', point, speed, fields['dt'])
        cx.issue('add', point, fields['position'].cols(axis), point)
        cx.issue('copy_if', speed, fields['target_velocity'].cols(axis), fixed)
        cx.issue('copy_if', point, fields['target_position'].cols(axis), fixed)
    cx.release(inverse)
    return total, reaction, velocity, position


def build(m, G=1):
    """Specialize for (node count, triangle indices, hinge indices)."""
    nodes, triangles, hinges = m
    cx = conv.Context(G)
    for name in BINDING.reads[:-2]:
        cx.fields[name] = cx.temp(nodes, 1 if name in ('fixed', 'mass', 'damping', 'dt') else 3)
    for name, indices, width in (('triangle_force', triangles, 3), ('bending_force', hinges, 4)):
        if indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu':
            raise ValueError(f'expected integer topology (element, {width})')
        if any(not 0 <= int(node) < nodes for node in indices.flat):
            raise IndexError('cloth node index out of bounds')
        if indices.size:
            cx.fields[name] = cx.temp(indices.size, 3)
    reads = tuple(cx.fields)
    count = len(reads)
    outputs = tuple(tile.slot for tile in emit(cx, m))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(external, mass, position, velocity, fixed, target, dt, damping, prescribed, loads=None, bends=None):
        args = (external, mass, position, velocity, fixed, target, dt, damping, prescribed, loads, bends)
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=args[index])
        conv.execute_ops(slots, ops)
        result = [nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm) for index in outputs]
        for index in range(4):
            nisa.dma_copy(dst=result[index], src=slots[outputs[index]])
        return result[0], result[1], result[2], result[3]

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                       kernel, shapes[:count], input_names=reads)


def cloth_node_step(triangles, triangle_force, hinges, bending_force, external_force, mass, position, velocity,
                    fixed, target_position, dt, damping=0., target_velocity=0., *, G=1):
    """Simulate one frame; broadcast scalar fields over environments and nodes."""
    if position.ndim != 3 or position.shape[-1] != 3 or not velocity.shape == external_force.shape == position.shape:
        raise ValueError('expected matching node vectors (env, node, 3)')
    if any(field.dtype != np.float32 for field in (position, velocity, external_force, triangle_force, bending_force)):
        raise TypeError('expected float32 states and forces')
    nenv, nodes, _ = position.shape
    program = build((nodes, triangles, hinges), G)
    for force, indices in ((triangle_force, triangles), (bending_force, hinges)):
        if force.shape != (nenv, *indices.shape, 3):
            raise ValueError('force must match topology and environment count')
    fixed = np.broadcast_to(fixed, (nenv, nodes))
    if fixed.dtype != np.bool_:
        raise TypeError('expected a boolean fixed mask')
    mass, dt, damping = [np.broadcast_to(np.asarray(value, np.float32), fixed.shape) for value in (mass, dt, damping)]
    if not all(value > 0 for value in mass[~fixed]):
        raise ValueError('free nodes require positive mass')
    data = SimpleNamespace(nenv=nenv, triangle_force=triangle_force, bending_force=bending_force,
                           external_force=external_force, mass=mass, position=position, velocity=velocity,
                           fixed=fixed, dt=dt, damping=damping,
                           target_position=np.broadcast_to(target_position, position.shape),
                           target_velocity=np.broadcast_to(target_velocity, position.shape))
    result = ClothNodeStep(*(np.empty_like(position) for name in program.writes))
    if nodes:
        for batch, args in enumerate(program.batches(data)):
            start = batch * 128 * G
            for field, tile in zip(result, program.simulate_batch(*args), strict=True):
                chunk = field[start:start + 128 * G]
                chunk[:] = tile.reshape(128 * G, nodes, 3)[:len(chunk)]
    return result
