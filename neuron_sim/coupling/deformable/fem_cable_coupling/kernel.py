"""Fused material-point links and two-sided semi-implicit commit."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.types import Binding, make_data_class


class FemCableCoupling(NamedTuple):
    anchor_position: np.ndarray
    anchor_velocity: np.ndarray
    tension: np.ndarray
    fem_force: np.ndarray
    cable_force: np.ndarray
    fem_reaction: np.ndarray
    cable_reaction: np.ndarray
    fem_position: np.ndarray
    fem_velocity: np.ndarray
    cable_position: np.ndarray
    cable_velocity: np.ndarray


BINDING = Binding('fem_cable_coupling', (
    'rest_length', 'stiffness', 'damping', 'fem_position', 'fem_velocity', 'fem_inv_mass', 'fem_fixed',
    'cable_position', 'cable_velocity', 'cable_inv_mass', 'cable_fixed', 'dt'), FemCableCoupling._fields)
_Data = make_data_class(BINDING.reads + BINDING.writes[:7])


def _interpolate(cx, source, links):
    anchor = cx.temp(len(links), 3)
    term = cx.temp(1, 3)
    for index, corners in enumerate(links):
        row = anchor.rows(index, 1)
        for local, (node, weight) in enumerate(corners):
            cx.issue('scale', term if local else row, source.rows(node, 1), weight)
            if local:
                cx.issue('add', row, row, term)
    cx.release(term)
    return anchor


def _pull(cx, links, endpoints):
    fields = cx.fields
    relative = []
    for name in ('position', 'velocity'):
        anchor = _interpolate(cx, fields['fem_' + name], links)
        fields['anchor_' + name] = anchor
        delta = _conv.gather_static(cx, fields['cable_' + name], endpoints)
        cx.issue('sub', delta, delta, anchor)
        relative.append(delta)
    direction, velocity = relative
    length, valid = _unit_and_length(cx, direction)
    cx.release(valid)
    rate = emit_dot3(cx, velocity, direction)
    cx.release(velocity)
    taut = cx.binary('greater', length, fields['rest_length'])
    cx.issue('sub', length, length, fields['rest_length'])
    cx.issue('mul', length, length, fields['stiffness'])
    cx.issue('mul', rate, rate, fields['damping'])
    cx.issue('add', length, length, rate)
    cx.release(rate)
    unload = cx.binary('le', length, 0.)
    cx.issue('greater', taut, taut, unload)
    tension = cx.select(taut, length, 0.)
    cx.release(length)
    cx.release(taut)
    cx.release(unload)
    fields['tension'] = tension
    for axis in range(3):
        cx.issue('mul', direction.cols(axis), direction.cols(axis), tension)
    return direction


def _advance(cx, side):
    fields = cx.fields
    force, inv_mass, fixed, position, velocity = (
        fields[side + name] for name in ('force', 'inv_mass', 'fixed', 'position', 'velocity'))
    support = cx.binary('le', inv_mass, 0.)
    pinned = cx.binary('ge', fixed, 1.)
    cx.issue('add', support, support, pinned)
    cx.release(pinned)
    reaction = cx.binary('fill', force, 0.)
    active = cx.binary('lt', support, 1.)
    cx.issue('mul_rows', active, active, fields['dt'])
    cx.issue('mask_bits', active, active, 0x7fffffff)
    next_position = cx.binary('copy', position)
    next_velocity = cx.binary('copy', velocity)
    work = cx.temp(*inv_mass.shape)
    for axis in range(3):
        cx.issue('neg', work, force.cols(axis))
        cx.issue('copy_if', reaction.cols(axis), work, support)
        cx.issue('mul', work, force.cols(axis), inv_mass)
        cx.issue('mul_rows', work, work, fields['dt'])
        cx.issue('add', work, velocity.cols(axis), work)
        cx.issue('copy_if', next_velocity.cols(axis), work, active)
        cx.issue('mul_rows', work, work, fields['dt'])
        cx.issue('add', work, position.cols(axis), work)
        cx.issue('copy_if', next_position.cols(axis), work, active)
    for tile in (support, active, work):
        cx.release(tile)
    fields[side + 'reaction'] = reaction
    fields[side + 'position'] = next_position
    fields[side + 'velocity'] = next_velocity


def emit(cx, links, endpoints):
    """Links contain ordered (FEM node, weight) pairs, never frame values."""
    for side in ('fem_', 'cable_'):
        cx.fields[side + 'force'] = cx.binary('fill', cx.fields[side + 'position'], 0.)
    if links:
        pull = _pull(cx, links, endpoints)
        term = cx.temp(1, 3)
        for index, corners in enumerate(links):
            for node, weight in corners:
                cx.issue('scale', term, pull.rows(index, 1), weight)
                total = cx.fields['fem_force'].rows(node, 1)
                cx.issue('add', total, total, term)
        cx.release(term)
        cx.issue('neg', pull, pull)
        _conv.scatter_add_static(cx, cx.fields['cable_force'], endpoints, pull)
        cx.release(pull)
    for side in ('fem_', 'cable_'):
        _advance(cx, side)


def build(tets, owner, weights, cable_node, nfem, ncable, G=1):
    tets, owner, cable_node = map(np.asarray, (tets, owner, cable_node))
    if tets.ndim != 2 or tets.shape[1] != 4 or owner.ndim != 1 or cable_node.shape != owner.shape:
        raise ValueError('expected (tet, 4) topology and two (link,) index arrays')
    for indices, size in ((tets, nfem), (owner, len(tets)), (cable_node, ncable)):
        if indices.dtype.kind not in 'iu' or any(not 0 <= index < size for index in indices.flat):
            raise ValueError('invalid coupling indices')
    weights = np.asarray(weights, np.float32)
    if weights.shape != (len(owner), 4) or any(
        not all(value >= 0 for value in row) or abs(sum(row) - 1) > 8 * np.finfo(np.float32).eps for row in weights
    ):
        raise ValueError('expected nonnegative barycentric weights summing to one')
    links = tuple(tuple(zip(map(int, tets[tet]), map(float, row), strict=True))
                  for tet, row in zip(owner, weights, strict=True))
    cx = _conv.Context(G)
    reads = BINDING.reads if links else BINDING.reads[3:]
    writes = BINDING.writes if links else BINDING.writes[3:]
    for name in reads:
        rows = {'fem': nfem, 'cable': ncable, 'dt': 1}.get(name.split('_')[0], len(owner))
        dtype = nl.int32 if name.endswith('_fixed') else nl.float32
        cx.fields[name] = cx.temp(rows, 3 if name.endswith(('position', 'velocity')) else 1, dtype)
    emit(cx, links, tuple(map(int, cable_node)))
    shapes, ops, dtypes = tuple(cx.shapes), tuple(cx.ops), tuple(cx.dtypes)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(reads) + len(outputs)

    def launch(inputs):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(rest, spring, damping, fem_pos, fem_vel, fem_mass, fem_fixed, pos, vel, mass, fixed, dt):
        return launch((rest, spring, damping, fem_pos, fem_vel, fem_mass, fem_fixed, pos, vel, mass, fixed, dt))

    @nki.jit
    def isolated(fem_pos, fem_vel, fem_mass, fem_fixed, pos, vel, mass, fixed, dt):
        return launch((fem_pos, fem_vel, fem_mass, fem_fixed, pos, vel, mass, fixed, dt))

    types = tuple(np.int32 if name.endswith('_fixed') else np.float32 for name in reads)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel if links else isolated, shapes[:len(reads)], types, reads, writes)


def _parameter(value, shape):
    array = np.broadcast_to(np.asarray(value, np.float32), shape)
    if any(not 0 <= item < np.inf for item in array.flat):
        raise ValueError('expected finite nonnegative parameters')
    return array


def prepare(tets, owner, weights, cable_node, rest_length, stiffness, damping,
            fem_position, fem_velocity, fem_inv_mass, fem_fixed,
            cable_position, cable_velocity, cable_inv_mass, cable_fixed, dt):
    """Pack the reference inputs and allocate logical outputs for either simulator."""
    nenv = len(fem_position)
    shape = (nenv, len(owner))
    inputs = [_parameter(value, shape) for value in (rest_length, stiffness, damping)]
    for position, velocity, mass, fixed in ((fem_position, fem_velocity, fem_inv_mass, fem_fixed),
                                            (cable_position, cable_velocity, cable_inv_mass, cable_fixed)):
        if position.ndim != 3 or position.shape[-1] != 3 or position.shape != velocity.shape or len(position) != nenv:
            raise ValueError('expected matching (env, node, 3) states')
        fixed = np.broadcast_to(fixed, position.shape[:2])
        if position.dtype != np.float32 or velocity.dtype != np.float32 or fixed.dtype != np.bool_:
            raise TypeError('expected float32 states and boolean fixed masks')
        inputs.extend((position, velocity, _parameter(mass, position.shape[:2]), fixed))
    kernel = build(tets, owner, weights, cable_node, fem_position.shape[1], cable_position.shape[1])
    data = _Data(nenv, np.float32, *inputs, _parameter(dt, (nenv, 1)), np.empty((*shape, 3), np.float32),
                 np.empty((*shape, 3), np.float32), np.empty(shape, np.float32),
                 np.empty_like(fem_position), np.empty_like(cable_position),
                 np.empty_like(fem_position), np.empty_like(cable_position))
    return kernel, data


def run(*args, **kwargs):
    kernel, data = prepare(*args, **kwargs)
    result = kernel.simulate(data)
    return FemCableCoupling(*(getattr(result, name) for name in BINDING.writes))
