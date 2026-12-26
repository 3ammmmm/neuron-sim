"""One fused elastic, damping and bending step on directed cable chains."""

from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.cable.core.cable_axial_step import kernel as cable_axial_step
from neuron_sim.cable.core.cable_bending import kernel as cable_bending
from neuron_sim.types import Binding, make_data_class


class CableFullStep(NamedTuple):
    tension: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


_NODES = ('position', 'velocity', 'inv_mass', 'external_force', 'dt', 'node_valid', 'fixed')
_EDGES = ('rest_length', 'stiffness', 'damping', 'edge_enabled')
_BENDING = ('rest_position', 'bending_stiffness', 'hinge_enabled')
BINDING = Binding('cable_full_step', _NODES + _EDGES + _BENDING, CableFullStep._fields)
_CableData = make_data_class(BINDING.reads + ('tension', 'node_force', 'reaction'))


def _loads(cx, starts, ends, bending=None):
    fields = cx.fields
    enabled = cx.binary('copy', fields['edge_enabled'])
    for indices in (starts, ends):
        valid = _conv.gather_static(cx, fields['node_valid'], indices)
        cx.issue('mul', enabled, enabled, valid)
        cx.release(valid)
    if bending is not None:
        loads = bending(cx, starts, ends, enabled)
        cx.release(enabled)
        cx.issue('add', loads, loads, fields['external_force'])
        return loads
    cx.fields = dict(position=fields['position'], rest_position=fields['rest_position'],
                     stiffness=fields['bending_stiffness'], edge_valid=enabled, hinge_enabled=fields['hinge_enabled'])
    cable_bending.emit(cx, starts, ends)
    cx.release(enabled)
    loads = cx.fields['node_force']
    for name in cable_bending.BINDING.writes:
        if name != 'node_force':
            cx.release(cx.fields[name])
    cx.fields = fields
    cx.issue('add', loads, loads, fields['external_force'])
    return loads


def emit(cx, edges, nnode, *, advance=None, axial=None, node_step=None, bending=None):
    """Assemble at the original pose, then commit the state exactly once. ``bending(cx, starts, ends,
    enabled)``, when given, returns the bending loads in place of cable_bending."""
    fields = cx.fields
    external = fields['external_force']
    if edges:
        fields['external_force'] = _loads(cx, *zip(*edges, strict=True), bending=bending)
    if advance is None:
        cable_axial_step.emit(cx, edges, nnode, axial=axial, node_step=node_step)
    else:
        advance(cx, edges, nnode)
    if edges:
        cx.release(fields['external_force'])
        fields['external_force'] = external
        cx.release(fields.pop('edge_valid'))
    cx.release(fields.pop('active'))

    supported = cx.binary('le', fields['inv_mass'], 0.)
    pinned = cx.binary('copy', fields['fixed'])
    cx.issue('copy_if', supported, pinned, pinned)
    cx.release(pinned)
    cx.issue('mul', supported, supported, fields['node_valid'])
    reaction = cx.binary('fill', fields['node_force'], 0.)
    for axis in range(3):
        opposite = cx.binary('neg', fields['node_force'].cols(axis))
        cx.issue('copy_if', reaction.cols(axis), opposite, supported)
        cx.release(opposite)
    cx.release(supported)
    fields['reaction'] = reaction


def build(edges, nnode, G=1):
    """Specialize only the directed topology, node count and batch width."""
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges of shape (nedge, 2)')
    if nnode < 1 or any(not 0 <= node < nnode for node in edges.flat):
        raise ValueError('node index out of range')
    if any(len(set(indices)) != len(edges) for indices in edges.T):
        raise ValueError('a cable node can have at most one incoming and one outgoing edge')
    pairs = tuple((int(start), int(end)) for start, end in edges)
    inputs = BINDING.reads if pairs else _NODES
    writes = BINDING.writes if pairs else BINDING.writes[1:]
    cx = _conv.Context(G)
    types = []
    for name in inputs:
        width = 3 if name in ('position', 'velocity', 'external_force', 'rest_position') else 1
        mask = name in ('node_valid', 'fixed', 'edge_enabled', 'hinge_enabled')
        types.append(np.int32 if mask else np.float32)
        rows = len(pairs) if name in _EDGES else nnode
        cx.fields[name] = cx.temp(rows, width, nl.int32 if mask else nl.float32)
    emit(cx, pairs, nnode)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in writes)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    def launch(args):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    @nki.jit
    def kernel(position, velocity, inv_mass, external_force, dt, node_valid, fixed, rest_length, stiffness,
               damping, edge_enabled, rest_position, bending_stiffness, hinge_enabled):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed, rest_length, stiffness,
                       damping, edge_enabled, rest_position, bending_stiffness, hinge_enabled))

    @nki.jit
    def isolated(position, velocity, inv_mass, external_force, dt, node_valid, fixed):
        return launch((position, velocity, inv_mass, external_force, dt, node_valid, fixed))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel if pairs else isolated, shapes[:len(inputs)], tuple(types), inputs, writes)


def pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping, rest_position,
         bending_stiffness, external_force, dt, edge_valid=True, node_valid=True, fixed=False, hinge_valid=True):
    axial = cable_axial_step.pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping,
                                  external_force, dt, edge_valid, node_valid, fixed)
    rest = np.broadcast_to(np.asarray(rest_position, np.float32), position.shape)
    bend = np.broadcast_to(np.asarray(bending_stiffness, np.float32), position.shape[:2])
    if any(not 0 <= value < np.inf for value in bend.flat):
        raise ValueError('bending_stiffness must be finite and nonnegative')
    enabled = np.broadcast_to(hinge_valid, position.shape[:2])
    if enabled.dtype != np.bool_:
        raise ValueError('expected boolean hinge mask')
    return _CableData(axial.nenv, axial.dtype, *(getattr(axial, name) for name in cable_axial_step.BINDING.reads),
                      rest, bend, enabled, axial.tension, axial.node_force, np.empty_like(position))


def run(position, velocity, inv_mass, edges, rest_length, stiffness, damping, rest_position,
        bending_stiffness, external_force, dt, edge_valid=True, node_valid=True, fixed=False,
        hinge_valid=True) -> CableFullStep:
    data = pack(position, velocity, inv_mass, edges, rest_length, stiffness, damping, rest_position,
                bending_stiffness, external_force, dt, edge_valid, node_valid, fixed, hinge_valid)
    result = build(edges, position.shape[1]).simulate(data)
    return CableFullStep(*(getattr(result, name) for name in BINDING.writes))
