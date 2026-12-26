"""Three-terminal backward Euler exchange via a junction Schur complement."""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import CAPACITY, CapacityError, Context, Kernel, execute_ops
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

SIDES = ('rigid', 'cloth', 'cable')
STATES = (*SIDES, 'junction')
BINDING = Binding(
    'rigid_cloth_cable_heat',
    (*(name + '_temperature' for name in STATES), 'bindings', 'weights', 'coordinate', 'conductance',
     *(name + '_capacity' for name in STATES), 'dt', 'active', *(name + '_fixed' for name in SIDES)),
    (*(name + '_' + field for name in SIDES for field in ('temperature', 'heat', 'fixed_heat')),
     'junction_temperature', 'junction_heat', 'branch_heat'),
)


class ThermalSide(NamedTuple):
    temperature: np.ndarray
    heat: np.ndarray
    fixed_heat: np.ndarray


class RigidClothCableHeat(NamedTuple):
    rigid: ThermalSide
    cloth: ThermalSide
    cable: ThermalSide
    junction_temperature: np.ndarray
    junction_heat: np.ndarray
    branch_heat: np.ndarray


def _exact(cx, value):
    return cx.binary('recip_exact', value)


def _sum(cx, terms):
    iterator = iter(terms)
    total = next(iterator)
    for term in iterator:
        total = cx.binary('add', total, term)
    return total


def _matvec(cx, columns, vector):
    return _sum(cx, (cx.binary('mul_rows', column, vector.rows(index, 1))
                     for index, column in enumerate(columns)))


def _solve(cx, columns, rhs):
    """Gauss-Jordan by columns; positive principal pivots on connected rows."""
    for index, pivot in enumerate(columns):
        inverse = emit_recip(cx, pivot.rows(index, 1), seed=_exact, steps=0)
        for column in (*columns[index + 1:], *rhs):
            row = column.rows(index, 1)
            scaled = cx.binary('mul', row, inverse)
            product = cx.binary('mul_rows', pivot, scaled)
            cx.issue('sub', column, column, product)
            cx.issue('copy', row, scaled)
            cx.release(product)
            cx.release(scaled)
        cx.release(inverse)
    return rhs


def _basis(cx, indices, factors, connected, nodes):
    """One column per physical node, summing repeated local addresses."""
    addresses = [cx.binary('copy', indices.cols(index)) for index in range(len(factors))]
    basis = []
    for node in range(nodes):
        terms = []
        for address, factor in zip(addresses, factors, strict=True):
            distance = cx.binary('offset', address, -float(node))
            match = cx.binary('lt', cx.binary('abs', distance), .5)
            terms.append(cx.binary('mul', match, factor))
        basis.append(cx.select(connected, _sum(cx, terms), 0.))
    return basis


def _response(cx, basis, inverse, transfer):
    """Return columns of (I + D W R W.T)^-1 D."""
    weighted = [cx.binary('mul_rows', column, inverse.rows(node, 1)) for node, column in enumerate(basis)]
    matrix, diagonal = [], []
    for joint in range(transfer.shape[0]):
        coupling = _sum(cx, (cx.binary('mul_rows', left, right.rows(joint, 1))
                             for left, right in zip(weighted, basis, strict=True)))
        column = cx.binary('mul', transfer, coupling)
        entry = column.rows(joint, 1)
        cx.issue('offset', entry, entry, 1.)
        matrix.append(column)
        source = cx.binary('fill', transfer, 0.)
        cx.issue('copy', source.rows(joint, 1), transfer.rows(joint, 1))
        diagonal.append(source)
    return _solve(cx, matrix, diagonal)


def emit(cx, temperatures, junction, bindings, weights, coordinate, conductance, capacities,
         storage, dt, active, fixed):
    op = cx.binary
    ones = op('fill', junction, 1.)
    zero = op('fill', junction, 0.)
    factors = ((ones,), tuple(weights.cols(index) for index in range(3)), (op('sub', ones, coordinate), coordinate))
    responses, gaps, bases, inverses, transfers = [], [], [], [], []
    for side, start in enumerate((0, 1, 4)):
        strength = cx.select(active.cols(side), conductance.cols(side), 0.)
        transfer = op('mul_rows', strength, dt)
        transfers.append(transfer)
        basis = _basis(cx, bindings.cols(start, len(factors[side])), factors[side], op('greater', transfer, zero),
                       temperatures[side].shape[0])
        bases.append(basis)
        gaps.append(op('sub', junction, _matvec(cx, basis, temperatures[side])))
        safe = cx.select(fixed[side], op('fill', capacities[side], 1.), capacities[side])
        inverse = emit_recip(cx, safe, seed=_exact, steps=0)
        cx.issue('copy_if', inverse, op('fill', inverse, 0.), fixed[side])
        inverses.append(inverse)
        responses.append(_response(cx, basis, inverse, transfer))

    connected = op('greater', _sum(cx, transfers), zero)
    diagonal = cx.select(connected, storage, 1.)
    matrix = []
    for index, columns in enumerate(zip(*responses, strict=True)):
        column = _sum(cx, columns)
        entry = column.rows(index, 1)
        cx.issue('add', entry, entry, diagonal.rows(index, 1))
        matrix.append(column)
    initial = [_matvec(cx, response, gap) for response, gap in zip(responses, gaps, strict=True)]
    delta, = _solve(cx, matrix, [op('scale', _sum(cx, initial), -1.)])
    updated = cx.select(connected, op('add', junction, delta), junction)
    branch = cx.temp(*conductance.shape)
    outputs = []
    for side, state in enumerate(temperatures):
        flow = _matvec(cx, responses[side], op('add', gaps[side], delta))
        cx.issue('copy', branch.cols(side), flow)
        heat = op('fill', state, 0.)
        for node, column in enumerate(bases[side]):
            terms = op('mul', column, flow)
            total = _sum(cx, (terms.rows(index, 1) for index in range(junction.shape[0])))
            destination = heat.rows(node, 1)
            cx.issue('add', destination, destination, total)
        change = op('mul', inverses[side], heat)
        moving = op('greater', op('abs', change), op('fill', change, 0.))
        temperature = cx.select(moving, op('add', state, change), state)
        outputs.extend((temperature, heat, cx.select(fixed[side], op('scale', heat, -1.), 0.)))
    net = op('scale', _sum(cx, (branch.cols(side) for side in range(3))), -1.)
    return *outputs, updated, net, branch


def build(m=None, G=1, *, sizes=(1, 3, 2, 1)):
    rigid, cloth, cable, joints = sizes
    if any(type(size) is not int or size < 1 for size in sizes):
        raise ValueError('expected positive node and junction counts')
    if m is not None:
        return m.cache((__name__, G, tuple(sizes)), lambda: build(G=G, sizes=sizes))
    cx = Context(G)
    states = tuple(cx.temp(size, 1) for size in sizes)
    table = cx.temp(joints, 6, nl.int32), cx.temp(joints, 3), cx.temp(joints, 1), cx.temp(joints, 3)
    capacities = tuple(cx.temp(size, 1) for size in sizes)
    dt, active = cx.temp(1, 1), cx.temp(joints, 3, nl.int32)
    fixed = tuple(cx.temp(size, 1, nl.int32) for size in (rigid, cloth, cable))
    results = emit(cx, states[:3], states[3], *table, capacities[:3], capacities[3], dt, active, fixed)
    outputs = tuple(result.slot for result in results)
    ops, shapes, dtypes = tuple(cx.ops), tuple(cx.shapes), tuple(cx.dtypes)
    if cx.slot_bytes > CAPACITY:
        raise CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {CAPACITY}')
    count = len(BINDING.reads)
    cx.instructions['DMA'] = count + len(outputs)

    @nki.jit
    def kernel(rigid_t, cloth_t, cable_t, joint_t, bindings, weights, coordinate, conductance,
               rigid_c, cloth_c, cable_c, joint_c, step, enabled, rigid_fixed, cloth_fixed, cable_fixed):
        inputs = (rigid_t, cloth_t, cable_t, joint_t, bindings, weights, coordinate, conductance,
                  rigid_c, cloth_c, cable_c, joint_c, step, enabled, rigid_fixed, cloth_fixed, cable_fixed)
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate(inputs):
            nisa.dma_copy(dst=slots[index], src=source)
        execute_ops(slots, ops)
        values = []
        for index in outputs:
            value = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=value, src=slots[index])
            values.append(value)
        return tuple(values)

    host_types = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:count])
    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:count], host_types)


def _pack(kernel, values, nenv):
    data = SimpleNamespace(nenv=nenv)
    for name, value, shape, dtype in zip(kernel.reads, values, kernel.shapes, kernel.dtypes, strict=True):
        array = np.asarray(value)
        if name == 'bindings':
            if array.dtype.kind not in 'iu' or array.shape != shape[2:]:
                raise ValueError('expected integer (junction, 6) bindings')
        elif dtype == np.int32 and array.dtype != np.bool_:
            raise TypeError('expected boolean masks')
        target = (nenv, shape[2]) if shape[3] == 1 else (nenv, *shape[2:])
        setattr(data, name, np.broadcast_to(array, target))
    return data


def _launch(kernel, data, launch):
    batches = [launch(*args) for args in kernel.batches(data)]
    fields = []
    for parts in zip(*batches, strict=True):
        tail = parts[0].shape[2:]
        fields.append(np.concatenate(parts).reshape(-1, *(tail[:1] if tail[1] == 1 else tail))[:data.nenv])
    return RigidClothCableHeat(*(ThermalSide(*fields[start:start + 3]) for start in (0, 3, 6)), *fields[9:])


def rigid_cloth_cable_heat(
    rigid_temperature, cloth_temperature, cable_temperature, junction_temperature,
    bindings, weights, coordinate, conductance, rigid_capacity, cloth_capacity, cable_capacity,
    junction_capacity, dt, *, active=True, rigid_fixed=False, cloth_fixed=False, cable_fixed=False, G=1,
):
    """Broadcast and batch valid float32 array inputs; all physics runs in NKI."""
    states = rigid_temperature, cloth_temperature, cable_temperature, junction_temperature
    nenv = len(junction_temperature)
    if any(state.dtype != np.float32 or state.ndim != 2 or len(state) != nenv for state in states):
        raise TypeError('expected float32 (env, node) temperatures')
    if not nenv or not junction_temperature.shape[1]:
        sides = [ThermalSide(state.copy(), np.zeros_like(state), np.zeros_like(state)) for state in states[:3]]
        return RigidClothCableHeat(*sides, junction_temperature.copy(), np.zeros_like(junction_temperature),
                                   np.zeros((*junction_temperature.shape, 3), np.float32))
    kernel = build(G=G, sizes=tuple(state.shape[1] for state in states))
    values = (*states, bindings, weights, coordinate, conductance, rigid_capacity, cloth_capacity, cable_capacity,
              junction_capacity, dt, active, rigid_fixed, cloth_fixed, cable_fixed)
    return _launch(kernel, _pack(kernel, values, nenv), kernel.simulate_batch)


run = rigid_cloth_cable_heat
