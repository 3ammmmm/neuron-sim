"""One capillary transport step on a static cloth graph, with dynamic donors."""

from collections import namedtuple
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.conv import Context, Kernel, execute_ops, gather_static
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding

BINDING = Binding(
    'cloth_moisture_enthalpy',
    ('water_mass', 'temperature', 'dry_mass', 'dry_heat_capacity', 'water_specific_heat',
     'conductance', 'dt', 'active'),
    ('edge_mass', 'edge_enthalpy', 'water_mass', 'wet_mass', 'heat_capacity', 'temperature',
     'water_before', 'water_after', 'heat_before', 'heat_after'),
)
ClothMoistureEnthalpy = namedtuple('ClothMoistureEnthalpy', BINDING.writes)


def _inverse(cx, value):
    return emit_recip(cx, value, seed=lambda ctx, safe: ctx.binary('recip_exact', safe), steps=0)


def _total(cx, nodes):
    result = cx.binary('copy', nodes.rows(0, 1))
    for index in range(1, nodes.shape[0]):
        cx.issue('add', result, result, nodes.rows(index, 1))
    return result


def emit(cx, edges, water, temperature, dry, base, specific, conductance, dt, active):
    """Borrow resident inputs; return ten owned tiles in binding order."""
    first, second = zip(*edges, strict=True)

    def donor(nodes):
        left = gather_static(cx, nodes, first)
        right = gather_static(cx, nodes, second)
        cx.issue('copy_if', right, left, forward)
        cx.release(left)
        return right

    def accumulate(amount, receiving):
        result = cx.binary('fill', water, 0.)
        direct = cx.select(forward, amount, 0.)
        reverse = cx.binary('sub', amount, direct)
        for index, (left, right) in enumerate(edges):
            if receiving:
                left, right = right, left
            for node, values in ((left, direct), (right, reverse)):
                target = result.rows(node, 1)
                cx.issue('add', target, target, values.rows(index, 1))
        cx.release(direct)
        cx.release(reverse)
        return result

    ratio = _inverse(cx, dry)
    cx.issue('mul', ratio, water, ratio)
    delta = gather_static(cx, ratio, first)
    other = gather_static(cx, ratio, second)
    cx.release(ratio)
    cx.issue('sub', delta, delta, other)
    cx.release(other)
    mass = cx.select(active, conductance, 0.)
    cx.issue('mul_rows', mass, mass, dt)
    cx.issue('mul', mass, mass, delta)
    cx.release(delta)
    forward = cx.binary('ge', mass, 0.)
    magnitude = cx.binary('abs', mass)
    demand = accumulate(magnitude, False)
    cx.release(magnitude)
    limited = cx.binary('greater', demand, water)
    outgoing = cx.select(limited, water, demand)
    safe = cx.select(limited, demand, 1.)
    scale = _inverse(cx, safe)
    cx.release(safe)
    cx.issue('mul', scale, scale, outgoing)
    fraction = cx.select(limited, scale, 1.)
    cx.release(scale)
    cx.release(limited)
    cx.release(demand)
    retained = cx.binary('sub', water, outgoing)
    cx.release(outgoing)
    factor = donor(fraction)
    cx.release(fraction)
    cx.issue('mul', mass, mass, factor)
    cx.release(factor)

    magnitude = cx.binary('abs', mass)
    incoming = accumulate(magnitude, True)
    carried = cx.binary('mul_rows', magnitude, specific)
    cx.release(magnitude)
    source = donor(temperature)
    cx.issue('mul', carried, carried, source)
    cx.release(source)
    incoming_heat = accumulate(carried, True)
    enthalpy = cx.binary('neg', carried)
    cx.issue('copy_if', enthalpy, carried, forward)
    cx.release(carried)
    cx.release(forward)

    def capacity(amount):
        result = cx.binary('mul_rows', amount, specific)
        cx.issue('add', result, base, result)
        return result

    updated = cx.binary('add', retained, incoming)
    wet = cx.binary('add', dry, updated)
    final = capacity(updated)
    heat = capacity(retained)
    cx.release(retained)
    cx.issue('mul', heat, heat, temperature)
    cx.issue('add', heat, heat, incoming_heat)
    cx.release(incoming_heat)
    unchanged = cx.binary('le', incoming, 0.)
    cx.release(incoming)
    safe = cx.binary('copy', final)
    one = cx.binary('fill', final, 1.)
    cx.issue('copy_if', safe, one, unchanged)
    cx.release(one)
    mixed = _inverse(cx, safe)
    cx.release(safe)
    cx.issue('mul', mixed, heat, mixed)
    cx.release(heat)
    cx.issue('copy_if', mixed, temperature, unchanged)
    cx.release(unchanged)
    initial = capacity(water)
    cx.issue('mul', initial, initial, temperature)
    after = cx.binary('mul', final, mixed)
    totals = tuple(_total(cx, values) for values in (water, updated, initial, after))
    cx.release(initial)
    cx.release(after)
    return mass, enthalpy, updated, wet, final, mixed, *totals


def build(m=None, G=1, *, edges, nnode):
    """Specialize only connectivity and sizes. Empty graphs use one inert self-edge."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or edges.dtype.kind not in 'iu':
        raise ValueError('expected integer edges (edge, 2)')
    if (edges < 0).any() or (edges >= nnode).any():
        raise IndexError('edge vertex out of bounds')
    graph = tuple(map(tuple, edges.tolist())) or ((0, 0),)
    if m is not None:
        return m.cache((__name__, G, nnode, graph), lambda: build(G=G, edges=graph, nnode=nnode))
    cx = Context(G)
    sizes = (nnode,) * 4 + (1, len(graph), 1, len(graph))
    inputs = tuple(cx.temp(size, 1) for size in sizes)
    outputs = tuple(tile.slot for tile in emit(cx, graph, *inputs))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(outputs)

    @nki.jit
    def kernel(water_mass, temperature, dry_mass, dry_heat_capacity, water_specific_heat, conductance, dt, active):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        fields = (water_mass, temperature, dry_mass, dry_heat_capacity, water_specific_heat, conductance, dt, active)
        for index, field in enumerate(fields):
            nisa.dma_copy(dst=slots[index], src=field)
        execute_ops(slots, ops)
        results = []
        for index in outputs:
            result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                  kernel, shapes[:len(inputs)])


def cloth_moisture_enthalpy(
    edges, water_mass, temperature, dry_mass, dry_heat_capacity, water_specific_heat, conductance, dt,
    *, active=True, G=1,
):
    """Batch raw float32 node states; only broadcast and pad on the host."""
    water, temp = np.asarray(water_mass), np.asarray(temperature)
    if water.ndim != 2 or temp.shape != water.shape:
        raise ValueError('expected matching (environment, vertex) states')
    if water.dtype != np.float32 or temp.dtype != np.float32:
        raise TypeError('expected float32 states')
    nenv, nnode = water.shape
    program = build(G=G, edges=edges, nnode=nnode)
    links = (nenv, len(edges))
    mask = np.broadcast_to(active, links)
    if mask.dtype != np.bool_:
        raise TypeError('expected boolean edge mask')

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, np.float32), shape)

    dry = field(dry_mass, water.shape)
    base = field(dry_heat_capacity, water.shape)
    specific = field(water_specific_heat, (nenv,))
    step = field(dt, (nenv,))
    rate = field(conductance, links)
    if not all(np.isfinite(value).all() for value in (water, temp, dry, base, specific, step, rate[mask])):
        raise ValueError('expected finite inputs')
    if (dry <= 0).any() or (specific <= 0).any() or any((value < 0).any() for value in (water, base, step, rate[mask])):
        raise ValueError('invalid material or state')
    if not len(edges):
        mask = np.zeros((nenv, 1), bool)
        rate = np.zeros((nenv, 1), np.float32)
    values = (water, temp, dry, base, specific, rate, step, mask)
    data = SimpleNamespace(nenv=nenv, **dict(zip(program.reads, values, strict=True)))
    shapes = (links,) * 2 + (water.shape,) * 4 + ((nenv,),) * 4
    result = ClothMoistureEnthalpy(*(np.empty(shape, np.float32) for shape in shapes))
    for batch, args in enumerate(program.batches(data)):
        start = batch * 128 * G
        for target, output in zip(result, program.simulate_batch(*args), strict=True):
            chunk = target[start:start + 128 * G]
            if chunk.size:
                chunk[:] = output.reshape(128 * G, *target.shape[1:])[:len(chunk)]
    return result
