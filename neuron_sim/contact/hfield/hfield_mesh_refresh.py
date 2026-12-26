"""Refresh a prism-sized heightfield/mesh pair interval from current world poses."""

from dataclasses import replace

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.contact.convex_ccd.convex.kernel import execute_ops
from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield import hfield_mesh_prism_source as _hfield_mesh_prism_source
from neuron_sim.contact.hfield.hfield_convex_route import kernel as _hfield_convex_route
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import GeomType

OPERATOR = Operator(
    name="hfield_mesh_refresh",
    summary="Refresh the prism-sized candidate interval of one height-field mesh pair from world poses.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, layout, pair, terrain, hull, poses, tables):
    """Plan scratch in the caller's Context; return a resident slots -> void loop emitter."""
    rows, cols = terrain.hfield_data.shape
    width = 2 * (rows - 1) * (cols - 1)
    records = [cx.temp(width, cols) for cols in (1, 1, 3, 3)]
    source = cx.temp(1, 1, nl.int32)
    begin = len(cx.ops)
    before = cx.instructions.copy()
    valid, origin, distance, position, frame = _hfield_mesh_prism_source.emit(cx, terrain, hull, *poses, source)
    query_ops = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    for engine in before:
        cx.instructions[engine] += (width - 1) * (cx.instructions[engine] - before[engine])
    cx.instructions['Vector'] += 1 + 5 * width
    for tile in (valid, origin, distance, position, frame, source):
        cx.release(tile)
    _hfield_convex_route.emit(cx, layout, pair, records, *tables)
    store_ops = tuple(cx.ops[begin:])
    del cx.ops[begin:]
    record_ids = tuple(tile.slot for tile in records)
    result_refs = (valid.ref(), distance.ref(), position.ref(), frame.cols(0, 3).ref())
    source_id = source.slot
    for tile in records:
        cx.release(tile)

    def refresh(slots):
        nisa.memset(dst=slots[source_id], value=0, engine=nisa.vector_engine)

        def visit(prism):
            execute_ops(slots, query_ops)
            for index, dest in enumerate(record_ids):
                target = slots[dest][:, :, nl.ds(prism, 1), :]
                value = _conv._view(slots, result_refs[index]).reshape(target.shape)
                nisa.tensor_copy(dst=target, src=value, engine=nisa.vector_engine)
            nisa.tensor_scalar(dst=slots[source_id], data=slots[source_id], op0=nl.add, operand0=1,
                               engine=nisa.vector_engine)

        nl.fori_loop(0, width, visit, unroll=False)
        execute_ops(slots, store_ops)

    return refresh


def _build(group, layout, pair, terrain, hull):
    cx = _conv.Context(group)
    poses = [cx.temp(3, cols) for cols in (1, 3, 1, 3)]
    tables = [cx.temp(layout.ncand, cols) for cols in (1, 3, 9)]
    refresh = emit(cx, layout, pair, terrain, hull, poses, tables)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    table_ids = tuple(tile.slot for tile in tables)

    @nki.jit
    def kernel(hpos, hmat, mpos, mmat, cand_dist, cand_pos, cand_frame):
        slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, field in enumerate((hpos, hmat, mpos, mmat, cand_dist, cand_pos, cand_frame)):
            nisa.dma_copy(dst=slots[index], src=field)
        refresh(slots)
        outputs = []
        for index in table_ids:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            outputs.append(out)
        return tuple(outputs)

    cx.instructions['DMA'] += 10
    fields = ('cand_dist', 'cand_pos', 'cand_frame')
    return _conv.Kernel('hfield_mesh_refresh', ('hpos', 'hmat', 'mpos', 'mmat', *fields), fields,
                        group, cx.instructions, cx.peak, kernel, shapes[:7])


def build(m, G=1, layout=None, pair=0):
    """Use a caller's prism layout, or a standalone prism interval for a single pair."""
    standalone = layout is None
    layout = make_contact_layout(m) if standalone else layout
    if not 0 <= pair < layout.npair:
        raise ValueError('invalid pair index')
    ground, mesh = layout.pair_geom[pair]
    if tuple(m.geom_type[[ground, mesh]]) != (GeomType.HFIELD, GeomType.MESH):
        raise ValueError('expected a heightfield/mesh pair')
    tables = make_convex(m)
    terrain = tables.hfields[m.geom_dataid[ground]]
    hull_id = tables.geom_convex[mesh]
    if hull_id < 0:
        raise ValueError('expected a convex mesh asset')
    rows, cols = terrain.hfield_data.shape
    width = 2 * (rows - 1) * (cols - 1)
    key = (*sorted((ground, mesh)), layout.pair_dim[pair])
    if standalone and layout.npair == 1:
        layout = replace(layout, candidates={key: ((pair, 0, width),)}, ncand=width)
    start, reserved = next((start, size) for owner, start, size in layout.candidates[key] if owner == pair)
    if reserved != width:
        raise ValueError('pair must reserve exactly one candidate slot per terrain prism')
    return m.cache((__name__, G, pair, int(ground), int(mesh), start, layout.ncand),
                   lambda: _build(G, layout, pair, terrain, tables.hulls[hull_id]))
