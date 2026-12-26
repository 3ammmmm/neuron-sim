"""Collision group, one launch per 128*G environments on the five benchmark layouts.

Geometry uses the formal emitters unchanged. Selection is global, only the
output payload is tiled: sums of 0/1 masks replace serial increments (exact
within SBUF capacity). No pair or candidate port on the fused leaf. If even
one box pair per tile exceeds live capacity, use the formal device partition
at geometry/compact or family boundaries, never truncate a candidate bank.
"""

from functools import partial

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.ops import unit_of
from neuron_sim.runtime import flags, plan
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_compact import kernel as compact
from neuron_sim.runtime import conv as _conv, resident_plan as _resident_plan
from neuron_sim.contact.core.contact_assemble import kernel as assembly
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Binding, DisableBit

OPERATOR = Operator(
    name="fused_collision",
    summary="Collision group in one launch per 128*G environments on the five benchmark layouts.",
    reference=(),
    kernel=("build", "BINDING", "Collision", "sbuf_bytes", "build_resident"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = Binding('fused_collision', assembly.BINDING.reads, assembly.BINDING.writes[5:],
                  calls=('contact_assemble',))


class Collision(assembly.Assembly):
    segment = BINDING.segment
    writes = BINDING.writes


def _compact(cx, layout, params, store):
    fields = cx.fields
    owners = np.empty(layout.ncand, np.int32)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            owners[start:start + width] = pair
    mapping = compact._constant(cx, owners)
    gate = compact._gather(cx, fields['pair_hit'], mapping)
    cx.release(mapping)
    cx.release(fields['pair_hit'])
    margin = compact._constant(cx, params.includemargin)
    dist = fields['cand_dist']
    active = cx.binary('greater', margin, dist)
    cx.issue('mul', active, active, gate)
    cx.release(gate)
    cx.release(margin)
    total = None
    if layout.ncon_max < layout.ncand:
        total = cx.temp(1, 1)
        compact._vector(cx, 'sum', total, active)
    kept = cx.temp(1, 1)
    if layout.ncon_max:
        selected = compact._select_sources(cx, layout, params, dist, active)
        valid = compact._gather(cx, active, selected)
        cx.release(active)
        compact._vector(cx, 'sum', kept, valid)
        for name, width in compact._WIDTH.items():
            dynamic = name in ('dist', 'pos', 'frame', 'cand')
            if name == 'cand':
                source = selected
            elif dynamic:
                source = fields['cand_' + name]
            else:
                source = compact._constant(cx, getattr(params, name))
            for start, count in compact._blocks(layout.ncon_max):
                indices = selected.rows(start, count)
                block = indices if name == 'cand' else compact._gather(cx, source, indices)
                if dynamic:
                    result = cx.temp(count, width, cx.dtypes[source.slot])
                    compact._fill(cx, result, {'cand': -1, 'dist': CONTACT_INACTIVE_DIST}.get(name, 0))
                    mask = valid.rows(start, count)
                    if width > 1:
                        mask = cx.temp(count, width)
                        compact._repeat(cx, valid.rows(start, count), mask)
                    cx.issue('copy_if', result, block, mask)
                    if width > 1:
                        cx.release(mask)
                    if name != 'cand':
                        cx.release(block)
                    block = result
                store('contact_' + name, block, start)
            if source is not selected:
                cx.release(source)
        cx.release(selected)
        cx.release(valid)
    else:
        compact._fill(cx, kept, 0)
        cx.release(active)
    fields['ncon'] = cx.temp(1, 1, nl.int32)
    compact._finish(cx, fields, kept, total)
    for name in BINDING.writes[-3:]:
        store(name, fields[name], 0)


def _leaf(model, group, layout, stages, batch):
    cx = assembly._SplitContext(group)
    dims = {'contact_' + key: (layout.ncon_max, width) for key, width in compact._WIDTH.items()}
    dims.update(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), flags=(1, 1), ncon=(1, 1),
                overflow_count=(1, getattr(model, 'noverflow', max(1, flags.counter_count()))),
                pair_hit=(layout.npair, 1), cand_dist=(layout.ncand, 1), cand_pos=(layout.ncand, 3),
                cand_frame=(layout.ncand, 9))
    writes = tuple(name for name in BINDING.writes if dims[name][0])
    for name in (*BINDING.reads, 'pair_hit', *assembly._CAND):
        cx.fields[name] = cx.temp(*dims[name], nl.int32 if name in compact._INT else nl.float32)
    for name in assembly._CAND:
        compact._fill(cx, cx.fields[name], CONTACT_INACTIVE_DIST if name == 'cand_dist' else 0.)
    assembly._emit(cx, model, stages[:-1], batch)
    for name in assembly._POSE:
        cx.release(cx.fields[name])
    geometry = tuple(cx.ops)
    cx.ops.clear()

    def store(name, tile, start):
        cx.ops.append(('store', tile.ref(), writes.index(name), start))
        cx.release(tile)

    _compact(cx, layout, make_contact_params(model), store)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    output_shapes = tuple((128, group, *dims[name]) for name in writes)
    output_types = tuple(nl.int32 if name in compact._INT else nl.float32 for name in writes)
    cx.instructions['DMA'] += len(BINDING.reads) + sum(op[0] == 'store' for op in ops)

    @nki.jit
    def kernel(position, matrix, status, counters):
        inputs = (position, matrix, status, counters)
        slots = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index in range(4):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        assembly.execute_ops(slots, geometry)
        outputs = [nl.ndarray(output_shapes[index], output_types[index], buffer=nl.shared_hbm)
                   for index in range(len(output_shapes))]
        compact._stream_ops(slots, ops, inputs, outputs)
        return tuple(outputs)

    regions = tuple(unit_of(stage) for stage in stages)
    return assembly.ContactKernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                                  cx.peak, kernel, shapes[:4], (np.float32, np.float32, np.int32, np.int32),
                                  BINDING.reads, writes, regions)


def _run(steps, group, data, launch):
    result = assembly._run(steps, group, data, launch)
    if len(steps) > 1:
        return data.replace(**{name: getattr(result, name) for name in BINDING.writes})
    return result


def _build(model, group):
    def schedule(steps):
        return Collision(partial(_run, steps, group), steps, group)

    if model.opt.disableflags & DisableBit.CONSTRAINT or not plan._collision_possible(model):
        return schedule(())
    layout = make_contact_layout(model)
    if not layout.ncand:
        return schedule(())
    stages = assembly._stages(model)
    batch = next((family.pairs.stop - family.pairs.start for family in layout.families
                  if family.name == 'box_box'), 1)
    while True:
        try:
            return schedule((_leaf(model, group, layout, stages, batch),))
        except _conv.CapacityError:
            if batch == 1:
                break
            batch = (batch + 1) // 2
    steps = assembly._build(model, group, resident=True).steps
    for leaf in steps:
        leaf.sbuf_peak = leaf.live_peak
    return schedule(steps)


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak


def build_resident(m, G=1):
    if G != 1:
        raise ValueError('resident collision requires G=1')
    inputs, values, latest, steps = {}, {}, {}, []
    for index, leaf in enumerate(build(m).steps):
        sources = {name: latest.get(name, name) for name in leaf.input_names}
        inputs.update((name, name) for name in sources if name not in latest)
        targets = {name: f'{name}_{index}' for name in leaf.output_names}
        values.update((value, name) for name, value in targets.items())
        latest.update(targets)
        steps.append(_resident_plan.Stage(f'collision_{index}', leaf, sources, targets))
    outputs = {name: latest[name] for name in BINDING.writes if name in latest}
    return _resident_plan.Plan(inputs, values, tuple(steps), outputs)
