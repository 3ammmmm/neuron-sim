"""Post-commit G=1 view plans. Launchers return fresh, independently owned HBM handles."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.io.state.batch_view_step import kernel as views
from neuron_sim.io.state.batch_view_step.static import BINDING

OPERATOR = Operator(
    name="batch_views_resident",
    summary="Resident view plans that publish, snapshot and gather batch views in device memory.",
    reference=(),
    kernel=("build", "Publication", "Snapshot", "ViewPlan"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _pack(layout, width, count):
    names = tuple(name for name in BINDING.reads if prod(layout[name]))
    positions = views._columns(layout, views._REAL)[0] | views._columns(layout, views._IDS)[0]
    spans = tuple((name in views._IDS, positions[name], prod(layout[name])) for name in names)
    shapes = tuple((128, size) for _, _, size in spans)
    types = tuple(np.int32 if integer else np.float32 for integer, _, _ in spans)
    context = _conv.Context(1)
    context.temp(1, width)
    context.temp(1, count, nl.int32)
    context.instructions['DMA'] = len(names) + 2
    contacts = bool(layout['contact_cand'][0])
    context.instructions['Vector'] = int(not contacts)

    @nki.jit
    def kernel(time, second, third, fourth, fifth=None, sixth=None, seventh=None, eighth=None,
               ninth=None, tenth=None, eleventh=None, twelfth=None):
        sources = (time, second, third, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth)
        values = nl.ndarray((128, width), nl.float32, buffer=nl.sbuf)
        ids = nl.ndarray((128, count), nl.int32, buffer=nl.sbuf)
        if not contacts:
            nisa.memset(dst=ids, value=-1)
        for index in range(len(spans)):
            integer, start, size = spans[index]
            target = ids if integer else values
            nisa.dma_copy(dst=target[:, start:start + size], src=sources[index])
        packed = nl.ndarray((128, width), nl.float32, buffer=nl.shared_hbm)
        identity = nl.ndarray((128, count), nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=packed, src=values)
        nisa.dma_copy(dst=identity, src=ids)
        return packed, identity

    return _conv.Kernel('view_pack', BINDING.reads, (), 1, context.instructions, context.slot_bytes,
                        kernel, shapes, types, names, ('values', 'ids'))


def _publication(model, slots):
    layout = views._layout(model, slots)
    publish = views.build(model, slots=slots)
    width, columns, count = (shape[-1] for shape in publish.shapes[:3])
    pack = _pack(layout, width, count)
    real = resident.Tensor((width,))
    header = resident.Tensor((columns,), np.int32)
    identity = resident.Tensor((count,), np.int32)
    external = {name: name for name in pack.input_names}
    history = dict(previous=real, history=header, tags=resident.Tensor((9,), np.int32),
                   versions=resident.Tensor((len(BINDING.reads), 8), np.int32))
    ports = dict(values=real, ids=identity)
    stages = (
        resident.Stage('pack', pack, external, dict(values='candidate', ids='identity'), auxiliary=ports),
        resident.Stage('publish', publish,
                       dict(values='candidate', history='history', ids='identity', tags='tags',
                            versions='versions', previous='previous'),
                       dict(values='view_values', metadata='view_header'),
                       auxiliary=dict(ports, metadata=header, **history)),
    )
    values = dict(candidate=real, identity=identity, view_values=real, view_header=header)
    specs = {name: resident._spec(model, spec) for name, spec in (external | history | values).items()}
    steps = tuple(resident._leaf(stage, model, stage.name, stage.inputs, stage.outputs, specs) for stage in stages)
    return resident.Program(steps, specs, {name: name for name in values},
                            dict(previous='view_values', history='view_header'))


def _copy(widths, left, right):
    """Copy one batch or concatenate two contiguous subtrees without host staging."""
    lengths = (left, right) if right else (left,)
    shapes = tuple((128 * length, width) for length in lengths for width in widths)
    context = _conv.Context(1)
    for width, dtype in zip(widths, (nl.float32, nl.int32), strict=True):
        context.temp(1, width, dtype)
    context.instructions['DMA'] = 4 * (left + right)

    @nki.jit
    def kernel(first, second, third=None, fourth=None):
        sources = (first, second, third, fourth)
        outputs = []
        for port in range(2):
            dtype = sources[port].dtype
            tile = nl.ndarray((128, widths[port]), dtype, buffer=nl.sbuf)
            result = nl.ndarray((128 * (left + right), widths[port]), dtype, buffer=nl.shared_hbm)
            for part in range(len(lengths)):
                for batch in range(lengths[part]):
                    start = 128 * batch
                    dest = start + 128 * left * part
                    nisa.dma_copy(dst=tile, src=sources[2 * part + port][start:start + 128, :])
                    nisa.dma_copy(dst=result[dest:dest + 128, :], src=tile)
            outputs.append(result)
        return tuple(outputs)

    names = ('left_values', 'left_header', 'right_values', 'right_header')[:len(shapes)]
    return _conv.Kernel('view_snapshot', BINDING.reads, (), 1, context.instructions, context.slot_bytes,
                        kernel, shapes, (np.float32, np.int32) * len(lengths), names, ('values', 'header'))


def _distinct(handles):
    refs = [getattr(handle, 'tensor_ref', handle) for handle in handles]
    if any(ref is None for ref in refs) or len({id(ref) for ref in refs}) != len(refs):
        raise ValueError('missing or aliased resident view storage')


@dataclass(frozen=True, eq=False)
class Publication:
    plan: 'ViewPlan'
    batches: tuple


@dataclass(frozen=True, eq=False)
class Snapshot:
    plan: 'ViewPlan'
    values: object
    header: object


@dataclass(frozen=True, eq=False)
class ViewPlan:
    model: object
    nenv: int
    slots: int
    publication: resident.Program
    copies: tuple
    gather: _conv.Kernel

    @property
    def batches(self):
        return (self.nenv + 127) // 128

    def publish(self, fields, previous, launch):
        """Bind refreshed field batches plus actual commit tags and per-field versions."""
        if not isinstance(previous, Publication) or previous.plan is not self:
            raise ValueError('foreign publication')
        program = self.publication
        names = program.specs.keys() - program.slots.keys() - {'previous', 'history'}
        if len(previous.batches) != self.batches or any(len(fields[name]) != self.batches for name in names):
            raise ValueError('wrong publication batch count')
        rows = [dict({name: fields[name][batch] for name in names}, previous=old, history=header)
                for batch, (old, header) in enumerate(previous.batches)]
        _distinct(value for row in rows for value in row.values())
        for step in program.steps:
            for row in rows:
                args = (row[step.inputs[name]] for name in step.kernel.input_names)
                outputs = launch(step.kernel, *args)
                for port, handle in zip(step.kernel.output_names, outputs, strict=True):
                    row[step.outputs[port]] = handle
            _distinct(value for row in rows for value in row.values())
        pairs = tuple((row[program.commits['previous']], row[program.commits['history']]) for row in rows)
        return Publication(self, pairs)

    def snapshot(self, committed, launch):
        """Freeze only the last completed publication, never the candidate fields."""
        if not isinstance(committed, Publication) or committed.plan is not self:
            raise ValueError('foreign publication')
        if len(committed.batches) != self.batches:
            raise ValueError('wrong snapshot batch count')
        nodes = list(committed.batches)
        _distinct(handle for pair in nodes for handle in pair)
        for kernel, sources in self.copies:
            outputs = launch(kernel, *(handle for index in sources for handle in nodes[index]))
            nodes.append(outputs)
            _distinct(handle for pair in nodes for handle in pair)
        return Snapshot(self, *nodes[-1])

    def read(self, snapshot, launch, *, env_ids=None, joint_ids=None, body_ids=None, slot_ids=None):
        """Launch with two resident handles and two dynamic request ports. Return untrimmed HBM pairs."""
        if not isinstance(snapshot, Snapshot) or snapshot.plan is not self:
            raise ValueError('foreign snapshot')
        sources = snapshot.values, snapshot.header
        _distinct(sources)
        rows = views._indices(env_ids, self.nenv)
        axes = (views._indices(joint_ids, self.model.njnt), views._indices(body_ids, self.model.nbody),
                views._indices(slot_ids, self.slots))
        count = max(1, *map(len, axes))
        objects = np.full((count, 3), -1, np.int32)
        for axis, ids in enumerate(axes):
            objects[:len(ids), axis] = ids
        results = []
        for start in range(0, len(rows) * count, 128):
            indices = np.arange(start, start + 128)
            indices[indices >= len(rows) * count] = 0
            requests = objects[indices % count].reshape(self.gather.shapes[2])
            addresses = rows[indices // count].astype(np.uint32).reshape(self.gather.shapes[3])
            results.append(launch(self.gather, *sources, requests, addresses))
        _distinct((*sources, *(handle for pair in results for handle in pair)))
        return tuple(results)


def build(model, G=1, *, nenv):
    """Specialize only for layout and logical size, never for an event or a selection."""
    if G != 1 or isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)) or not 0 < nenv <= 2**31:
        raise ValueError('expected G=1 and a positive int32-addressable environment count')
    return model.cache((__name__, int(nenv)), lambda: _build(model, int(nenv)))


def _build(model, nenv):
    slots = make_contact_layout(model).ncon_max
    batches = (nenv + 127) // 128
    publication = model.cache((__name__, 'publication'), lambda: _publication(model, slots))
    gather = views.build(model, slots=slots, batches=batches)
    widths = tuple(shape[1] for shape in gather.shapes[:2])
    copies = []

    def join(start, length):
        if length == 1 and batches > 1:
            return start
        left = (length + 1) // 2
        right = length - left
        sources = (join(start, left), join(start + left, right)) if right else (start,)
        kernel = model.cache((__name__, 'copy', left, right), lambda: _copy(widths, left, right))
        copies.append((kernel, sources))
        return batches + len(copies) - 1

    join(0, batches)
    return ViewPlan(model, nenv, slots, publication, tuple(copies), gather)
