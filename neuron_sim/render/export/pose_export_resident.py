"""Standalone G=1 endpoint refresh and render pose publication over resident handles."""

from dataclasses import dataclass
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv, device as _device
from neuron_sim.rigid.core.camlight import kernel as camlight
from neuron_sim.rigid.core.com_pos import kernel as com_pos
from neuron_sim.rigid.core.kinematics import kernel as kinematics
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.render.export.render_pose_export import kernel as publish
from neuron_sim.render.export.render_pose_export import static as exchange
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="pose_export_resident",
    summary="Standalone endpoint refresh and render pose publication over resident handles.",
    reference=(),
    kernel=("build", "BINDING", "emit", "PosePlan"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_WRITES = tuple('pose_' + name for name in exchange.BINDING.writes)
BINDING = Binding('pose_export_resident', (*kinematics.BINDING.reads, 'time', 'pose_reset',
                                           *('pose_' + name for name in exchange.STATE)), _WRITES)


def _ports(count):
    integer = resident.Tensor((), np.int32)
    tag = resident.Tensor((4,), np.int32)
    ports = dict(reset=integer, updated=integer, front=integer, frame=tag, generation=tag,
                 pending_frame=resident.Tensor((len(exchange.SOURCES), 4), np.int32))
    for name, shape in (('time', ()), ('xpos', (count, 3)), ('xmat', (count, 3, 3))):
        ports['buffer_' + name] = resident.Tensor((2, *shape))
        ports['pending_' + name] = ports['render_' + name] = resident.Tensor(shape)
    return ports


def emit(cx, objects, reset_only):
    fields = cx.fields
    reset = fields['reset']
    old = fields['frame']
    if reset_only:
        candidate = old
    else:
        newer = cx.binary('greater', fields['time'], fields['pending_time'])
        initial = cx.binary('lt', old.cols(3), 0)
        advance = cx.binary('ge', cx.binary('add', newer, initial), 1)
        candidate = publish._generation(cx, old, advance)
    frame = publish._retain(cx, candidate, cx.binary('lt', reset, 1))
    generation = publish._generation(cx, fields['generation'], reset)
    for name, value in (('source_frame', frame), ('source_generation', generation)):
        tags = fields[name] = cx.temp(len(exchange.SOURCES), 4, nl.int32)
        cx.issue('fill', tags, tags, 65535)
        cx.issue('fill', tags.cols(3), tags.cols(3), -1)
        cx.issue('copy', tags.rows(0, 1), value)
        for column, _, _ in exchange.source_groups(objects):
            for index in (column, column + 1):
                cx.issue('copy', tags.rows(index, 1), value)
    return publish.emit(cx, objects)


def _publisher(model, objects, ports, reset_only):
    cx = _conv.Context(1)
    reads = ('time', 'reset', *exchange.STATE)
    for name in reads:
        spec = ports[name] if name != 'time' else resident.Tensor(())
        width = 4 if name in ('frame', 'generation', 'pending_frame') else (
            9 if name.endswith('xmat') else 3 if name.endswith('xpos') else 1)
        cx.fields[name] = cx.temp(prod(spec.shape) // width, width, nl.int32 if spec.dtype.kind == 'i' else nl.float32)
    for column, _, _ in exchange.source_groups(objects):
        count = (model.nbody, model.ngeom, model.ncam)[column // 2]
        for name, width in zip(exchange.SOURCES[column:column + 2], (3, 9), strict=True):
            reads += (name,)
            cx.fields[name] = cx.temp(count, width)
    outputs = emit(cx, objects, reset_only)
    writes = exchange.BINDING.writes
    targets = tuple(outputs[name].slot for name in writes)
    sizes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)

    @nki.jit
    def kernel(time, reset, generation, frame, front, buffer_time, buffer_xpos, buffer_xmat,
               pending_frame, pending_time, pending_xpos, pending_xmat, pos0, mat0, pos1=None, mat1=None,
               pos2=None, mat2=None):
        args = (time, reset, generation, frame, front, buffer_time, buffer_xpos, buffer_xmat,
                pending_frame, pending_time, pending_xpos, pending_xmat, pos0, mat0, pos1, mat1, pos2, mat2)
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(sizes)]
        for num in range(len(reads)):
            nisa.dma_copy(dst=tiles[num], src=args[num])
        publish._execute(tiles, ops)
        results = tuple(nl.ndarray(sizes[num], dtypes[num], buffer=nl.shared_hbm) for num in targets)
        for num, target in enumerate(targets):
            nisa.dma_copy(dst=results[num], src=tiles[target])
        return results

    cx.instructions['DMA'] = len(reads) + len(targets)
    inputs = tuple(np.int32 if dtype == nl.int32 else np.float32 for dtype in dtypes[:len(reads)])
    return _conv.Kernel(BINDING.segment, reads, writes, 1, cx.instructions, cx.slot_bytes,
                        kernel, sizes[:len(reads)], inputs)


@dataclass(frozen=True)
class PosePlan:
    objects: tuple
    program: resident.Program
    ports: dict

    def initial_state(self, nenv):
        """Render pose export native int32 digits, low first; -1 is the empty frame."""
        state = {'pose_' + name: np.zeros((nenv, *spec.shape), spec.dtype) for name, spec in self.ports.items()}
        for name in ('pose_frame', 'pose_pending_frame'):
            state[name][...] = (65535, 65535, 65535, -1)
        return state

    def bind(self, data):
        """Bind already resident ports. Never stage or read endpoint values here."""
        return resident.Bound(self.program, data)

    def initialize(self, data):
        """Install fresh publication storage once, before binding either mode."""
        if not isinstance(data, _device.DeviceData) or any('pose_' + name in data.fields for name in self.ports):
            raise ValueError('expected DeviceData without pose storage')
        batches = len(range(0, data.nenv, 128))
        initial = self.initial_state(128)
        tensors = {name: [_device._upload_batch(value, name, None) for _ in range(batches)]
                   for name, value in initial.items()}
        data.fields.update({name: (value.shape[1:], value.dtype) for name, value in initial.items()})
        data.tensors.update(tensors)


def build(model, *, keys=None, reset_only=False):
    """Run after initialization/integration, or with reset_only for just the masked rows.

    The program refreshes the camera poses with ``com_pos``, from the model's body records. Inside the step,
    next to a centre-of-mass pass that reads per-environment body records (``ns.randomize.Options``,
    ``ns.rigid.Options(body_override=...)``), the pose export launches that pass in place of this program's
    ``com_pos`` leaf (``step_pose_export._resident_items``), so cameras that track a centre of mass follow the
    records there.
    """
    objects = exchange.scene_objects(model, keys)
    if not objects:
        raise ValueError('resident pose export requires nonempty object ports')
    return model.cache((__name__, objects, reset_only), lambda: _build(model, objects, reset_only))


def _build(model, objects, reset_only):
    refresh = [kinematics]
    if any(obj.kind == 'cam' for obj in objects):
        refresh.extend((com_pos, camlight))
    inputs, values, steps = {'time': 'time'}, {}, []
    for module in refresh:
        kernel = module.build(model)
        reads = kernel.reads if kernel.input_names is None else kernel.input_names
        writes = kernel.writes if kernel.output_names is None else kernel.output_names
        inputs.update({name: name for name in reads if name not in values})
        targets = {name: name for name in writes}
        values.update(targets)
        steps.append(resident.Stage(kernel.segment, kernel, {name: name for name in reads}, targets))
    base = resident.build(model, resident.Plan(inputs, values, tuple(steps), {}))
    ports = _ports(len(objects))
    kernel = _publisher(model, objects, ports, reset_only)
    sources = {name: 'pose_' + name if name in ports else name for name in kernel.reads}
    targets = {name: 'next_' + name for name in kernel.writes}
    commits = {'pose_' + name: value for name, value in targets.items()}
    specs = dict(base.specs)
    specs.update({sources[name]: ports[name] for name in kernel.reads if name in ports})
    specs.update({value: ports[name] for name, value in targets.items()})
    stage = resident.Stage('publish', kernel, sources, targets, auxiliary=ports)
    leaf = resident._leaf(stage, model, stage.name, sources, targets, specs)
    slots = {**base.slots, **{value: value for value in targets.values()}}
    return PosePlan(objects, resident.Program((*base.steps, leaf), specs, slots, commits), ports)
