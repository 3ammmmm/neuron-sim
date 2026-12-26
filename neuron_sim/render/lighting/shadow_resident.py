"""SHADOW device graph. A frame is a set of disjoint, camera-local HBM spans.

With a centre-of-mass pass of the step (randomized or overridden body records), the pose refresh runs that pass
in place of ``com_pos``, reading the body records of the batch (``build(..., com=...)``).
"""

from dataclasses import dataclass, replace
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher, layout
from neuron_sim.render.lighting import step_shadow
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.core.com_pos import kernel as com_pos
from neuron_sim.rigid.core.kinematics import kernel as kinematics
from neuron_sim.render.core.material_lighting import kernel as material_lighting
from neuron_sim.render.lighting.render_light_step import kernel as render_light_step
from neuron_sim.render.lighting.render_shadow_step import kernel as render_shadow_step
from neuron_sim.runtime import resident_plan as resident
from neuron_sim.render.core.lighting_diffuse.kernel import _execute
from neuron_sim.render.lighting.render_light_step.static import LIGHT_FIELDS
from neuron_sim.render.lighting.render_shadow_step.static import DIRECTIONAL, light_ids

OPERATOR = Operator(
    name="shadow_resident",
    summary="Shadow device graph whose frames are disjoint camera-local spans.",
    reference=(),
    kernel=("build", "BINDING", "Span", "FramePlan"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = step_shadow.SHADOW.binding
_POSE = ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir')
_DIAG = ('flags', 'overflow_count')
_IMAGE = ('depth', 'geomid', 'normal')


@dataclass(frozen=True)
class Span:
    camera: int
    start: int
    count: int
    value: str


@dataclass(frozen=True)
class FramePlan:
    """One physical batch. Bind constants once; publish spans only after the last leaf."""

    rows: int
    inputs: tuple
    constants: dict
    steps: tuple[resident.Leaf, ...]
    commits: dict[str, tuple[Span, ...]]

    def __post_init__(self):
        if self.commits.keys() != set(BINDING.writes):
            raise ValueError('incomplete SHADOW commit')
        defined = set(self.inputs) | self.constants.keys()
        for step in self.steps:
            reads, writes = _ports(step.kernel)
            if step.inputs.keys() != set(reads) or step.outputs.keys() != set(writes):
                raise ValueError(f'{step.path}: port mismatch')
            if not defined.issuperset(step.inputs.values()):
                raise ValueError(f'{step.path}: undefined input')
            targets = set(step.outputs.values())
            if len(targets) != len(writes) or targets & defined:
                raise ValueError(f'{step.path}: duplicate value')
            defined.update(targets)
        model = self.steps[0].model
        for field in step_shadow.SHADOW.state:
            cameras, height, width, *_ = layout.field_shapes(field, model)[0]
            ends = [0] * cameras
            for span in self.commits[field.name]:
                if (not 0 <= span.camera < cameras or span.start != ends[span.camera]
                        or not 0 < span.count <= 128 or span.value not in defined):
                    raise ValueError(f'{field.name}: invalid commit span')
                ends[span.camera] += span.count
            if ends != [self.rows * height * width] * cameras:
                raise ValueError(f'{field.name}: incomplete SHADOW commit')

    def execute(self, inputs, constants, launch):
        """Dispatch opaque handles. The launcher owns allocation and physical shape views."""
        values = {name: inputs[name] for name in self.inputs}
        values.update({name: constants[name] for name in self.constants})
        for step in self.steps:
            reads, writes = _ports(step.kernel)
            results = launch(step.kernel, *(values[step.inputs[port]] for port in reads))
            values.update((step.outputs[port], result) for port, result in zip(writes, results, strict=True))
        return {name: tuple((span, values[span.value]) for span in spans) for name, spans in self.commits.items()}


def _ports(kernel):
    return (kernel.reads if kernel.input_names is None else kernel.input_names,
            kernel.writes if kernel.output_names is None else kernel.output_names)


def _adapter(name, reads, writes, shapes, types, function, widths, dma):
    context = _conv.Context(1)
    for width in widths:
        context.temp(1, width)
    context.instructions['DMA'] = dma
    return _conv.Kernel(name, reads, writes, 1, context.instructions, context.slot_bytes, function, shapes, types)


def _pack(model, raster, camera, rows):
    frames = raster.frames
    groups = range(0, rows, frames)
    names = _POSE + _DIAG
    fields = layout.table(model)
    sizes = tuple(prod(layout.field_shapes(fields[name], model)[0]) for name in names)
    widths = (sizes[0], sizes[1], 3, 9, sizes[4], sizes[5], 1, 1, 3)
    offsets = (0, 0, camera * 3, camera * 9, 0, 0, 0, raster.counter, 0)
    types = (np.float32,) * 6 + (np.int32,) * 2
    ports = (*names, 'first_direction')

    @nki.jit
    def pack(geom, rotation, eye, view, lights, directions, flags, counts):
        args = (geom, rotation, eye, view, lights, directions, flags, counts, directions)
        results = []
        for start in groups:
            for index, width in enumerate(widths):
                offset = offsets[index]
                dtype = nl.int32 if index in (6, 7) else nl.float32
                tile = nl.ndarray((frames, width), dtype, buffer=nl.sbuf)
                out = nl.ndarray((frames, width), dtype, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=tile, src=args[index][start:start + frames, offset:offset + width])
                nisa.dma_copy(dst=out, src=tile)
                results.append(out)
        return tuple(results)

    return _adapter('shadow_pack', names, tuple(f'{port}_{start}' for start in groups for port in ports),
                    tuple((128, size) for size in sizes), types, pack, widths * len(groups), 18 * len(groups))


def _receivers(model, raster):
    frames = raster.frames
    lights = model.nlight
    widths = (model.ngeom * 3, model.ngeom * 9, 3, 9, lights * 3, lights * 3, 1, 1, 3)
    sizes = (frames,) * 6 + (128 * frames * len(raster.tiles.indices),) * 3
    shapes = tuple(zip(sizes, widths, strict=True)) + ((128, 1), (128, 1))
    types = (np.float32,) * 7 + (np.int32, np.float32, np.uint32, np.uint32)
    names = _POSE + _IMAGE

    @nki.jit
    def gather(geom, rotation, eye, view, positions, directions, depth, owner, normal, env, pixel):
        env_ids = nl.ndarray((128, 1), nl.uint32, buffer=nl.sbuf)
        pixel_ids = nl.ndarray((128, 1), nl.uint32, buffer=nl.sbuf)
        nisa.dma_copy(dst=env_ids, src=env)
        nisa.dma_copy(dst=pixel_ids, src=pixel)
        results = []
        tiles = []
        for index, arg in enumerate((geom, rotation, eye, view, positions, directions, depth, owner, normal)):
            width = widths[index]
            ids = env_ids if index < 6 else pixel_ids
            dtype = nl.int32 if index == 7 else nl.float32
            tile = nl.ndarray((128, width), dtype, buffer=nl.sbuf)
            out = nl.ndarray((128, width), dtype, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=tile, src=arg.ap([[width, 128], [1, width]], vector_offset=ids, indirect_dim=0))
            nisa.dma_copy(dst=out, src=tile)
            tiles.append(tile)
            results.append(out)
        for light in range(lights):
            source = nl.ndarray((128, 6), nl.float32, buffer=nl.shared_hbm)
            for part in range(2):
                nisa.dma_copy(dst=source[:, 3*part:3*part+3], src=tiles[4+part][:, 3*light:3*light+3])
            results.append(source)
        return tuple(results)

    outputs = names + tuple(f'source_{idx}' for idx in range(lights))
    return _adapter('shadow_receivers', names + ('env', 'pixel'), outputs,
                    shapes, types, gather, (*widths, 1, 1), 20 + 2 * lights)


def _append(slot):
    names = ('visible', 'ray_geomid')
    reads = names + (('previous_visible', 'previous_geomid') if slot else ())

    @nki.jit
    def append(visible, blocker, prior_visible=None, prior_blocker=None):
        results = []
        for index, arg in enumerate((visible, blocker)):
            tile = nl.ndarray((128, slot + 1), nl.int32, buffer=nl.sbuf)
            if slot:
                nisa.dma_copy(dst=tile[:, :slot], src=(prior_visible, prior_blocker)[index])
            nisa.dma_copy(dst=tile[:, slot:slot+1], src=arg)
            out = nl.ndarray((128, slot + 1), nl.int32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tile)
            results.append(out)
            if index == 0:
                mask = nl.ndarray((128, slot + 1), nl.float32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=mask, src=tile)
        return (*results, mask)

    return _adapter('shadow_slots', reads, names + ('mask',), ((128, 1),) * 2 + (((128, slot),) * 2 if slot else ()),
                    (np.int32,) * len(reads), append, (slot + 1,) * 2, 7 if slot else 5)


def _lighting(model):
    """Fuse receiver material lookup and masked lighting in one partition per pixel."""
    lights = model.nlight
    context = _conv.Context(1)
    fields = context.fields
    for name, rows, width in (('cam_xpos', 1, 3), ('cam_xmat', 3, 3), ('pixel', 1, 3),
                              ('raster_depth', 1, 1), ('raster_geomid', 1, 1), ('normal', 1, 3),
                              ('valid', 1, 1), ('visibility', 1, lights),
                              ('light_xpos', lights, 3), ('light_xdir', lights, 3)):
        dtype = nl.int32 if name in ('raster_geomid', 'valid') else nl.float32
        fields[name] = context.temp(rows, width, dtype)
    inputs = tuple(fields)
    output = len(inputs)
    fields['rgb'] = context.temp(1, 3)
    _, view, position, coeff = render_light_step._surface(context, model, 0, fields['pixel'])
    fields.update(view=view, position=position, base_rgb=coeff.cols(0, 3), mat_specular=coeff.cols(3),
                  mat_shininess=coeff.cols(4), texture_rgb=coeff.cols(0, 3),
                  sampled=context.binary('fill', fields['valid'], 0.), surface_valid=context.temp(1, 1, nl.int32))
    light = SimpleNamespace(ambient=model.light_ambient[model.light_active].sum(axis=0),
                            **{name: getattr(model, name) for name in LIGHT_FIELDS})
    material_lighting.emit(context, light)
    shapes, types, ops = tuple(context.shapes), tuple(context.dtypes), tuple(context.ops)
    context.instructions['DMA'] += output + 1
    if context.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{context.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def shade(camera, rotation, pixel, depth, owner, normal, valid, visibility, source, direction):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        args = (camera, rotation, pixel, depth, owner, normal, valid, visibility, source, direction)
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _execute(slots, ops)
        rgb = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rgb, src=slots[output])
        return (rgb,)

    return _conv.Kernel('shadow_lighting', inputs, ('rgb',), 1, context.instructions, context.slot_bytes,
                        shade, shapes[:output], tuple(map(np.dtype, types[:output])))


def _poses(model, query):
    inputs, values, stages = {}, {}, []
    for kernel in (kinematics.build(model), com_pos.build(model), query.poses):
        reads, writes = _ports(kernel)
        bindings = {}
        for port in reads:
            name = 'current_' + port
            bindings[port] = name if name in values else inputs.setdefault(port, port)
        outputs = {port: 'current_' + port for port in writes}
        values.update({value: port for port, value in outputs.items()})
        stages.append(resident.Stage(kernel.segment, kernel, bindings, outputs))
    return resident.build(model, resident.Plan(inputs, values, tuple(stages), {}))


def _com_leaf(model, leaf, com):
    """The leaf of the centre-of-mass pass ``com`` in place of the ``com_pos`` ``leaf`` of the pose refresh.

    It reads the same kinematics values and the body records of the batch under their port names (inputs of
    the frame). It writes the values ``com_pos`` wrote; its ``xipos`` gets a value of its own, since the
    kinematics leaf defines ``current_xipos``.
    """
    kernel = (launcher._implementation(model, com.segment) or ops.locate(com.segment, 'kernel')).build(model, G=1)
    reads, writes = _ports(kernel)
    inputs = {port: leaf.inputs.get(port, port) for port in reads}
    outputs = {port: leaf.outputs[port] if port in leaf.outputs else f'current_{com.segment}_{port}'
               for port in writes}
    return resident.Leaf(com.segment, model, kernel, inputs, outputs)


def build(model, G=1, *, rows=128, com=None):
    """Specialize the last batch to its live row count, never to any frame values.

    ``com`` is the binding of the centre-of-mass pass the step declares (randomized or overridden body
    records), run in place of ``com_pos``; None runs ``com_pos``.
    """
    if G != 1 or not 1 <= rows <= 128 or not model.ncam or not model.nlight or not model.ngeom:
        raise ValueError('SHADOW requires G=1, 1..128 rows and nonempty camera, light and geometry ports')
    model = model.cast(np.float32)
    return model.cache((__name__, rows, com), lambda: _build(model, rows, com))


def _build(model, rows, com=None):
    query = render_shadow_step.build(model)
    poses = _poses(model, query)
    steps, constants = list(poses.steps), {}
    reads, records = BINDING.reads, ()
    if com is not None:
        # the body records of the pass, read from the batch (``step_shadow.declare`` adds them to the binding)
        records = tuple(port for port in com.reads if port not in reads)
        reads = (*reads, *records)
        steps = [_com_leaf(model, leaf, com) if leaf.kernel.segment == com_pos.BINDING.segment else leaf
                 for leaf in steps]
    commits = {name: [] for name in BINDING.writes}
    raster = replace(query.raster, input_names=(*_POSE[:4], 'coordinates', 'pixel', 'xy', 'ones', 'light', *_DIAG))
    image = query.raster
    gather = model.cache((__name__, 'gather'), lambda: _receivers(model, image))
    shader = model.cache((__name__, 'shader'), lambda: _lighting(model))
    ids = light_ids(model)
    slots = [model.cache((__name__, 'slot', int(idx)), lambda slot=int(idx): _append(slot)) for idx in ids]
    frames = image.frames
    pixels = prod(query.rays.shape[1:3])
    tiles = image.tiles
    tile, lane = np.nonzero(tiles.valid)
    order = np.argsort(tiles.indices[tiles.valid])

    def constant(name, value, shape, dtype=np.float32):
        constants[name] = np.ascontiguousarray(np.broadcast_to(value, shape), dtype)
        constants[name].setflags(write=False)
        return name

    def add(path, kernel, args):
        reads, writes = _ports(kernel)
        outputs = {port: path + '/' + port for port in writes}
        steps.append(resident.Leaf(path, model, kernel, dict(zip(reads, args, strict=True)), outputs))
        return outputs

    modes = [constant(f'mode_{idx}', (model.light_type[idx] != DIRECTIONAL, model.light_active[idx],
                                      model.light_castshadow[idx]), (128, 3)) for idx in ids]
    for camera in range(model.ncam):
        prefix = f'camera_{camera}'
        pack = model.cache((__name__, 'pack', camera, (rows + frames - 1) // frames),
                           lambda cam=camera: _pack(model, image, cam, rows))
        packed = add(prefix + '/pack', pack, (*('current_' + port for port in _POSE), *_DIAG))
        rays = image.directions[camera]
        tables = (image.coordinates[camera], rays.transpose(1, 0, 2)[:, None],
                  rays[:, :, :2].transpose(0, 2, 1).reshape(-1, 128), 1.)
        static = [constant(f'{prefix}/table_{idx}', table, raster.shapes[idx]) for idx, table in enumerate(tables, 4)]
        for start in range(0, rows, frames):
            group = f'{prefix}/pack_{start}'
            pose = [packed[f'{name}_{start}'] for name in _POSE]
            surface = add(group + '/raster', raster, (*pose[:4], *static, packed[f'first_direction_{start}'],
                                                     *(packed[f'{name}_{start}'] for name in _DIAG)))
            size = min(frames, rows - start) * pixels
            for offset in range(0, size, 128):
                path = f'{group}/block_{offset}'
                count = min(128, size - offset)
                indices = np.pad(np.arange(offset, offset + count), (0, 128 - count), mode='edge')
                env, pixel = divmod(indices, pixels)
                index = (lane[order[pixel]] * frames + env) * len(tiles.indices) + tile[order[pixel]]
                indices = [constant(path + '/' + key, value[:, None], (128, 1), np.uint32)
                           for key, value in (('env', env), ('index', index))]
                ray = constant(path + '/ray', query.rays[camera].reshape(-1, 3)[pixel], (128, 3))
                planes = tuple(surface['raster_' + key] for key in _IMAGE)
                received = add(path + '/gather', gather, (*pose, *planes, *indices))
                receiver = (*(received[key] for key in _POSE[:4]), ray, received['depth'], received['geomid'])
                previous = ()
                for idx in ids:
                    result = add(f'{path}/light_{idx}', query, (*receiver, received[f'source_{idx}'], modes[idx]))
                    bundle = add(f'{path}/slot_{idx}', slots[idx], (result['visible'], result['ray_geomid'], *previous))
                    previous = bundle['visible'], bundle['ray_geomid']
                color = add(path + '/shade', shader, (*receiver[2:], received['normal'], result['surface'],
                                                      bundle['mask'], received['light_xpos'], received['light_xdir']))
                exports = (*previous, received['geomid'], result['pnt'], color['rgb'])
                for name, value in zip(BINDING.writes, exports, strict=True):
                    commits[name].append(Span(camera, start * pixels + offset, count, value))
    inputs = tuple(name for name in reads if name in poses.specs or name in _DIAG or name in records)
    return FramePlan(rows, inputs, constants, tuple(steps), {key: tuple(value) for key, value in commits.items()})
