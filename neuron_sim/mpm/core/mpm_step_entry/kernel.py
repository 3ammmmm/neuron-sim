"""Fused trilinear PIC step on the MPM step ports, with optional fiber reinforcement.

grid_position describes an increasing uniform Cartesian lattice per environment,
flattened z fastest: each coordinate depends on its own axis index only, as ``origin + index * spacing``
gives it. The step reads only the three lattice lines of the table, so a table that is not such a lattice
gives other results without an error. The topology owner supplies history in current slot order.

SBUF is placed by address, first fit, so a released range is reused by the next tile of any shape.
An input is loaded from HBM when it is first needed (again if it is needed after a gap), an output is
copied out as soon as it is final, and both are released after their last use. ``affine`` and
``plastic_ratio`` leave the step unchanged and are copied HBM to HBM. The step never reads ``env_id``,
``particle_id``, ``bulk_modulus``, ``viscosity`` or the incoming ``volume_ratio``, so they are not kernel
inputs. Of ``grid_position`` only the three lattice lines stay in SBUF; the plane boundary rebuilds the
node table from them, which gives the input values exactly for a Cartesian lattice. On grids of more than
``ROLL_NODES`` nodes the deposit node reduction runs as a runtime loop, and so does the force reduction
without fibers (the fiber force scatter stays unrolled per node). Every output holds the same values as
when the whole frame stayed in SBUF and every node was unrolled.

A model whose MPM step spans more than one SBUF partition per environment (``mpm_wide_step.static.partitions``,
set by the builder for a scene that does not fit one partition) gets the wide step of ``mpm_wide_step.kernel``
from :func:`build` instead, on the same ports, or the streamed step of ``mpm_stream_step.kernel`` when the model
also streams its particles from HBM (``mpm_stream_step.static.streamed``, set by the builder for a scene whose wide
step does not fit SBUF); a model with one partition per environment keeps this kernel.
"""

from collections import Counter
from dataclasses import replace
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime import conv as _conv
from neuron_sim.mpm.core.mpm_deformation_update import kernel as mpm_deformation_update
from neuron_sim.mpm.domain.mpm_grid_boundary import kernel as mpm_grid_boundary
from neuron_sim.mpm.core.mpm_grid_to_particle import kernel as mpm_grid_to_particle
from neuron_sim.mpm.core.mpm_grid_update import kernel as mpm_grid_update
from neuron_sim.mpm.core.mpm_grid_update import static as _floor
from neuron_sim.mpm.core.mpm_particle_advection import kernel as mpm_particle_advection
from neuron_sim.mpm.material.mpm_stress_scatter import kernel as mpm_stress_scatter
from neuron_sim.mpm.material.mpm_elastic_step import kernel as elastic
from neuron_sim.mpm.core.mpm_fiber_batch import kernel as fibers
from neuron_sim.mpm.core.mpm_batch_state.kernel import _BatchKernel
from neuron_sim.mpm.core.mpm_wide_step import static as _wide
from neuron_sim.mpm.core.mpm_stream_step import static as _stream
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.mpm.core import mpm_step_state as state

BINDING = replace(state.BINDING, segment='mpm_step_entry')
# Read ports the step never uses; volume_ratio is recomputed from the updated deformation gradient.
UNREAD = ('env_id', 'particle_id', 'bulk_modulus', 'viscosity', 'volume_ratio')
# History the elastic step returns unchanged.
UNCHANGED = ('affine', 'plastic_ratio')
_STENCIL = ('node_index', 'neighbor_valid', 'weight', 'weight_gradient')
_PLANES = mpm_grid_boundary.BINDING.reads[3:]
# Inputs loaded at first use rather than before the first instruction.
_LATE = ('particle_mass', 'particle_velocity', 'deformation_gradient', 'reference_volume', 'lame_lambda',
         'shear_modulus', 'external_force') + _PLANES
# Grids with more nodes than this run the node reductions as runtime loops.
ROLL_NODES = 64


class _Placed(_conv.Context):
    """First-fit SBUF placement by address, the rule of the raster front end's ``ResidentContext``.

    Every tile is acquired and released in the instruction stream. ``peak`` is the highest address in
    use, which is the SBUF the kernel needs per partition; ``slot_bytes`` has no meaning here.
    """

    def __init__(self, group):
        super().__init__(group)
        self.addresses = []
        self.lookup = {}
        self.occupied = {}

    def temp(self, rows, width, dtype=nl.float32):
        shape = (128, self.G, rows, width)
        size = 4 * self.G * rows * width
        address = 0
        for begin, end in sorted(self.occupied.values()):
            if address + size <= begin:
                break
            address = end
        end = address + size
        if end > _conv.CAPACITY:
            raise _conv.CapacityError(f'{end} addressed bytes/partition exceeds {_conv.CAPACITY}')
        key = (address, shape, dtype)
        slot = self.lookup.get(key)
        if slot is None:
            slot = self.lookup[key] = len(self.shapes)
            self.shapes.append(shape)
            self.dtypes.append(dtype)
            self.addresses.append((0, address))
        else:
            self.free.remove(slot)
        self.occupied[slot] = address, end
        self.live += size
        self.peak = max(self.peak, end)
        self.ops.append(('acquire', slot, shape, (dtype, (0, address))))
        return _conv.Tile(slot, 0, rows, 0, width)

    def release(self, tile):
        super().release(tile)
        del self.occupied[tile.slot]
        self.ops.append(('release', tile.slot, None, None))


class _Ports:
    """Load inputs at first use and copy outputs out once final, so their SBUF can be reused."""

    def __init__(self, cx, layout, inputs, outputs):
        self.cx, self.fields, self.layout = cx, cx.fields, layout
        self.inputs = {name: port for port, name in enumerate(inputs)}
        self.outputs = {name: port for port, name in enumerate(outputs)}
        self.unchanged = {name for name in UNCHANGED if name in self.inputs and name in self.outputs}
        self.loaded, self.stored = set(), set()

    def _tile(self, name):
        shape, dtype = self.layout[name]
        rows, width = (shape[0], prod(shape[1:])) if shape else (1, 1)
        return self.cx.temp(rows, width, nl.float32 if dtype == np.float32 else nl.int32)

    def load(self, name):
        """A fresh copy of input ``name``. The HBM input never changes, so a second load gives the same bits."""
        tile = self.fields[name] = self._tile(name)
        self.cx.ops.append(('load', tile.slot, self.cx.shapes[tile.slot], self.inputs[name]))
        self.cx.instructions['DMA'] += 1
        self.loaded.add(name)
        return tile

    def output(self, name):
        tile = self.fields[name] = self._tile(name)
        return tile

    def store(self, name, release=False):
        """Copy the final value of output ``name`` to HBM; nothing writes the tile after this."""
        if name in self.outputs:
            if name in self.stored:
                raise ValueError(f'{name}: stored twice')
            port = self.outputs[name]
            shape = (128, self.cx.G, *self.layout[name][0])
            self.cx.ops.append(('store', self.fields[name].slot, shape, port))
            self.cx.instructions['DMA'] += 1
            self.stored.add(name)
        if release:
            self.drop(name)

    def drop(self, name):
        self.cx.release(self.fields.pop(name))

    def finish(self):
        """Read every kernel input at least once and copy out every output not yet stored."""
        for name in self.inputs:
            if name not in self.loaded and name not in self.unchanged:
                self.load(name)
                self.drop(name)
        for name in self.outputs:
            if name not in self.stored and name not in self.unchanged:
                if name not in self.fields:
                    self.load(name)
                self.store(name)


def _lines(cx, dims):
    """Copy the lattice line of each axis out of ``grid_position``, then release the node table."""
    table = cx.fields.pop('grid_position')
    lines = []
    for axis, size in enumerate(dims.grid_shape):
        stride = prod(dims.grid_shape[axis + 1:])
        line = cx.temp(size, 1)
        column = table.cols(axis)
        if stride == 1:
            cx.issue('copy', line, column.rows(0, size))
        else:
            for index in range(size):
                cx.issue('copy', line.rows(index, 1), column.rows(index * stride, 1))
        lines.append(line)
    cx.release(table)
    return lines


def _table(cx, dims, lines):
    """Rebuild the z-fastest node positions from the lattice lines.

    Copies and products with one are exact, so the table holds the input values whenever
    ``grid_position`` is a Cartesian lattice, which the step requires.
    """
    count, rows, depth = dims.grid_shape
    block = rows * depth
    table = cx.temp(dims.nnode, 3)
    ones = cx.temp(block, 1)
    cx.issue('fill', ones, ones, 1.)
    for index in range(count):
        cx.issue('mul_rows', table.rows(index * block, block).cols(0), ones, lines[0].rows(index, 1))
    for index in range(rows):
        cx.issue('mul_rows', table.rows(index * depth, depth).cols(1), ones.rows(0, depth), lines[1].rows(index, 1))
        cx.issue('copy', table.rows(index * depth, depth).cols(2), lines[2])
    for index in range(1, count):
        cx.issue('copy', table.rows(index * block, block).cols(1, 2), table.rows(0, block).cols(1, 2))
    cx.release(ones)
    return table


def _stencil(cx, dims, lines):
    fields = cx.fields
    position = fields['particle_position']
    local = cx.temp(*position.shape)
    ones = cx.temp(dims.nparticle, 1)
    cx.issue('fill', ones, ones, 1.)
    active = cx.temp(dims.nparticle, 1, nl.int32)
    cx.issue('copy', active, fields['particle_valid'])
    cx.release(fields['particle_valid'])
    scales = []
    for axis in range(3):
        line = lines[axis]
        origin = line.rows(0, 1)
        step = cx.binary('sub', line.rows(1, 1), origin)
        inverse = emit_recip(cx, step, seed=lambda ctx, value: ctx.binary('recip_exact', value), steps=0)
        scales.append(inverse)
        cx.release(step)
        coord = local.cols(axis)
        cx.issue('mul_rows', coord, ones, origin)
        cx.issue('sub', coord, position.cols(axis), coord)
        lower = cx.binary('ge', coord, 0.)
        cx.issue('mul', active, active, lower)
        cx.release(lower)
        cx.issue('mul_rows', coord, coord, inverse)
        gap = cx.binary('mul_rows', ones, line.rows(dims.grid_shape[axis] - 1, 1))
        cx.issue('sub', gap, gap, position.cols(axis))
        inside = cx.binary('ge', gap, 0.)
        cx.issue('mul', active, active, inside)
        cx.release(inside)
        endpoint = cx.binary('le', gap, 0.)
        last = cx.binary('fill', coord, float(dims.grid_shape[axis] - 1))
        cx.issue('copy_if', coord, last, endpoint)
        for tile in (gap, endpoint, last):
            cx.release(tile)
    cx.release(ones)
    for axis in range(3):
        safe = cx.select(active, local.cols(axis), 0.)
        cx.issue('copy', local.cols(axis), safe)
        cx.release(safe)
    fields['particle_valid'] = active
    fields['particle_position'] = local
    elastic._stencil(cx, tuple((size, 0., 1., float(size - 1)) for size in dims.grid_shape))
    cx.release(active)
    cx.release(local)
    cx.release(position)
    del fields['particle_position']
    for axis, inverse in enumerate(scales):
        for corner in range(8):
            slope = fields['weight_gradient'].cols(3 * corner + axis)
            cx.issue('mul_rows', slope, slope, inverse)
        cx.release(inverse)


def _stress(cx, model, plan, ports, roll):
    material = ('deformation_gradient', 'lame_lambda', 'shear_modulus')
    for name in (*material, 'reference_volume'):
        ports.load(name)
    for name in ('piola', 'tau', 'grid_force', 'material_valid'):
        ports.output(name)
    if plan.ngroup:
        ports.output('slot_force')
        fibers.emit(cx, model)
        for name in ('piola', 'tau', 'slot_force', 'material_valid'):
            ports.store(name, release=True)
        for name in (*material, 'reference_volume'):
            ports.drop(name)
    else:
        valid = mpm_stress_scatter._material(cx)
        ports.store('piola', release=True)
        ports.store('material_valid', release=True)
        for name in material:
            ports.drop(name)
        ports.output('slot_force')
        components = mpm_stress_scatter._slot_forces(cx, valid)
        ports.store('tau', release=True)
        ports.store('slot_force', release=True)
        ports.drop('reference_volume')
        mpm_stress_scatter.node_forces(cx, components, roll=roll)
    ports.store('grid_force')


def _grid(cx, dims, lines, ports, mass_floor=0.0):
    fields = cx.fields
    external = ports.load('external_force')
    force = cx.binary('add', fields['grid_force'], external)
    ports.drop('external_force')
    ports.drop('grid_force')
    free = ports.output('free_velocity')
    cx.fields = dict(fields, mass=fields['grid_mass'], momentum=fields['grid_momentum'], force=force, velocity=free)
    mpm_grid_update.emit(cx, mass_floor)
    cx.fields = fields
    cx.release(force)
    ports.drop('grid_momentum')
    velocity = ports.output('grid_velocity')
    impulse = ports.output('impulse')
    if dims.nplane:
        ports.output('reaction')
        for name in _PLANES:
            ports.load(name)
        momentum = cx.temp(dims.nnode, 3)
        for axis in range(3):
            cx.issue('mul', momentum.cols(axis), fields['grid_mass'], free.cols(axis))
        ports.store('free_velocity', release=True)
        position = _table(cx, dims, lines)
        cx.fields = dict(fields, position=position, mass=fields['grid_mass'], momentum=momentum, velocity=velocity)
        mpm_grid_boundary.emit(cx)
        cx.fields = fields
        cx.release(momentum)
        cx.release(position)
        for name in _PLANES:
            ports.drop(name)
        ports.store('reaction', release=True)
    else:
        cx.issue('copy', velocity, free)
        ports.store('free_velocity', release=True)
        cx.issue('fill', impulse, impulse, 0.)
    for line in lines:
        cx.release(line)
    ports.store('impulse', release=True)
    ports.store('grid_velocity')
    ports.drop('grid_mass')


def emit(cx, model, plan, ports, roll=False):
    """Emit one step. ``ports`` loads inputs and stores outputs; ``roll`` rolls the node reductions."""
    fields, dims = cx.fields, plan.dimensions
    if not dims.nparticle:
        for name in state.CLEAR:
            if name in ports.outputs:
                tile = ports.output(name)
                cx.issue('fill', tile, tile, 0.)
                ports.store(name, release=True)
        return
    for name in ('stress', 'pressure', 'abnormal'):
        tile = ports.output(name)
        cx.issue('fill', tile, tile, 0.)
        ports.store(name, release=True)
    fields['dt'] = cx.temp(1, 1)
    fields['gravity'] = cx.temp(1, 3)
    cx.issue('fill', fields['dt'], fields['dt'], float(model.opt.timestep))
    for axis, value in enumerate(model.opt.gravity):
        component = fields['gravity'].cols(axis)
        cx.issue('fill', component, component, float(value))
    lines = _lines(cx, dims)
    _stencil(cx, dims, lines)
    for name in _STENCIL:
        ports.store(name)

    for name in ('particle_mass', 'particle_velocity'):
        ports.load(name)
    ports.output('grid_mass')
    ports.output('grid_momentum')
    elastic._deposit(cx, roll=roll)
    for name in ('particle_mass', 'particle_velocity'):
        ports.drop(name)
    ports.store('grid_mass')
    ports.store('grid_momentum')

    _stress(cx, model, plan, ports, roll)
    _grid(cx, dims, lines, ports, _floor.mass_floor(model))

    recovered = ports.output('particle_velocity_new')
    position = ports.load('particle_position')
    advanced = cx.temp(dims.nparticle, 3)
    cx.fields = dict(fields, particle_velocity=recovered, position=position,
                     velocity_new=recovered, position_next=advanced)
    mpm_grid_to_particle.emit(cx)
    mpm_particle_advection.emit(cx)
    cx.fields = fields
    ports.drop('particle_position')
    fields['particle_position'] = advanced
    ports.store('particle_position', release=True)
    velocity = ports.load('particle_velocity')
    for axis in range(3):
        cx.issue('copy_if', velocity.cols(axis), recovered.cols(axis), fields['particle_valid'])
    ports.store('particle_velocity', release=True)
    ports.store('particle_velocity_new', release=True)
    ports.drop('weight')

    previous = ports.load('deformation_gradient')
    updated = cx.temp(dims.nparticle, 9)
    for name in ('velocity_gradient', 'volume_ratio', 'deformation_valid', 'flipped'):
        ports.output(name)
    cx.fields = dict(fields, deformation_gradient_new=updated, valid=fields['deformation_valid'])
    mpm_deformation_update.emit(cx)
    cx.fields = fields
    cx.release(previous)
    fields['deformation_gradient'] = updated
    for name in ('deformation_gradient', 'velocity_gradient', 'deformation_valid', 'flipped'):
        ports.store(name, release=True)
    for name in ('node_index', 'neighbor_valid', 'weight_gradient', 'grid_velocity', 'particle_valid', 'dt', 'gravity'):
        ports.drop(name)
    volume = ports.output('volume')
    reference = ports.load('reference_volume')
    cx.issue('mul', volume, reference, fields['volume_ratio'])
    ports.drop('reference_volume')
    ports.store('volume', release=True)
    ports.store('volume_ratio', release=True)


def _execute(slots, ops, sources, results):
    for instruction in ops:
        kind, dest, left, right = instruction
        if kind == 'acquire':
            slots[dest] = nl.ndarray(left, right[0], buffer=nl.sbuf, address=right[1])
        elif kind == 'release':
            slots[dest] = None
        elif kind == 'load':
            nisa.dma_copy(dst=slots[dest], src=sources[right].reshape(left))
        elif kind == 'store':
            nisa.dma_copy(dst=results[right], src=slots[dest].reshape(left))
        elif kind in ('slot', 'broadcast'):
            fibers._execute(slots, (instruction,))
        else:
            elastic.execute_ops(slots, (instruction,))


def _segments(ops):
    """``ops`` cut at the rolled node loops: ``(looped, ops)`` pairs in program order. The trn2 compiler refuses a
    runtime loop inside ``nl.no_reorder()``, so each straight run between loops is its own ordered region and each
    loop runs between them, in order with both by the data it reads and writes."""
    segments, run = [], []
    for instruction in ops:
        if instruction[0] == 'node_loop':
            if run:
                segments.append((False, tuple(run)))
                run = []
            segments.append((True, (instruction,)))
        else:
            run.append(instruction)
    if run:
        segments.append((False, tuple(run)))
    return tuple(segments)


def build(m, G=1, *, roll=None):
    """``roll``: run the node reductions as runtime loops; ``None`` rolls grids above ``ROLL_NODES`` nodes.

    With more than one partition per environment (``mpm_wide_step.static.partitions(m) > 1``) this returns the
    wide step (``mpm_wide_step.kernel.build``), whose brick loops are always rolled, or the streamed step
    (``mpm_stream_step.kernel.build``) when the model streams its particles (``mpm_stream_step.static.streamed``);
    ``roll`` does not apply.
    """
    if _wide.partitions(m) > 1:
        if _stream.streamed(m):
            from neuron_sim.mpm.core.mpm_stream_step import kernel as stream

            return stream.build(m, G)
        from neuron_sim.mpm.core.mpm_wide_step import kernel as wide

        return wide.build(m, G)
    return m.cache((__name__, G, roll), lambda: _build(m, G, roll))


def _build(model, groups, roll=None):
    plan = state.build(model, 1, np.float32)
    dims = plan.dimensions
    if dims.nparticle and dims.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    rolled = dims.nnode > ROLL_NODES if roll is None else bool(roll)
    cx = _Placed(groups)
    layout = {name: (shape[1:], plan.dtypes[name]) for name, shape in plan.shapes.items()}
    reads, writes = plan.binding.reads, plan.binding.writes
    inputs = tuple(name for name in reads if prod(layout[name][0]) and name not in UNREAD)
    outputs = tuple(name for name in writes if prod(layout[name][0]))
    ports = _Ports(cx, layout, inputs, outputs)
    for name in inputs:
        if name not in _LATE and name not in ports.unchanged:
            ports.load(name)
    emit(cx, model, plan, ports, rolled)
    ports.finish()
    passes = tuple((ports.outputs[name], ports.inputs[name]) for name in UNCHANGED if name in ports.unchanged)
    cx.instructions['DMA'] += len(passes)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    kinds = {np.dtype(np.float32): nl.float32}
    out_shapes = tuple((128, groups, *layout[name][0]) for name in outputs)
    out_types = tuple(kinds.get(np.dtype(layout[name][1]), nl.int32) for name in outputs)
    in_shapes = tuple((128, groups, *layout[name][0]) for name in inputs)

    @nki.jit
    def kernel(arg0=None, arg1=None, arg2=None, arg3=None, arg4=None, arg5=None, arg6=None, arg7=None,
               arg8=None, arg9=None, arg10=None, arg11=None, arg12=None, arg13=None, arg14=None, arg15=None,
               arg16=None, arg17=None, arg18=None, arg19=None, arg20=None, arg21=None, arg22=None, arg23=None,
               arg24=None, arg25=None, arg26=None, arg27=None, arg28=None, arg29=None, arg30=None, arg31=None):
        sources = (arg0, arg1, arg2, arg3, arg4, arg5, arg6, arg7, arg8, arg9, arg10, arg11, arg12, arg13,
                   arg14, arg15, arg16, arg17, arg18, arg19, arg20, arg21, arg22, arg23, arg24, arg25,
                   arg26, arg27, arg28, arg29, arg30, arg31)
        results = [nl.ndarray(shape, out_types[port], buffer=nl.shared_hbm) for port, shape in enumerate(out_shapes)]
        for port, source in passes:
            nisa.dma_copy(dst=results[port], src=sources[source])
        slots = [None] * len(shapes)
        for looped, chunk in segments:
            if looped:
                _execute(slots, chunk, sources, results)
            else:
                with nl.no_reorder():
                    _execute(slots, chunk, sources, results)
        return tuple(results)

    segments = _segments(ops)
    dtypes = tuple(np.float32 if layout[name][1] == np.float32 else np.int32 for name in inputs)
    result = _BatchKernel(BINDING.segment, reads, writes, groups, cx.instructions, cx.peak,
                          kernel, in_shapes, dtypes, inputs, outputs)
    result.sbuf_estimate = cx.peak
    result.layout = layout
    result.rolled = rolled
    result.op_kinds = Counter(op[0] for op in ops)
    return result
