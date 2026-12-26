"""Cartesian SPH entry. Cache and force diagnostics describe the entry frame."""

from math import isfinite
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.sph.core.sph_neighbor_cache import kernel as sph_neighbor_cache
from neuron_sim.sph.core.sph_viscosity import kernel as sph_viscosity
from neuron_sim.sph.core.sph_batch_state import kernel as batch
from neuron_sim.sph.boundary.sph_boundary import kernel as wall
from neuron_sim.sph.core.sph_cell_neighbors import kernel as grid
from neuron_sim.sph.core.sph_fluid_step import kernel as fluid
from neuron_sim.primitives.vector_math.kernel import _release, emit_dot3
from neuron_sim.sph.core import sph_step_state as step

OPERATOR = Operator(
    name="sph_step_entry",
    summary="Cartesian SPH step entry: neighbour cache, pressure, viscosity, wall forces and advance in one kernel.",
    reference=(),
    kernel=("build", "BINDING"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

BINDING = step.BINDING


def _neighbors(cx, pos, valid, radius, origin, width, capacity):
    clean, active, cells, cell, bad = grid._cells(cx, pos, valid, origin, width)
    ids = grid._indices(cx, pos.shape[0])
    rank = cx.binary('fill', ids, 0.)
    ones = cx.binary('fill', pos, 1.)
    total = cx.binary('fill', bad, 0.)
    limit = cx.binary('mul', radius)
    limits = cx.binary('mul_rows', ones.cols(0), limit)
    if capacity:
        slots = grid._indices(cx, capacity)
        broadcast = cx.binary('fill', slots, 1.)
        pair = cx.temp(capacity, 2, nl.int32)
        value = cx.temp(capacity, 1, nl.int32)
        cx.issue('fill', pair, pair, -1)
    for first in range(pos.shape[0]):
        before, eligible = grid._compare(cx, cells, ones, ids, active, first, float('inf'))
        cx.issue('add', rank, rank, before)
        delta = cx.binary('mul_rows', ones, clean.rows(first, 1))
        cx.issue('sub', delta, clean, delta)
        squared = emit_dot3(cx, delta, delta)
        inside = cx.binary('greater', limits, squared)
        cx.issue('mul', inside, inside, eligible)
        for second in range(first + 1, pos.shape[0]):
            hit = inside.rows(second, 1)
            if capacity:
                write = grid._match(cx, slots, broadcast, total)
                cx.issue('mul_rows', write, write, hit)
                for axis, endpoint in enumerate((first, second)):
                    cx.issue('fill', value, value, endpoint)
                    cx.issue('copy_if', pair.cols(axis), value, write)
                cx.release(write)
            cx.issue('add', total, total, hit)
        _release(cx, before, eligible, delta, squared, inside)
    ordered = grid._bucket_ids(cx, rank, ids, active)
    out = dict(cell=cell, cell_particle=ordered, count=batch._integer(cx, total), overflow=cx.temp(1, 1, nl.int32))
    cx.issue('ge', out['overflow'], total, capacity + 1)
    if capacity:
        out.update(pair=pair, pair_valid=cx.temp(capacity, 1, nl.int32))
        cx.issue('ge', out['pair_valid'], pair.cols(0), 0)
        _release(cx, slots, broadcast, value)
    _release(cx, clean, active, cells, bad, ids, rank, ones, total, limits, limit)
    return out


def _forces(cx, fields, out, active, mass, capacity):
    size = mass.shape[0]
    gradient = fluid._poly6(cx, fields['pos'], mass, fields['smoothing_length'], out)
    pressure = cx.binary('sub', out['density'], fields['reference_density'])
    cx.issue('mul', pressure, pressure, fields['pressure_coefficient'])
    out['pressure'] = cx.select(active, pressure, 0.)
    cx.release(pressure)
    out.update(degree=cx.temp(size, 1, nl.int32), pressure_force=cx.temp(size, 3), viscous_force=cx.temp(size, 3))
    if not capacity:
        for name in ('degree', 'pressure_force', 'viscous_force'):
            cx.issue('fill', out[name], out[name], 0)
        return
    fluid._pressure_force(cx, mass, gradient, out)
    out.update(viscosity_weight=cx.temp(capacity, 1), viscous_pair=cx.temp(capacity, 6))
    cx.fields = dict(fields, density=out['density'], pair=out['pair'], pair_valid=out['pair_valid'],
                     weight=out['viscosity_weight'], forces=out['viscous_pair'], net=out['viscous_force'],
                     active=cx.temp(capacity, 1, nl.int32))
    sph_viscosity.emit(cx, None, ())
    cx.release(cx.fields['active'])


def _boundary(cx, fields, out, inputs, model):
    samples, walls, links = inputs['samples'], inputs['walls'], inputs['links']
    if not model.nboundary_pair:
        for name in step.BOUNDARY_OUTPUTS:
            if name in ('reaction', 'torque') and not model.nwall:
                continue
            template = walls.cols(0, 3) if name in ('reaction', 'torque') else (
                fields['pos'] if name.endswith('force') else fields['mass'])
            out[name] = cx.binary('fill', template, 0.)
        if model.nboundary:
            for name in ('density', 'pressure'):
                cx.issue('copy', out['boundary_' + name], out[name])
        return
    cx.fields = dict(fields, fluid_density=out['density'], boundary_pos=samples.cols(0, 3),
                     boundary_mass=samples.cols(3), boundary_valid=batch._integer(cx, samples.cols(4)),
                     wall_id=batch._integer(cx, samples.cols(5)), wall_center=walls.cols(0, 3),
                     wall_vel=walls.cols(3, 3), wall_omega=walls.cols(6, 3), pair=batch._integer(cx, links.cols(0, 2)),
                     pair_valid=batch._integer(cx, links.cols(2)), active=cx.temp(model.nboundary_pair, 1, nl.int32))
    for name, target in zip(wall.BINDING.writes[:-1], step.BOUNDARY_OUTPUTS, strict=True):
        rows = model.nwall if name in ('reaction', 'torque') else fields['mass'].shape[0]
        out[target] = cx.fields[name] = cx.temp(rows, 3 if name in wall._VECTORS else 1)
    wall.emit(cx, None, ())
    applied = cx.binary('add', fields['external_force'], out['boundary_pressure_force'])
    cx.issue('add', applied, applied, out['boundary_viscous_force'])
    fields['external_force'] = applied


def _emit(cx, inputs, model, origin, width, viscosity):
    initial, ref, control = inputs['state'], inputs['reference'], inputs['control']
    state = cx.binary('fill', initial, 0.)
    for words in (state.cols(9, 4), state.cols(state.shape[1] - 9, 8)):
        cx.issue('fill', words, words, 65535.)
    batch._masked_copy(cx, state, initial, initial.cols(initial.shape[1] - 1))
    pos, mass = state.cols(0, 3), state.cols(6)
    valid, keys = state.cols(state.shape[1] - 1), state.cols(state.shape[1] - 9, 8)
    support, skin = control.cols(0), control.cols(1)
    cache = sph_neighbor_cache.emit(cx, pos, mass, valid, keys, support, skin, ref.cols(0, 3), ref.cols(3, 8),
                                    ref.cols(11), control.cols(3), control.cols(4), inputs['candidates'])
    _, _, active, _, _, pairs, rebuild, candidates, flags, density = cache
    _release(cx, candidates, density)
    cx.issue('copy', ref.cols(11), active)
    enabled = batch._integer(cx, active)
    out = _neighbors(cx, pos, enabled, support, origin, width, model.capacity)
    out.update(reference=ref, cache_pair=pairs, cache_pair_valid=flags, rebuild=rebuild,
               cache_smoothing_length=cx.binary('copy', support), cache_skin=cx.binary('copy', skin),
               bad_mass=cx.binary('sub', valid, active))
    fields = dict(pos=pos, vel=state.cols(3, 3), mass=mass, valid=enabled, smoothing_length=support,
                  reference_density=state.cols(13), pressure_coefficient=state.cols(14), dt=control.cols(2),
                  external_force=inputs['external_force'], viscosity=cx.binary('fill', support, viscosity))
    clean_mass = cx.select(active, mass, 0.)
    _forces(cx, fields, out, active, clean_mass, model.capacity)
    _boundary(cx, fields, out, inputs, model)
    fluid._advance(cx, fields, active, clean_mass, out)
    for name in ('pos', 'vel'):
        cx.issue('copy', fields[name], out.pop(name))
    out['state'] = state
    return out


def _leaf(model, group):
    if any(model.periodic) or getattr(model, 'eos', 'linear') != 'linear':
        raise ValueError('expected Cartesian SPH with linear pressure')
    origin = tuple(float(np.float32(value)) for value in getattr(model, 'origin', (0., 0., 0.)))
    width = float(np.float32(getattr(model, 'cell_size', 1.)))
    viscosity = float(np.float32(getattr(model, 'viscosity', 0.)))
    if len(origin) != 3 or not all(map(isfinite, (*origin, width, viscosity))) or width <= 0 or viscosity < 0:
        raise ValueError('invalid SPH grid or viscosity')
    size = max(1, model.nparticle)
    specs = dict(state=(size, 22 + model.nparam), reference=(size, 12), control=(1, 5),
                 candidates=(max(1, model.npair), 2), external_force=(size, 3), samples=(max(1, model.nboundary), 6),
                 walls=(max(1, model.nwall), 9), links=(max(1, model.nboundary_pair), 3))
    cx = _conv.Context(group)
    inputs = {name: cx.temp(*shape) for name, shape in specs.items()}
    out = _emit(cx, inputs, model, origin, width, viscosity)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(cx.slot_bytes)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in out.values())
    cx.instructions['DMA'] = len(inputs) + len(indices)

    @nki.jit
    def kernel(state, reference, control, candidates, external_force, samples, walls, links):
        slots = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, source in enumerate((state, reference, control, candidates, external_force, samples, walls, links)):
            nisa.dma_copy(dst=slots[index], src=source)
        for instruction in ops:
            if instruction[0] in ('equals_id', 'match_rows', 'route'):
                wall.execute_ops(slots, (instruction,))
            else:
                batch._execute(slots, (instruction,))
        results = []
        for index in indices:
            result = nl.ndarray(shapes[index], dtypes[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    return _conv.Kernel('sph_step_entry', BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(inputs)], input_names=tuple(inputs), output_names=tuple(out))


def _pack(data):
    def rows(*names):
        arrays = [getattr(data, name) for name in names]
        return np.concatenate([array if array.ndim == 3 else array[..., None] for array in arrays], axis=2,
                              dtype=np.float32)

    controls = ('support', 'skin', 'dt', 'cache_smoothing_length', 'cache_skin')
    packed = dict(state=batch._pack(data, 'state'), reference=batch._pack(data, 'reference'),
                  control=np.stack([getattr(data, name) for name in controls], axis=1)[:, None, :],
                  candidates=data.cache_pair, external_force=data.external_force,
                  samples=rows('boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id'),
                  walls=rows('wall_center', 'wall_vel', 'wall_omega'),
                  links=rows('boundary_pair', 'boundary_pair_valid'))
    for name, array in packed.items():
        if not array.shape[1]:
            packed[name] = np.zeros((data.nenv, 1, array.shape[2]), np.float32)
    return SimpleNamespace(nenv=data.nenv, **packed)


def _unpack(outputs, values, start, stop, batch_size):
    for group in ('state', 'reference'):
        packed = outputs.pop(group)
        offset = 0
        for name in batch._GROUPS[group]:
            target = values[name]
            width = 4 if name in batch._WIDE else (target.shape[2] if target.ndim == 3 else 1)
            block = packed[..., offset:offset + width]
            if name in batch._WIDE:
                block = block.astype(np.uint16).view(np.int64)
            outputs[name] = block
            offset += width
    for name, block in outputs.items():
        target = values[name][start:stop]
        if target.size:
            target[:] = block.reshape(batch_size, *target.shape[1:])[:stop - start]


def build(m, G=1):
    """Use Dimensions plus optional origin, cell_size, viscosity and eos."""
    leaf = _leaf(m, G)

    def run(data, launch):
        if data.dtype != np.float32:
            raise TypeError('expected float32 SPH Data')
        values = {name: getattr(data, name).copy() for name in BINDING.writes}
        for index, args in enumerate(leaf.batches(_pack(data))):
            start = index * 128 * G
            stop = min(start + 128 * G, data.nenv)
            outputs = dict(zip(leaf.output_names, launch(leaf, *args), strict=True))
            _unpack(outputs, values, start, stop, 128 * G)
        return data.replace(**values)

    return _conv.LocalPlan(run)
