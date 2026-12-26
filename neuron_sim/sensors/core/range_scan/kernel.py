# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
# Changes: fused site rays and cutoff.
"""P indexes environments. Scans stream local beams through one ray work area."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_render import RayOptions
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.render.core.ray import kernel as ray
from neuron_sim.sensors.core.range_scan.static import BINDING, SCAN, channels
from neuron_sim.render.core.ray.static import groups
from neuron_sim.primitives.ray_mesh.static import mesh_coef
from neuron_sim.types import GeomType


def _resources(model, site):
    options = RayOptions(bodyexclude=int(model.site_bodyid[site]))
    for kind, ids, resource in groups(model, options):
        if kind in (GeomType.MESH, GeomType.HFIELD):
            table = mesh_coef(model, resource) if kind == GeomType.MESH else _ray_extra.build(model, hfield_id=resource)
            for geom in ids:
                yield kind, (int(geom),), table
        else:
            yield kind, tuple(map(int, ids)), None


def _trace(cx, model, site, local=None):
    work = _ray_extra._Math(cx)
    position = cx.fields['site_xpos'].rows(site, 1)
    rotation = cx.fields['site_xmat'].rows(site, 1)
    origin, direction = cx.fields['ray_pnt'], cx.fields['ray_vec']
    for axis in range(3):
        row = [rotation.cols(3*axis + index) for index in range(3)]
        if local is None:
            cx.issue('copy', origin.cols(axis), position.cols(axis))
            cx.issue('copy', direction.cols(axis), row[2])
        else:
            delta = work.dot(row, [local.cols(index) for index in range(3)])
            vector = work.dot(row, [local.cols(index+3) for index in range(3)])
            cx.issue('add', origin.cols(axis), position.cols(axis), delta)
            cx.issue('copy', direction.cols(axis), vector)
    work.finish()
    ray.emit(cx, model, tuple(_resources(model, site)))


def _clip(cx, destination, lower, upper, preserve_miss):
    work = _ray_extra._Math(cx)
    value = cx.fields['ray_dist']
    if lower is not None:
        value = work.alu('max', value, work.const(value, lower))
    if upper < float('inf'):
        value = work.alu('min', value, work.const(value, upper))
    if preserve_miss:
        value = work.select(work.op('ge', cx.fields['ray_geomid'], 0.), value, -1.)
    cx.issue('copy', destination, value)
    work.finish()


def emit(cx, model, constants):
    previous = None
    for site, address, cutoff, real in constants:
        if site != previous:
            _trace(cx, model, site)
            previous = site
        _clip(cx, cx.fields['sensordata'].rows(address, 1), -cutoff if real else None,
              cutoff if cutoff > 0 else float('inf'), False)


def _context(model, group, binding):
    cx = ray._RayContext(group)
    sizes = ((model.ngeom, 3), (model.ngeom, 9), (model.nsite, 3), (model.nsite, 9), (model.nsensordata, 1))
    for name, (rows, width) in zip(binding.reads, sizes[:len(binding.reads)], strict=True):
        if rows:
            cx.fields[name] = cx.temp(rows, width)
    names = tuple(cx.fields)
    for name, width in (('ray_pnt', 3), ('ray_vec', 3), ('ray_dist', 1), ('ray_geomid', 1)):
        cx.fields[name] = cx.temp(1, width)
    return cx, names


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak


def resident_leaf(kernel):
    from neuron_sim.runtime import resident_plan as resident

    inputs = {name: name for name in kernel.input_names}
    outputs = {name: 'next_' + name for name in kernel.writes}
    stage = resident.Stage(kernel.segment, kernel, inputs, outputs)
    return resident.Plan(inputs, {value: name for name, value in outputs.items()}, (stage,), outputs)


def build_resident(model, G=1):
    return resident_leaf(build(model, G))


def _build(model, group):
    cx, names = _context(model, group, BINDING)
    if model.ngeom:
        emit(cx, model, sorted(channels(model)))
    else:
        for _, address, cutoff, real in channels(model):
            dst = cx.fields['sensordata'].rows(address, 1)
            cx.issue('fill', dst, dst, max(-cutoff, -1.) if real else -1.)
    if model.nsensordata:
        output_slot = cx.fields['sensordata'].slot
    else:
        empty = cx.temp(1, 1)
        cx.issue('fill', empty, empty, 0.)
        output_slot = empty.slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    count = len(names)
    cx.instructions['DMA'] += count + 1

    @nki.jit
    def kernel(positions=None, matrices=None, sites=None, frames=None, sensors=None):
        inputs = (positions, matrices, sites, frames, sensors)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        _ray_extra.execute_ops(slots, ops)
        output = nl.ndarray(shapes[output_slot], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[output_slot])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:count], input_names=names,
                        output_names=BINDING.writes if model.nsensordata else ('_empty',))


@dataclass
class _Scan(_conv.Kernel):
    beams: tuple = ()

    def batches(self, data):
        poses = {name: getattr(data, name) for name in self.reads}
        table = np.broadcast_to(np.asarray(self.beams, np.float32), (data.nenv, len(self.beams), 6))
        return super().batches(SimpleNamespace(nenv=data.nenv, **poses, beams=table))

    def simulate(self, data):
        shape = (data.nenv, len(self.beams))
        outputs = data.replace(ray_dist=np.empty(shape, data.dtype), ray_geomid=np.empty(shape, np.int32))
        return super().simulate(outputs)

    def query(self, data):
        result = self.simulate(data)
        return result.ray_dist, result.ray_geomid


def build_scan(model, pattern):
    pattern.validate(model)
    model = model.cast(np.float32)
    return model.cache((__name__, pattern), lambda: _build_scan(model, pattern))


def scan_leaf(model, pattern, binding):
    kernel = build_scan(model, pattern)
    names = (*kernel.input_names[:-1], binding.reads[-1])
    return _conv.Kernel(binding.segment, binding.reads, binding.writes, 1, kernel.instructions,
                        kernel.sbuf_peak, kernel.function, kernel.shapes, input_names=names)


def _build_scan(model, pattern):
    cx, names = _context(model, 1, SCAN)
    local = cx.temp(1, 6)
    distance, geomid = cx.fields['ray_dist'], cx.fields['ray_geomid']
    if model.ngeom:
        _trace(cx, model, pattern.site, local)
        _clip(cx, distance, pattern.minimum, pattern.maximum, True)
    else:
        for dst in (distance, geomid):
            cx.issue('fill', dst, dst, -1.)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    count, width = len(names), len(pattern.beams)
    source, travel, winner = local.slot, distance.slot, geomid.slot
    for engine in cx.instructions:
        cx.instructions[engine] *= width
    cx.instructions['DMA'] += count + 3*width

    @nki.jit
    def kernel(positions, matrices, sites, frames=None, beams=None):
        inputs = (positions, matrices, sites, frames, beams)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(count):
            nisa.dma_copy(dst=slots[index], src=inputs[index])
        distances = nl.ndarray((128, width), nl.float32, buffer=nl.shared_hbm)
        ids = nl.ndarray((128, width), nl.int32, buffer=nl.shared_hbm)

        def trace(column):
            nisa.dma_copy(dst=slots[source], src=inputs[count][:, nl.ds(column, 1), :])
            _ray_extra.execute_ops(slots, ops)
            nisa.dma_copy(dst=distances[:, nl.ds(column, 1)], src=slots[travel])
            nisa.dma_copy(dst=ids[:, nl.ds(column, 1)], src=slots[winner])

        nl.fori_loop(0, width, trace, unroll=False)
        return distances, ids

    inputs = (*shapes[:count], (128, width, 6))
    return _Scan(SCAN.segment, SCAN.reads, SCAN.writes, 1, cx.instructions, cx.peak, kernel, inputs,
                 input_names=(*names, 'beams'), beams=pattern.beams)
