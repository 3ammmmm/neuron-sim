# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_sensor.c (MuJoCo 4.1.0).
"""TOUCH uses contact slots as ray columns, independently for each environment."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.primitives.ray_extra import kernel as _ray_extra
from neuron_sim.primitives.ray_prim import kernel as _ray_prim
from neuron_sim.sensors.core.sensor import kernel as _sensor
from neuron_sim.render.core.ray import kernel as ray
from neuron_sim.primitives.prim_rsqrt import emit_normalize3
from neuron_sim.sensors.core.sensor.static import table
from neuron_sim.sensors.core.touch_sensor.static import BINDING, normal_rows
from neuron_sim.types import DisableBit, GeomType

_INTERSECT = {
    GeomType.BOX: _ray_prim.emit_ray_box_hit,
    GeomType.SPHERE: _ray_prim.emit_ray_sphere_hit,
    GeomType.CAPSULE: _ray_prim.emit_ray_capsule_hit,
    GeomType.ELLIPSOID: _ray_prim.emit_ray_ellipsoid_hit,
    GeomType.CYLINDER: _ray_extra.emit_ray_cylinder_hit,
}


def _normals(cx, rows):
    force = cx.temp(len(rows), 1)
    normal = cx.temp(len(rows), 3)
    for index, (slot, start, width) in enumerate(rows):
        work = _ray_extra._Math(cx)
        total = work.op('copy', cx.fields['efc_force'].rows(start, 1))
        for offset in range(1, width):
            cx.issue('add', total, total, cx.fields['efc_force'].rows(start + offset, 1))
        valid = work.op('ge', cx.fields['contact_cand'].rows(slot, 1), 0)
        valid = work.select(cx.fields['efc_active'].rows(start, 1), valid, 0.)
        positive = work.op('greater', total, work.const(total, 0))
        cx.issue('copy', force.rows(index, 1), work.select(work.all(valid, positive), total, 0.))
        cx.issue('copy', normal.rows(index, 1), cx.fields['contact_frame'].rows(slot, 1).cols(0, 3))
        work.finish()
    scaled = _math._scale(cx, force, normal)
    direction, length = emit_normalize3(cx, scaled)
    _math._release(cx, scaled, length, normal)
    return force, direction


def _site(cx, model, site, rows, force, direction, output):
    body = model.site_bodyid[site]
    first, count = int(model.body_geomadr[body]), int(model.body_geomnum[body])
    if not count:
        return
    point, vector = (cx.temp(3, len(rows)) for _ in range(2))
    weights = cx.temp(1, len(rows))
    for index, (slot, _, _) in enumerate(rows):
        work = _ray_extra._Math(cx)
        pair = cx.fields['contact_geom'].rows(slot, 1)
        owners = work.all(work.op('ge', pair, first), work.op('lt', pair, first + count))
        either = work.op('add', owners.cols(0), owners.cols(1))
        valid = work.all(either, work.op('ge', pair.cols(0), 0), work.op('ge', pair.cols(1), 0))
        cx.issue('copy', weights.cols(index), work.select(valid, force.rows(index, 1), 0.))
        sign = work.op('offset', work.op('scale', owners.cols(1), -2.), 1.)
        oriented = work.keep(_math._scale(cx, sign, direction.rows(index, 1)))
        local, axis = ray._local(work, (site,), cx.fields['site_xpos'], cx.fields['site_xmat'],
                                 cx.fields['contact_pos'].rows(slot, 1), oriented)
        cx.issue('copy', point.cols(index), local)
        cx.issue('copy', vector.cols(index), axis)
        work.finish()
    intersect = _INTERSECT[model.site_type[site]]
    sizes = np.broadcast_to(model.site_size[site], (len(rows), 3))
    hit, distance = intersect(cx, point, vector, sizes)
    cx.issue('mul', weights, weights, hit)
    cx.issue('sum_cols', output, weights)
    _math._release(cx, point, vector, weights, hit, distance)


def emit(cx, model, constants):
    layout = table(model, BINDING.sensor_types, 3)
    if model.opt.disableflags & DisableBit.SENSOR or not len(layout.address):
        return
    values = cx.temp(len(layout.address), 1)
    cx.issue('fill', values, values, 0.)
    rows = tuple(normal_rows(model))
    if rows:
        force, direction = _normals(cx, rows)
        for index, site in enumerate(layout.sensor_objid):
            _site(cx, model, int(site), rows, force, direction, values.rows(index, 1))
        _math._release(cx, force, direction)
    _sensor.emit_cutoff(cx, layout, values)
    _sensor.emit_put(cx, layout, values)
    cx.release(values)


def _build(model, group):
    cx = ray._RayContext(group)
    slots = make_contact_layout(model).ncon_max
    rows = make_constraint_layout(model).nefc_max
    sizes = ((model.nsensordata, 1), (model.nsite, 3), (model.nsite, 9), (slots, 1), (slots, 2),
             (slots, 3), (slots, 9), (rows, 1), (rows, 1))
    types = []
    for name, (count, width) in zip(BINDING.reads, sizes, strict=True):
        if count and (name == 'sensordata' or (slots and rows)):
            integer = name in ('contact_cand', 'contact_geom', 'efc_active')
            cx.fields[name] = cx.temp(count, width, nl.int32 if integer else nl.float32)
            types.append(np.int32 if integer else np.float32)
    inputs = tuple(cx.fields)
    emit(cx, model, {})
    if model.nsensordata:
        output = cx.fields['sensordata'].slot
    else:
        empty = cx.temp(1, 1)
        cx.issue('fill', empty, empty, 0.)
        output = empty.slot
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + 1

    @nki.jit
    def touch(data=None, center=None, rotation=None, candidate=None, geom=None, pos=None, frame=None,
              active=None, force=None):
        args = (data, center, rotation, candidate, geom, pos, frame, active, force)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        _ray_extra.execute_ops(tiles, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[output])
        return result

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        touch, shapes[:len(inputs)], tuple(types), input_names=inputs,
                        output_names=BINDING.writes if model.nsensordata else ('_empty',))


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m.cast(np.float32), G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
