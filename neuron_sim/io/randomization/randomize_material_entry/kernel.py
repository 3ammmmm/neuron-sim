"""One RK4-compatible leaf: material override geometry installation and candidate mixing."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.slots import contact_sensor_gather as gather
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.material.material_override_step import kernel as material_override_step
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.contact.core.contact_params import MIN_MU, make_contact_params
from neuron_sim.io.randomization.randomize_material_entry.static import BINDING, MATERIAL, topology


def _install(cx, model, source, group, slots):
    fields = cx.fields

    def constant(values, dtype=nl.int32):
        values = np.asarray(values).reshape(len(values), -1)
        tile = cx.temp(*values.shape, dtype)
        for row, components in enumerate(values):
            for col, value in enumerate(components):
                cell = tile.rows(row, 1).cols(col)
                cx.issue('fill', cell, cell, value.item())
        return tile

    fields['geom_source'] = constant(source)
    fields['group'] = constant(group)
    fields['source_env_ids'] = fields['current_env_ids'] = fields['env_ids'] = fields['randomize_env_ids']
    fields['applied'] = constant([1])
    fields['restore'] = fields['has_slot'] = constant([0])
    fields['slot_selected'] = constant([1] * slots)
    fields['slot_material'] = constant(np.zeros((slots, 2)), nl.float32)
    fields['geom_material'] = fields['base_geom_material'] = constant(np.zeros((model.ngeom, 2)), nl.float32)
    for name in MATERIAL:
        fields['source_' + name] = fields['randomize_' + name]
        fields[name] = fields['base_' + name] = constant(getattr(model, name), nl.float32)
    return material_override_step.emit(cx)[5:8]


def _mix(cx, mode, name, left, right):
    if name == 'geom_friction':
        if mode == 1:
            product = cx.binary('mul', left, right)
            positive = cx.binary('ge', product, 2.**-149)
            safe = cx.select(positive, product, 1.)
            return cx.binary('mul', product, emit_rsqrt(cx, safe))
        larger = cx.binary('greater', left, right)
        return cx.select(larger, right, left) if mode == 2 else cx.select(larger, left, right)
    mixed = cx.binary('add', left, right)
    cx.issue('scale', mixed, mixed, .5)
    if name == 'geom_solref':
        minimum = cx.select(cx.binary('greater', left, right), right, left)
        for side in (left, right):
            direct = cx.binary('le', side.cols(0), 0.)
            for col in range(2):
                cx.issue('copy_if', mixed.cols(col), minimum.cols(col), direct)
    return mixed


def _candidates(cx, model, tables, explicit):
    params = make_contact_params(model)
    first, second = params.geom.T
    results = []
    for name, table in zip(MATERIAL, tables, strict=True):
        left, right = (_conv.gather_static(cx, table, indices) for indices in (first, second))
        value = _mix(cx, model.opt.fricmix, name, left, right)
        for row, (geom1, geom2) in enumerate(params.geom):
            if model.geom_priority[geom1] != model.geom_priority[geom2]:
                winner = left if model.geom_priority[geom1] > model.geom_priority[geom2] else right
                cx.issue('copy', value.rows(row, 1), winner.rows(row, 1))
        if name == 'geom_friction':
            floor = cx.binary('fill', value, MIN_MU)
            clipped = cx.select(cx.binary('lt', value, MIN_MU), floor, value)
            value = cx.temp(len(explicit), 5)
            for col, axis in enumerate((0, 0, 1, 2, 2)):
                cx.issue('copy', value.cols(col), clipped.cols(axis))
        results.append(value)
    for index, pair in enumerate(explicit):
        if pair >= 0:
            for dest, values in zip(results, (params.friction, params.solref, params.solimp), strict=True):
                for col, value in enumerate(values[index]):
                    cell = dest.rows(index, 1).cols(col)
                    cx.issue('fill', cell, cell, float(value))
    return results


def build(model, G=1):
    source, group, slots, explicit = topology(model)
    count = make_contact_layout(model).ncon_max
    cx = _conv.Context(G)
    sizes = ((count, 1), (1, 1), (len(group), 3), (len(group), 2), (len(group), 5),
             (count, 5), (count, 2), (count, 5))
    for index, (name, size) in enumerate(zip(BINDING.reads, sizes, strict=True)):
        cx.fields[name] = cx.temp(*size, nl.int32 if index < 2 else nl.float32)
    tables = _install(cx, model, source, group, slots)
    candidates = _candidates(cx, model, tables, explicit)
    index = cx.fields['contact_cand']
    active = cx.binary('ge', index, 0)
    for name, values in zip(BINDING.writes, gather.emit(cx, active, index, *candidates), strict=True):
        for col in range(values.shape[1]):
            cx.issue('copy_if', cx.fields[name].cols(col), values.cols(col), active)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    outputs = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(sizes) + len(outputs)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError('randomized contact tables exceed SBUF capacity')

    @nki.jit
    def kernel(contact_cand, randomize_env_ids, randomize_geom_friction, randomize_geom_solref,
               randomize_geom_solimp, contact_friction, contact_solref, contact_solimp):
        args = (contact_cand, randomize_env_ids, randomize_geom_friction, randomize_geom_solref,
                randomize_geom_solimp, contact_friction, contact_solref, contact_solimp)
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(args)):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        gather.execute_ops(tiles, ops, material_override_step._lower)
        results = []
        for slot in outputs:
            output = nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[slot])
            results.append(output)
        return tuple(results)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                        kernel, shapes[:len(sizes)], tuple(map(np.dtype, types[:len(sizes)])),
                        BINDING.reads, BINDING.writes)
