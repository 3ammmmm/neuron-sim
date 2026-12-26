"""Child plan for one camera-local batch of logical raster images."""

from dataclasses import replace
from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_render import _hw
from neuron_sim.runtime import conv as _conv
from neuron_sim.render.texture.render_texture_step import kernel as render_texture_step
from neuron_sim.render.texture.texture_sample import kernel as texture_sample
from neuron_sim.runtime.resident_plan import Plan, Stage, Tensor
from neuron_sim.render.texture.render_texture_step.static import BINDING

OPERATOR = Operator(
    name="render_texture_resident",
    summary="Child plan that textures one camera-local batch of logical raster images.",
    reference=(),
    kernel=("build", "emit", "from_raster", "stage"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)


def emit(cx, model, table, geom, valid):
    """Map scene geoms to descriptor rows: miss -1, bare 0, material m at m+1."""
    address = cx.temp(*geom.shape, nl.uint32)
    cx.ops.append(('clamp', address.ref(), geom.ref(), float(model.ngeom - 1)))
    cx.instructions['Vector'] += 1
    material = cx.temp(*geom.shape, nl.int32)
    cx.ops.append(('lookup', material.ref(), table.ref(), address.ref()))
    cx.instructions['GpSimd'] += 1
    cx.release(address)
    hit = cx.binary('ge', geom, 0.)
    inside = cx.binary('lt', geom, float(model.ngeom))
    cx.issue('mul', hit, hit, inside)
    cx.issue('mul', hit, hit, valid)
    cx.release(inside)
    row = cx.temp(*geom.shape, nl.int32)
    cx.issue('offset', row, material, 1.)
    cx.release(material)
    result = cx.temp(*geom.shape, nl.int32)
    cx.issue('fill', result, result, -1.)
    cx.issue('copy_if', result, row, hit)
    cx.release(row)
    cx.release(hit)
    return result


def _index_kernel(model, size):
    cx = _conv.Context(1)
    table = cx.temp(1, model.ngeom, nl.int32)
    blocks = []
    for start in range(0, size, render_texture_step.BLOCK):
        stop = min(size, start + render_texture_step.BLOCK)
        geom, valid = (cx.temp(stop - start, 1, nl.int32) for _ in range(2))
        offset = len(cx.ops)
        result = emit(cx, model, table, geom, valid)
        blocks.append((start, stop, geom.slot, valid.slot, result.slot, tuple(cx.ops[offset:])))
        for tile in (geom, valid, result):
            cx.release(tile)
    cx.instructions['DMA'] = 1 + 3 * len(blocks)
    shapes, dtypes = tuple(cx.shapes), tuple(cx.dtypes)
    frame = (128, 1, size, 1)
    table_slot = table.slot

    @nki.jit
    def kernel(raster_geomid, raster_valid, geom_matid):
        slots = [nl.ndarray(shapes[index], dtypes[index], buffer=nl.sbuf) for index in range(len(shapes))]
        nisa.dma_copy(dst=slots[table_slot], src=geom_matid)
        output = nl.ndarray(frame, nl.int32, buffer=nl.shared_hbm)
        for start, stop, ids, mask, dst, ops in blocks:
            nisa.dma_copy(dst=slots[ids], src=raster_geomid[:, :, start:stop, :])
            nisa.dma_copy(dst=slots[mask], src=raster_valid[:, :, start:stop, :])
            texture_sample._execute(slots, ops)
            nisa.dma_copy(dst=output[:, :, start:stop, :], src=slots[dst])
        return output

    return _conv.Kernel('texture_material_index', ('raster_geomid', 'raster_valid', 'geom_matid'),
                        ('texture_row',), 1, cx.instructions, cx.peak, kernel,
                        (frame, frame, shapes[table_slot]), (np.int32,) * 3)


def _plan(model):
    image = (int(model.ncam), *_hw(model))
    if not prod(image) or model.ngeom < 1:
        raise ValueError('expected a nonempty camera batch and geom table')
    ids = Tensor(image, np.int32)
    uv = Tensor((*image, 2))
    materials = Tensor((int(model.ngeom),), np.int32)
    index = _index_kernel(model, prod(image))
    rows = np.arange(-1, model.nmat, dtype=np.int32)
    atlas = replace(model, sizes={**model.sizes, 'ngeom': len(rows)},
                    arrays={**model.arrays, 'geom_matid': rows})
    sample = render_texture_step.build(atlas)
    lookup = Stage('material', index, {name: name for name in index.reads}, {'texture_row': 'row'},
                   auxiliary={'raster_valid': ids, 'geom_matid': materials, 'texture_row': ids})
    shade = Stage('sample', sample, {'raster_geomid': 'row', 'raster_uv': 'raster_uv', 'raster_rgb': 'raster_rgb'},
                  {'raster_rgb': 'sampled'}, model=atlas, auxiliary={'raster_uv': uv})
    return Plan({'raster_geomid': ids, 'raster_valid': ids, 'geom_matid': materials,
                 'raster_uv': uv, 'raster_rgb': Tensor((*image, 3))},
                {'row': ids, 'sampled': 'raster_rgb'}, (lookup, shade), {BINDING.writes[0]: 'sampled'})


def build(model) -> Plan:
    """Consume current logical images and a per-environment scene-geom -> material table.

    Validity is int32 0/1. UV is final local (u,v), not a public raster field.
    The parent supplies these private versions; only the new RGB is exported.
    """
    return model.cache(__name__, lambda: _plan(model))


def from_raster(model):
    """Derive the private hit mask from the same resident raster version as the lookup."""
    child = build(model)
    ids = child.inputs['raster_geomid']
    size = prod(ids.shape)
    shape = (128, size)
    width = min(size, render_texture_step.BLOCK)

    @nki.jit
    def mask(raster_geomid):
        valid = nl.ndarray(shape, nl.int32, buffer=nl.shared_hbm)
        for start in range(0, size, width):
            stop = min(start + width, size)
            geom = nl.ndarray((128, stop - start), nl.int32, buffer=nl.sbuf)
            hit = nl.ndarray((128, stop - start), nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=geom, src=raster_geomid[:, start:stop])
            nisa.tensor_scalar(dst=hit, data=geom, op0=nl.greater_equal, operand0=0)
            nisa.dma_copy(dst=valid[:, start:stop], src=hit)
        return valid

    blocks = (size + width - 1) // width
    kernel = _conv.Kernel('texture_valid', ('raster_geomid',), ('raster_valid',), 1,
                          {'DMA': 2 * blocks, 'Vector': blocks}, 2 * width * np.dtype(np.int32).itemsize,
                          mask, (shape,), (np.int32,))
    validity = Stage('valid', kernel, {'raster_geomid': 'raster_geomid'}, {'raster_valid': 'valid'},
                     auxiliary={'raster_valid': ids})
    texture = stage(model, 'texture', geomid='raster_geomid', valid='valid', uv='raster_uv',
                    base='raster_rgb', geom_matid='geom_matid', output='sampled')
    inputs = {name: spec for name, spec in child.inputs.items() if name != 'raster_valid'}
    return Plan(inputs, {'valid': ids, 'sampled': 'raster_rgb'}, (validity, texture), {'raster_rgb': 'sampled'})


def stage(model, name, *, geomid, valid, uv, base, geom_matid, output) -> Stage:
    """Bind one local camera model to distinct parent SSA versions in camera order."""
    inputs = {'raster_geomid': geomid, 'raster_valid': valid, 'raster_uv': uv,
              'raster_rgb': base, 'geom_matid': geom_matid}
    if len(set(inputs.values()) | {output}) != len(inputs) + 1:
        raise ValueError('texture ports require distinct versions')
    return Stage(name, build(model), inputs, {'raster_rgb': output}, model=model)
