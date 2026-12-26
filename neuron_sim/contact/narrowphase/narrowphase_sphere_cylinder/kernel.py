"""Fixed-slot sphere–cylinder candidates, without contact compaction."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.narrowphase.sphere_cylinder_contacts.kernel import emit_contacts
from neuron_sim.contact.narrowphase.narrowphase_plane_cylinder.kernel import _masked_write
from neuron_sim.contact.narrowphase.narrowphase_plane_ellipsoid.kernel import _standalone_sbuf
from neuron_sim.contact.narrowphase.narrowphase_sphere_cylinder.static import BINDING, tables


def emit(cx, model, constants=None):
    model = model.cast(np.float32)
    family = tables(model)
    if family is None:
        return
    start, pairs, margins, gaps = family
    for slot, (pair, margin, gap) in enumerate(zip(pairs, margins, gaps, strict=True), start):
        centers = _conv.gather_static(cx, cx.fields['geom_xpos'], pair)
        rotations = _conv.gather_static(cx, cx.fields['geom_xmat'], pair)
        valid, *record = emit_contacts(cx, centers, rotations, model.geom_size[pair], margin, gap)
        cx.release(centers)
        cx.release(rotations)
        for field, value, inactive in zip(BINDING.writes, record, (CONTACT_INACTIVE_DIST, 0., 0.), strict=True):
            dest = cx.fields[field].rows(slot, 1)
            _masked_write(cx, dest, value, valid, inactive)
            cx.release(value)
        cx.release(valid)


def _build(model, group):
    cx = _conv.Context(group)
    count = make_contact_layout(model).ncand
    shapes = dict(geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 9), cand_dist=(count, 1),
                  cand_pos=(count, 3), cand_frame=(count, 9))
    inputs = BINDING.reads if tables(model) is not None else BINDING.writes if count else ()
    for field in inputs:
        cx.fields[field] = cx.temp(*shapes[field])
    emit(cx, model)
    if count:
        outputs = BINDING.writes
    else:
        outputs = ('empty',)
        marker = cx.fields['empty'] = cx.temp(1, 1)
        cx.issue('fill', marker, marker, 0.)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    sizes, ops = tuple(cx.shapes), tuple(cx.ops)
    ninputs = len(inputs)
    cx.instructions['DMA'] += ninputs + len(outputs)

    @nki.jit
    def kernel(first=None, second=None, third=None, fourth=None, fifth=None):
        args = (first, second, third, fourth, fifth)
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in sizes]
        for index in range(ninputs):
            nisa.dma_copy(dst=tiles[index], src=args[index])
        _conv.execute_ops(tiles, ops)
        result = []
        for index in destinations:
            out = nl.ndarray(sizes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, _standalone_sbuf(cx),
                        kernel, sizes[:ninputs], input_names=inputs, output_names=outputs)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
