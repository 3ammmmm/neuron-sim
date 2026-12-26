# Copyright 2021 DeepMind Technologies Limited
# Copyright 2024 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c, src/engine/engine_collision_gjk.c (MuJoCo 4.1.0).
# Changes: C -> NumPy, explicit environment axis, static loops; specialized simplex, EPA and edge clipping.
"""Compose native CCD and its five-slot write in one resident operation stream."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.contact.narrowphase import capsule_cylinder_five_slots as writer
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.narrowphase import native_capsule_cylinder_pair as pair
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="native_capsule_cylinder_candidates",
    summary="Native capsule-cylinder contacts written into a five-slot candidate interval.",
    reference=(),
    kernel=("build", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, geom_xpos, geom_xmat, geom_size, cand_dist, cand_pos, cand_frame, interval, **options):
    """Borrow capsule-first poses and update only interval=(start, 5); lower with pair.execute_ops."""
    valid, dist, pos, frame = pair.emit(cx, geom_xpos, geom_xmat, geom_size, **options)
    flags = cx.temp(*valid.shape)
    cx.issue('copy', flags, valid)
    cx.release(valid)
    count = cx.temp(1, 1)
    cx.issue('copy', count, flags.rows(0, 1))
    for row in range(1, flags.shape[0]):
        cx.issue('add', count, count, flags.rows(row, 1))
    writer.emit(cx, cand_dist, cand_pos, cand_frame, interval, count, flags, dist, pos, frame)
    for tile in (count, flags, dist, pos, frame):
        cx.release(tile)


def build(m=None, G=1, *, geom_size, capacity, interval, **options):
    """Standalone replay wrapper. The only dynamic inputs are poses and candidate tables."""
    cx = _conv.Context(G)
    pos, mat = cx.temp(2, 3), cx.temp(2, 9)
    tables = tuple(cx.temp(capacity, cols) for cols in (1, 3, 9))
    emit(cx, pos, mat, geom_size, *tables, interval, **options)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(geom_xpos, geom_xmat, cand_dist, cand_pos, cand_frame):
        slots = [nl.ndarray(shape, types[idx], buffer=nl.sbuf) for idx, shape in enumerate(shapes)]
        for idx, field in enumerate((geom_xpos, geom_xmat, cand_dist, cand_pos, cand_frame)):
            nisa.dma_copy(dst=slots[idx], src=field)
        pair.execute_ops(slots, ops)
        outputs = []
        for port in (2, 3, 4):
            field = nl.ndarray(shapes[port], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=field, src=slots[port])
            outputs.append(field)
        return tuple(outputs)

    fields = ('cand_dist', 'cand_pos', 'cand_frame')
    cx.instructions['DMA'] += 8
    return _conv.Kernel('_native_capsule_cylinder_candidates', ('geom_xpos', 'geom_xmat', *fields), fields,
                        G, cx.instructions, cx.peak, kernel, shapes[:5])
