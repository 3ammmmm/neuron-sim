# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: sum batched body wrenches; resident float32 vector addition.
"""NKI counterpart of the four-source external wrench sum."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="postconstraint_ext_sum",
    summary="Sum the contact, equality, tendon and user external wrenches of each body.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = Binding('_postconstraint_ext_sum', ('contact', 'equality', 'tendon', 'user'), ('cfrc_ext',))


def emit(cx, contact, equality, tendon, user):
    """Borrow four resident torque:force tiles about the same root COM; return an owned sum."""
    cfrc_ext = cx.binary('add', user, contact)
    cx.issue('add', cfrc_ext, cfrc_ext, equality)
    cx.issue('add', cfrc_ext, cfrc_ext, tendon)
    return cfrc_ext


def _build(model, group):
    cx = _conv.Context(group)
    sources = [cx.temp(model.nbody, 6) for _ in BINDING.reads]
    dst = emit(cx, *sources).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sources) + 1

    @nki.jit
    def kernel(contact, equality, tendon, user):
        inputs = (contact, equality, tendon, user)
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index in range(len(inputs)):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        _conv.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[dst])
        return output

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                        cx.peak, kernel, shapes[:len(sources)])


def build(model, G=1):
    return model.cache((__name__, G), lambda: _build(model, G))
