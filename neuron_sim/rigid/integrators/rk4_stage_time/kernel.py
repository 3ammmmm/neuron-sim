# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: static stage, resident time tile.
"""Derivative clock for one RK4 stage; never advances the step-start state."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('_rk4_stage_time', ('time',), ('stage_time',))


def emit(cx, time, timestep, stage):
    """Return a fresh scalar tile per environment, always reading step-start time."""
    if time.shape != (1, 1):
        raise ValueError('expected a scalar time tile per environment')
    if type(stage) is not int or stage not in range(4):
        raise ValueError('RK4 stage must be a static integer from 0 to 3')
    if stage == 0:
        return cx.binary('copy', time)
    offset = float(timestep) * (0.5 if stage in (1, 2) else 1.0)
    return cx.binary('offset', time, offset)


def build(m, G=1, *, stage=0):
    """Wrap the resident emitter for standalone launches; stage_time is a tensor port."""
    cx = _conv.Context(G)
    start = cx.temp(1, 1)
    result = emit(cx, start, m.opt.timestep, stage).slot
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += 2

    @nki.jit
    def kernel(time):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=time)
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[result])
        return out

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:1])
