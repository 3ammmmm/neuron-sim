"""One intermediate RK4 evaluation using the unconstrained forward kernels."""

from dataclasses import dataclass

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan
from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state

OPERATOR = Operator(
    name="rk4_smooth_stage",
    summary="Unconstrained acceleration of one intermediate RK4 stage from the step-start state and rates.",
    reference=(),
    kernel=("build", "SmoothStage"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

_STATE = ('qpos', 'qvel', 'act', 'time')
_RATES = ('position_rate', 'previous_qacc', 'previous_act_dot')


def _state_kernel(model, group, step):
    cx = _conv.Context(group)
    widths = (model.nq, model.nv, model.na, 1, model.nv, model.nv, model.na)
    tiles = tuple(cx.temp(1, width) for width in widths)
    state = _rk4_stage_state.emit(cx, model, *tiles, step)
    inputs = tuple(tile.slot for tile in tiles if tile.shape[1])
    outputs = tuple(tile.slot for tile in state if tile.shape[1])
    reads = tuple(name for name, width in zip(_STATE + _RATES, widths, strict=True) if width)
    writes = tuple(name for name, tile in zip(_STATE, state, strict=True) if tile.shape[1])
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(outputs)

    @nki.jit
    def intermediate(first, second, third, fourth, fifth, sixth=None, seventh=None):
        args = (first, second, third, fourth, fifth, sixth, seventh)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[-1] else None for shape in shapes]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _conv.execute_ops(slots, ops)
        results = []
        for slot in outputs:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel('rk4_stage_state', reads, writes, group, cx.instructions, cx.peak,
                        intermediate, tuple(shapes[slot] for slot in inputs))


@dataclass(frozen=True)
class SmoothStage:
    steps: tuple
    G: int

    def run(self, initial, position_rate, previous_qacc, previous_act_dot, *, launch=_conv.Kernel.simulate_batch):
        """Return only qacc_smooth. Host code packs lanes and forwards leaf outputs unchanged."""
        rates = dict(zip(_RATES, (position_rate, previous_qacc, previous_act_dot), strict=True))
        if initial.dtype != np.float32 or any(rate.dtype != np.float32 for rate in rates.values()):
            raise TypeError('smooth stage requires float32')
        for rate, field in zip(rates.values(), ('qvel', 'qvel', 'act'), strict=True):
            if rate.shape != getattr(initial, field).shape:
                raise ValueError(f'expected derivative shaped like {field}')
        batch = 128 * self.G
        chunks = []
        for start in range(0, initial.nenv, batch):
            indices = np.arange(start, start + batch)
            valid = min(batch, initial.nenv - start)
            indices[valid:] = start
            fields = {}
            for leaf in self.steps:
                args = []
                for name, shape in zip(leaf.reads if leaf.input_names is None else leaf.input_names,
                                       leaf.shapes, strict=True):
                    if name not in fields:
                        source = rates[name] if name in rates else getattr(initial, name)
                        fields[name] = source[indices]
                    args.append(fields[name].reshape(shape))
                result = launch(leaf, *args)
                names = leaf.writes if leaf.output_names is None else leaf.output_names
                fields.update(zip(names, result if isinstance(result, tuple) else (result,), strict=True))
            chunks.append(fields['qacc_smooth'].reshape(batch, -1)[:valid])
        return np.concatenate(chunks)


def build(m, G=1, *, stage=1):
    if stage not in (1, 2, 3) or type(G) is not int or G < 1:
        raise ValueError('expected intermediate stage 1..3 and positive integer G')

    def make():
        forward = plan.forward_steps(plan.build_plan(m))
        if not any(step.name == 'qacc <- qacc_smooth' for step in forward):
            raise ValueError('smooth stage requires unconstrained forward dynamics')
        leaves = [_state_kernel(m, G, m.opt.timestep * (1. if stage == 3 else .5))]
        for step in forward:
            if step.group == step.stage and step.name != 'camlight':
                leaves.append(ops.locate(step.name, 'kernel').build(m, G))
            if step.name == 'acceleration':
                break
        return SmoothStage(tuple(leaves), G)

    return m.cache((__name__, G, stage), make)
