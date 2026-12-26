# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: compose four smooth stages.
"""Static forward expansion and batch bindings for the three remaining RK4 stages."""

from dataclasses import dataclass
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import plan
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.rigid.integrators import rk4_finish_state as _rk4_finish_state, rk4_smooth_stage as _rk4_smooth_stage
from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
from neuron_sim.primitives.prim_recip import emit_div
from neuron_sim.rigid.integrators.integrate_rk4.static import BINDING, stage_model
from neuron_sim.types import JointType

OPERATOR = Operator(
    name="rk4_plan",
    summary="Expand the forward pass and bind batches for the three remaining RK4 stages.",
    reference=(),
    kernel=("build", "STATE", "RATES", "Integration", "stage_kernels"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

STATE = ('qpos', 'qvel', 'act', 'time')
RATES = ('position_rate', 'previous_qacc', 'previous_act_dot')


def _leaf(name, cx, ports, outputs):
    inputs = [(field, tile.slot) for field, tile in ports if tile.shape[1]]
    writes = [(field, tile.slot) for field, tile in outputs if tile.shape[1]]
    reads, sources = zip(*inputs, strict=True)
    names, destinations = zip(*writes, strict=True)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(inputs) + len(writes)

    @nki.jit
    def kernel(first, second, third, fourth=None, fifth=None, sixth=None, seventh=None):
        args = (first, second, third, fourth, fifth, sixth, seventh)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[-1] else None for shape in shapes]
        for index, slot in enumerate(sources):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _conv.execute_ops(slots, ops)
        result = []
        for slot in destinations:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel(name, reads, names, cx.G, cx.instructions, cx.peak, kernel,
                        tuple(shapes[slot] for slot in sources))


def _finish(model, group):
    cx = _conv.Context(group)
    state = tuple(cx.temp(1, width) for width in (model.nq, model.nv, model.na, 1))
    rates = tuple(cx.temp(4, width) for width in (model.nv, model.nv, model.na))
    result = _rk4_finish_state.emit(cx, model, *state[:3], *rates)
    clock = _rk4_stage_time.emit(cx, state[3], model.opt.timestep, 3)
    return _leaf('rk4_finish', cx, zip(STATE + RATES, state + rates, strict=True),
                 zip(STATE, (*result, clock), strict=True))


def _rotation_rate(cx, initial, current, velocity):
    """Inverse right Jacobian: v + h*(u cross v) + (1-h*cot(h))*u cross (u cross v).

    u and signed half-angle h describe the principal relative rotation.
    """
    inverse = _math.emit_quat_inv(cx, initial)
    relative = _math.emit_quat_mul(cx, inverse, current)
    axis, sine = _math.emit_normalize3(cx, relative.cols(1, 3))
    cosine = cx.binary('abs', relative.cols(0))
    half = _math.emit_atan2(cx, sine, cosine)
    small = cx.binary('lt', sine, 1.e-3)
    safe = cx.select(small, cosine, sine)
    product = cx.binary('mul', half, cosine)
    ratio = emit_div(cx, product, safe)
    cx.issue('neg', ratio, ratio)
    cx.issue('offset', ratio, ratio, 1.)
    series = cx.binary('mul', half, half)
    cx.issue('scale', series, series, 1. / 3.)
    cx.issue('copy_if', ratio, series, small)
    negative = cx.binary('lt', relative.cols(0), 0.)
    flipped = cx.binary('neg', half)
    cx.issue('copy_if', half, flipped, negative)
    cross = _math.emit_cross(cx, axis, velocity)
    double_cross = _math.emit_cross(cx, axis, cross)
    linear = _math.emit_scale_add(cx, velocity, half, cross)
    result = _math.emit_scale_add(cx, linear, ratio, double_cross)
    for tile in (inverse, relative, axis, sine, cosine, half, small, safe, product, ratio,
                 series, negative, flipped, cross, double_cross, linear):
        cx.release(tile)
    return result


def _position_rate(model, group):
    rotations = []
    for kind, pos, dof in zip(model.jnt_type, model.jnt_qposadr, model.jnt_dofadr, strict=True):
        if kind in (JointType.BALL, JointType.FREE):
            offset = 3 if kind == JointType.FREE else 0
            rotations.append((int(pos) + offset, int(dof) + offset))
    if not rotations:
        return None
    cx = _conv.Context(group)
    initial, current, velocity = (cx.temp(1, width) for width in (model.nq, model.nq, model.nv))
    rate = cx.binary('copy', velocity)
    for pos, dof in rotations:
        angular = _rotation_rate(cx, initial.cols(pos, 4), current.cols(pos, 4), velocity.cols(dof, 3))
        cx.issue('copy', rate.cols(dof, 3), angular)
        cx.release(angular)
    return _leaf('rk4_position_rate', cx, (('initial_qpos', initial), ('qpos', current), ('qvel', velocity)),
                 (('position_rate', rate),))


def _inputs(leaf):
    return leaf.reads if leaf.input_names is None else leaf.input_names


def _outputs(leaf):
    return leaf.writes if leaf.output_names is None else leaf.output_names




@dataclass(frozen=True)
class Integration(_conv.LocalPlan):
    G: int
    sbuf_peak: int
    segment = BINDING.segment
    reads = BINDING.reads
    writes = BINDING.writes


def _bind(leaf, data, launch, **ports):
    """Pack named auxiliary ports exactly like Data fields and trim physical output lanes."""
    names = _inputs(leaf)
    inputs = {key: ports[key] if key in ports else getattr(data, key) for key in names}
    chunks = {key: [] for key in _outputs(leaf)}
    for args in leaf.batches(SimpleNamespace(nenv=data.nenv, **inputs)):
        outputs = launch(leaf, *args)
        for key, value in zip(chunks, outputs if isinstance(outputs, tuple) else (outputs,), strict=True):
            target = data.qvel if key == 'position_rate' else getattr(data, key)
            chunks[key].append(value.reshape(128 * leaf.G, *target.shape[1:]).astype(target.dtype, copy=False))
    return {key: np.concatenate(parts)[:data.nenv] for key, parts in chunks.items()}


def stage_kernels(model, group, scalar):
    half, full = (_rk4_smooth_stage._state_kernel(model, group, model.opt.timestep * fraction)
                  for fraction in (.5, 1.))
    rotation = _position_rate(model, group)
    finish = _finish(scalar, group)
    return half, full, rotation, finish


def build(model, group, scalar, commit):
    dynamics = stage_model(model)
    half, full, rotation, finish = stage_kernels(model, group, scalar)
    peak = max(leaf.sbuf_peak for leaf in (half, full, rotation, finish, commit) if leaf is not None)
    forward = []
    for step in plan.forward_steps(plan.build_plan(dynamics)):
        if step.kind != 'segment':
            forward.append(step)
            continue
        module = ops.locate(step.name, 'kernel')
        leaf = module.build(dynamics, group)
        forward.append(leaf)
        peak = max(peak, leaf.sbuf_peak if hasattr(leaf, 'sbuf_peak') else module.sbuf_bytes(dynamics, group))
    if peak > _conv.CAPACITY:
        raise _conv.CapacityError(f'{peak} bytes/partition exceeds {_conv.CAPACITY}')

    def run(initial, launch):
        if not initial.nenv:
            return initial
        history = [(initial.qvel, initial.qacc, initial.act_dot)]
        current = initial
        for stage in (half, half, full):
            rates = dict(zip(RATES, history[-1], strict=True))
            current = current.replace(**_bind(stage, initial, launch, **rates))
            tangent = current.qvel if rotation is None else _bind(
                rotation, current, launch, initial_qpos=initial.qpos)['position_rate']
            for leaf in forward:
                if isinstance(leaf, plan.Step):
                    if leaf.kind == 'copy':
                        target, source = leaf.name.split(' <- ')
                        current = current.replace(**{target: getattr(current, source)})
                    else:
                        current = current.replace(**{leaf.name: np.zeros_like(getattr(current, leaf.name))})
                elif isinstance(leaf, _conv.LocalPlan):
                    current = leaf.run(current, launch)
                else:
                    current = current.replace(**_bind(leaf, current, launch))
            history.append((tangent, current.qacc, current.act_dot))
        rates = {name: np.stack(rows, axis=1)
                 for name, rows in zip(RATES, zip(*history, strict=True), strict=True)}
        state = _bind(finish, initial, launch, **rates)
        if 'actuator_length' in commit.reads:
            state['actuator_length'] = initial.actuator_length
        final = current.replace(**state)
        return final.replace(**_bind(commit, final, launch, **rates))

    return Integration(run, group, peak)
