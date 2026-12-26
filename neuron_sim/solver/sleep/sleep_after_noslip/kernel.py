"""Correct reduced velocities and commit maximal-coordinate history in one launch."""

from math import prod

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.flags import bit
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
from neuron_sim.solver.sleep.island_sleep_update import kernel as island_sleep_update
from neuron_sim.solver.noslip.noslip_step import kernel as noslip_step
from neuron_sim.solver.sleep.sleep_bridge import kernel as sleep_bridge
from neuron_sim.solver.sleep.sleep_step import kernel as sleep_step
from neuron_sim.solver.sleep.sleep_island_remap import kernel as remap
from neuron_sim.solver.sleep.sleep_after_noslip.static import BINDING, FIELDS, SOLVE_READS, SOLVE_WRITES


def _held(cx, flags, reset):
    bad = sleep_step._mask(cx, 'mask_bits', flags, 1 << bit('BAD_STATE'))
    return sleep_step._mask(cx, 'ge', cx.binary('add', bad, reset), 1.)


def emit(cx, model, constants=()):
    fields = cx.fields
    solve = {name: fields['solve_' + name] for name in SOLVE_READS}
    cx.fields = solve
    for name in SOLVE_WRITES:
        source = solve[name]
        if all(source.shape):
            solve[name] = cx.temp(*source.shape, cx.dtypes[source.slot])
            cx.issue('copy', solve[name], source)
    noslip_step.emit(cx, model.solve)
    euler_start = len(cx.ops)
    solve['qacc_warmstart'] = cx.temp(model.solve.nv, 1)
    integrate_euler.emit(cx, model.solve)
    projection_start = len(cx.ops)
    projected = _matvec.emit_jv(cx, fields['body_jacobian'], solve['qvel'])
    twist = cx.temp(model.nbody, 6)
    cx.instructions['Vector'] += 1
    motion_start = len(cx.ops)
    cx.fields = fields
    incoming, reset = fields['qvel'], fields['reset']
    live = sleep_step._mask(cx, 'lt', _held(cx, fields['flags'], reset), 1)
    update = sleep_step._mask(cx, 'mul_rows', fields['mapped'], live)
    for name in ('fixed', 'sleeping'):
        cx.issue('mul', update, update, cx.binary('lt', fields[name], 1))
    fields['qvel'] = remap._issue(cx, 'overwrite', cx.binary('copy', incoming), twist, update)
    cx.release(projected)
    cx.release(twist)
    stages = sleep_step.emit(cx, model, constants)
    held = _held(cx, fields['flags'], reset)
    remap._issue(cx, 'overwrite', fields['qvel'], incoming, held)
    for name in SOLVE_WRITES:
        if all(solve[name].shape):
            port = 'solve_' + name
            fields[port] = remap._issue(cx, 'overwrite', solve[name], fields[port], held)
    return (euler_start, projection_start, motion_start, *stages), projected.slot, twist.slot


def build(m, G=1):
    if hasattr(m, 'cache'):
        return m.cache((__name__, G), lambda: _build(m, G))
    return _build(m, G)


def _build(model, group):
    if np.float32(model.dt) != np.float32(model.solve.opt.timestep):
        raise ValueError('solve and sleep timesteps must match')
    params = np.asarray([model.dt, model.linear_threshold, model.angular_threshold, model.sleep_duration], np.float32)
    if not np.isfinite(params).all() or params[0] <= 0 or min(params[1:]) < 0:
        raise ValueError('expected positive dt and nonnegative finite sleep parameters')
    cx = _conv.Context(group)
    specs = {spec.name: spec for spec in FIELDS}
    for name in BINDING.reads:
        spec = specs[name]
        shape = field_shapes(spec, model)[0] or (1,)
        if name == 'body_jacobian':
            shape = (6 * model.nbody, model.solve.nv)
        if prod(shape) or name.startswith('solve_') or name == 'body_jacobian':
            dtype = nl.float32 if spec.kind == 'real' else nl.int32
            cx.fields[name] = cx.temp(shape[0], prod(shape[1:]), dtype)
    reads = tuple(name for name, tile in cx.fields.items() if all(tile.shape))
    sources = tuple(cx.fields[name].slot for name in reads)
    cuts, projected, twist = emit(cx, model)
    streams = tuple(tuple(cx.ops[start:end]) for start, end in zip((0, *cuts), (*cuts, len(cx.ops)), strict=True))
    friction, euler, projection, motion, graph, decision, commit = streams
    writes = tuple(name for name in BINDING.writes if all(cx.fields[name].shape))
    targets = tuple(cx.fields[name].slot for name in writes)
    shapes, types = tuple(cx.shapes), tuple(cx.dtypes)
    cx.instructions['DMA'] = len(sources) + len(targets)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    @nki.jit
    def kernel(port0, port1=None, port2=None, port3=None, port4=None, port5=None, port6=None, port7=None,
               port8=None, port9=None, port10=None, port11=None, port12=None, port13=None, port14=None,
               port15=None, port16=None, port17=None, port18=None, port19=None, port20=None, port21=None,
               port22=None, port23=None, port24=None, port25=None, port26=None, port27=None, port28=None,
               port29=None, port30=None, port31=None, port32=None, port33=None, port34=None, port35=None,
               port36=None, port37=None, port38=None, port39=None, port40=None, port41=None, port42=None,
               port43=None, port44=None):
        args = (port0, port1, port2, port3, port4, port5, port6, port7, port8, port9, port10, port11,
                port12, port13, port14, port15, port16, port17, port18, port19, port20, port21, port22,
                port23, port24, port25, port26, port27, port28, port29, port30, port31, port32, port33,
                port34, port35, port36, port37, port38, port39, port40, port41, port42, port43, port44)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) if all(shape) else None
                 for index, shape in enumerate(shapes)]
        for position, index in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=args[position])
        noslip_step._lower(slots, friction)
        _conv.execute_ops(slots, euler)
        _matvec.execute_ops(slots, projection)
        nisa.tensor_copy(dst=slots[twist], src=slots[projected].reshape(shapes[twist]), engine=nisa.vector_engine)
        remap.execute_ops(slots, motion)
        sleep_bridge._execute(slots, graph)
        island_sleep_update.execute_ops(slots, decision)
        remap.execute_ops(slots, commit)
        results = []
        for index in targets:
            output = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    dtypes = tuple(np.float32 if types[index] == nl.float32 else np.int32 for index in sources)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.slot_bytes,
                        kernel, tuple(shapes[index] for index in sources), dtypes, reads, writes)
