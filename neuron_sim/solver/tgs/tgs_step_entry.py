"""One assembled TGS frame. The exit is maximal-coordinate, not generalized Data."""

from dataclasses import dataclass
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.contact.convex_ccd.convex import kernel as _convex
from neuron_sim.primitives.vector_math import kernel as _math
from neuron_sim.solver.tgs.tgs_contact_joint import kernel as mixed
from neuron_sim.solver.tgs.tgs_contact_step import kernel as contact
from neuron_sim.solver.core import iterative_step_state as exchange
from neuron_sim.types import Binding, ConstraintType

OPERATOR = Operator(
    name="tgs_step_entry",
    summary="One assembled TGS frame with a maximal-coordinate exit and its substep trace.",
    reference=(),
    kernel=("build", "BINDING", "StepKernel", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

_EXIT = ('entry', 'end', 'xpos', 'xquat', 'cvel')
BINDING = Binding('tgs_step_entry', exchange.BINDING.reads, (*_EXIT, 'trace'))
_CONTACT_TRACE = dict(arm=(2, 3), gap=(), bounce=(), target=(), impulse=(3,),
                      xpos=(3,), xquat=(4,), linear=(3,), angular=(3,))


def _permute(args, names, order, mask):
    if order is None:
        return
    shape = args[mask].shape
    order = np.broadcast_to(order, shape)
    rows = np.broadcast_to(np.arange(shape[1]), shape)
    env = np.arange(shape[0])[:, None]
    if order.dtype.kind not in 'iu' or not np.array_equal(order[env, np.argsort(order)], rows):
        raise ValueError('expected a row permutation per environment')
    index = env, order
    for name in names:
        if name in args:
            args[name] = args[name][index]


@dataclass
class StepKernel(_conv.Kernel):
    model: object = None
    substeps: int = 1
    iterations: int = 1
    joints: bool = False

    def prepare(self, data, *, restitution=0, threshold=0, contact_order=None, joint_order=None):
        """IterativeStepState owns the input snapshot. Permute whole rows only after source validation."""
        if data.dtype != np.float32:
            raise TypeError('TGS requires float32 Data')
        state = exchange.IterativeStepState(self.model, data)
        args = state.temporal(self.substeps, self.iterations, joints=self.joints,
                              restitution=restitution, threshold=threshold)
        for name in ('restitution', 'threshold'):
            args[name] = np.broadcast_to(args[name], state.valid.shape)
        _permute(args, mixed._CONTACT, contact_order, 'valid')
        if self.joints:
            _permute(args, mixed._JOINT, joint_order, 'joint_valid')
            return mixed.pack(**args)
        if joint_order is not None:
            raise ValueError('joint permutation requires joint mode')
        count = state.valid.shape[1]
        if not count:
            for name, width in mixed._CONTACT.items():
                args[name] = np.zeros((data.nenv, 1, width), args[name].dtype)
        return SimpleNamespace(nenv=data.nenv, ncontact=count, njoint=0, **args)

    def unpack(self, frame, batches):
        def restore(index, shape):
            if not frame.nenv or not prod(shape):
                return np.empty((frame.nenv, *shape), np.float32)
            values = np.concatenate([batch[index] for batch in batches])
            return values.reshape(-1, *shape)[:frame.nenv]

        bodies = frame.xpos.shape[1]
        shapes = ((self.substeps,), (self.substeps,), (bodies, 3), (bodies, 4), (bodies, 6))
        commit = [restore(index, shape) for index, shape in enumerate(shapes)]
        if self.joints:
            trace = mixed.unpack(frame, [batch[len(_EXIT):] for batch in batches])
        else:
            trace = contact.ContactTrace(*(restore(index, (bodies if name in mixed._BODY else frame.ncontact,
                                                            self.substeps, *tail))
                                           for index, (name, tail) in enumerate(_CONTACT_TRACE.items(), len(_EXIT))))
        return exchange.TGSExit(*commit, trace)

    def run(self, data, launch, **options):
        frame = self.prepare(data, **options)
        return self.unpack(frame, [launch(self, *args) for args in self.batches(frame)])

    def simulate(self, data, **options):
        return self.run(data, _conv.Kernel.simulate_batch, **options)


def emit(cx, fields, duration, substeps, iterations, joints):
    """Keep the trace and copy the last integrated state, without another advance."""
    if joints:
        trace = mixed.emit(cx, fields, substeps, iterations)
        motion = mixed.ContactJointTrace(*trace)
    else:
        inputs = [getattr(fields, name) for name in contact.BINDING.reads]
        trace = contact.emit(cx, *inputs, duration, substeps, iterations)
        motion = contact.ContactTrace(*trace)

    def last(tile):
        width = tile.shape[1] // substeps
        return tile.cols((substeps - 1) * width, width)

    position = cx.binary('copy', last(motion.xpos))
    orientation = cx.binary('copy', last(motion.xquat))
    velocity = _math._join(cx, last(motion.angular), last(motion.linear))
    clocks = [cx.temp(1, substeps) for _ in range(2)]
    for offset, clock in enumerate(clocks):
        for step in range(substeps):
            cx.issue('fill', clock.cols(step), fields.xpos.rows(0, 1).cols(0), duration * (step + offset))
    return *clocks, position, orientation, velocity, *trace


def build(m, G=1, *, substeps=2, iterations=1, joints=None):
    """Specialize a fixed budget and layout, never environment values or row history."""
    if any(type(count) is not int or count < 1 for count in (substeps, iterations)):
        raise ValueError('expected positive integer substeps and iterations')
    layout = make_constraint_layout(m)
    njoint = len(np.flatnonzero(layout.efc_type == ConstraintType.LIMIT_JOINT))
    if joints is None:
        joints = bool(njoint)
    key = (__name__, G, substeps, iterations, joints)
    return m.cache(key, lambda: _build(m, G, substeps, iterations, joints, len(layout.contact_efc_address), njoint))


def _build(model, groups, substeps, iterations, joints, ncontact, njoint):
    duration = float(np.float32(model.opt.timestep) / np.float32(substeps))
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError('expected a positive finite substep')
    cx = _conv.Context(groups)
    reads = mixed.BINDING.reads if joints else contact.BINDING.reads
    widths = {**mixed._BODY, **mixed._CONTACT, **mixed._JOINT, 'timestep': 1}
    inputs = {}
    for name in reads:
        size = (model.nbody if name in mixed._BODY else max(1, ncontact) if name in mixed._CONTACT
                else max(1, njoint) if name in mixed._JOINT else 1)
        inputs[name] = cx.temp(size, widths[name], nl.int32 if name in mixed._INTEGER else nl.float32)
    outputs = emit(cx, SimpleNamespace(**inputs), duration, substeps, iterations, joints)
    ports = tuple(tile.slot for tile in outputs)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] = len(inputs) + len(ports)
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')

    def execute(args):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        _convex.execute_ops(slots, ops)
        results = []
        for port in ports:
            output = nl.ndarray(shapes[port], types[port], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[port])
            results.append(output)
        return tuple(results)

    @nki.jit
    def joint_kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction, valid,
                     restitution, threshold, joint_body, local_anchor, local_axis, target, side, joint_valid, beta,
                     max_impulse, timestep):
        return execute((xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction,
                        valid, restitution, threshold, joint_body, local_anchor, local_axis, target, side, joint_valid,
                        beta, max_impulse, timestep))

    @nki.jit
    def contact_kernel(xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction,
                       restitution, threshold, valid):
        return execute((xpos, xquat, linear, angular, inv_mass, inv_inertia, body, anchor, frame, gap0, friction,
                        restitution, threshold, valid))

    dtypes = tuple(np.int32 if name in mixed._INTEGER else np.float32 for name in reads)
    names = mixed._TRACE if joints else _CONTACT_TRACE
    return StepKernel(BINDING.segment, BINDING.reads, BINDING.writes, groups, cx.instructions, cx.peak,
                      joint_kernel if joints else contact_kernel, shapes[:len(reads)], dtypes, reads,
                      (*_EXIT, *(f'trace.{name}' for name in names)), model, substeps, iterations, joints)
