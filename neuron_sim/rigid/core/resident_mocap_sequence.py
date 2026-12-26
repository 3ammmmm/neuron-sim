"""Static physical-step selection for resident mocap inputs, before kinematics."""

from operator import index
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="resident_mocap_sequence",
    summary="Mocap positions and orientations selected once per physical step from resident sequences.",
    reference=(),
    kernel=("build", "BINDING", "emit", "simulate"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('resident_mocap_sequence', ('pos_sequence', 'quat_sequence'), ('mocap_pos', 'mocap_quat'))


def _addresses(model, body_ids):
    if body_ids is None:
        return tuple(range(model.nmocap))
    bodies = tuple(map(index, body_ids))
    if any(body < 0 or body >= model.nbody for body in bodies):
        raise ValueError('body outside model')
    addresses = tuple(int(model.body_mocapid[body]) for body in bodies)
    if len(addresses) != model.nmocap or set(addresses) != set(range(model.nmocap)):
        raise ValueError('body_ids must name every mocap body exactly once')
    return addresses


def emit(cx, model, sources, step, *, hold=False, body_ids=None):
    """Write caller-owned cx.fields once per physical step, not per derivative.

    Sources flatten [samples, nmocap] into rows, in mocap address order unless
    body_ids specifies the body at each source column. A held block has one sample.
    """
    addresses = _addresses(model, body_ids)
    count = len(addresses)
    if not count:
        return
    if type(step) is not int or step < 0 or type(hold) is not bool:
        raise ValueError('expected nonnegative physical step and explicit boolean hold')
    first = 0 if hold else step * count
    rows = sources[0].shape[0]
    if rows % count or (hold and rows != count) or first + count > rows:
        raise ValueError('invalid mocap sample count')
    for name, source, width in zip(BINDING.writes, sources, (3, 4), strict=True):
        target = cx.fields[name]
        if source.shape != (rows, width) or target.shape != (count, width):
            raise ValueError(f'invalid {name} layout')
        _conv.scatter_static(cx, target, addresses, source.rows(first, count))


def build(model, nstep=1, *, hold=False, body_ids=None, evaluations=1, G=1):
    """Standalone block probe: each evaluation exports the same resident fields.

    No physical ports or launch are needed when nmocap is zero (returns None).
    """
    if any(type(value) is not int or value < 1 for value in (nstep, evaluations, G)) or type(hold) is not bool:
        raise ValueError('expected positive block dimensions and boolean hold')
    bodies = None if body_ids is None else tuple(body_ids)
    addresses = _addresses(model, bodies)
    if not addresses:
        return None

    def factory():
        cx = _conv.Context(G)
        count = len(addresses)
        samples = 1 if hold else nstep
        sources = tuple(cx.temp(samples * count, width) for width in (3, 4))
        for name, width in zip(BINDING.writes, (3, 4), strict=True):
            cx.fields[name] = cx.temp(count, width)
        steps = []
        for step in range(nstep):
            start = len(cx.ops)
            emit(cx, model, sources, step, hold=hold, body_ids=bodies)
            steps.append(tuple(cx.ops[start:]))
        shapes = tuple(cx.shapes)
        outputs = tuple(tile.slot for tile in cx.fields.values())
        cx.instructions['DMA'] = 2 + 2 * nstep * evaluations

        @nki.jit
        def kernel(pos_sequence, quat_sequence):
            slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
            nisa.dma_copy(dst=slots[0], src=pos_sequence)
            nisa.dma_copy(dst=slots[1], src=quat_sequence)
            traces = [nl.ndarray((128, G, nstep * evaluations * count, width), nl.float32,
                                 buffer=nl.shared_hbm) for width in (3, 4)]
            for step, ops in enumerate(steps):
                _conv.execute_ops(slots, ops)
                for evaluation in range(evaluations):
                    first = (step * evaluations + evaluation) * count
                    for trace, slot in zip(traces, outputs, strict=True):
                        nisa.dma_copy(dst=trace[:, :, first:first + count, :], src=slots[slot])
            return tuple(traces)

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions,
                            cx.peak, kernel, shapes[:2])

    return model.cache((__name__, nstep, hold, addresses, evaluations, G), factory)


def simulate(model, pos_sequence, quat_sequence, nstep, *, hold=False, body_ids=None, evaluations=1, G=1):
    """Run whole blocks [env,sample,object,width] -> [env,step,evaluation,object,width]."""
    program = build(model, nstep, hold=hold, body_ids=body_ids, evaluations=evaluations, G=G)
    nenv = len(pos_sequence)
    for array, width in ((pos_sequence, 3), (quat_sequence, 4)):
        if array.dtype != np.float32 or array.shape != (nenv, 1 if hold else nstep, model.nmocap, width):
            raise ValueError('expected float32 [env,sample,nmocap,width]')
    result = tuple(np.empty((nenv, nstep, evaluations, model.nmocap, width), np.float32) for width in (3, 4))
    if program is not None:
        data = SimpleNamespace(nenv=nenv, pos_sequence=pos_sequence, quat_sequence=quat_sequence)
        batch = 128 * G
        for number, args in enumerate(program.batches(data)):
            for dest, output in zip(result, program.simulate_batch(*args), strict=True):
                chunk = dest[number * batch:(number + 1) * batch]
                chunk[:] = output.reshape(batch, *dest.shape[1:])[:len(chunk)]
    return result
