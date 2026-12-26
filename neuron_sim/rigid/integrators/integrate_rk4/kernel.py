"""RK4 from an evaluated forward state, with device-side derivative reduction."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment, rk4_plan as _rk4_plan, rk4_warmstart_commit
from neuron_sim.actuation.core.actuation import kernel as actuation
from neuron_sim.rigid.integrators.integrate_rk4.static import BINDING, advance_tables


def _commit(model, group, projection):
    cx = _conv.Context(group)
    accelerations = cx.temp(4, model.nv)
    inputs = {'previous_qacc': accelerations}
    outputs = {'qacc': _rk4_final_increment._reduce(cx, accelerations, 1.),
               'qacc_warmstart': rk4_warmstart_commit.emit(cx, model, accelerations)}
    if projection is not None:
        inputs['act'] = cx.temp(1, model.na)
        inputs['actuator_length'] = cx.temp(1, model.nout)
        activation = cx.binary('copy', inputs['act'])
        for address, output, period in zip(*projection, strict=True):
            actuation._wrap(cx, activation.cols(int(address)), inputs['actuator_length'].cols(int(output)),
                            float(period))
        outputs['act'] = activation
    sources = tuple(tile.slot for tile in inputs.values())
    targets = tuple(tile.slot for tile in outputs.values())
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions['DMA'] += len(sources) + len(targets)

    @nki.jit
    def commit(acc, act=None, length=None):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (acc, act, length)
        for index, slot in enumerate(sources):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _conv.execute_ops(slots, ops)
        results = []
        for slot in targets:
            result = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[slot])
            results.append(result)
        return tuple(results)

    return _conv.Kernel('rk4_commit', tuple(inputs), tuple(outputs), group, cx.instructions, cx.slot_bytes,
                        commit, tuple(shapes[slot] for slot in sources))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')

    def make():
        scalar, projection = advance_tables(m)
        return _rk4_plan.build(m, G, scalar, _commit(m, G, projection))

    return m.cache((__name__, BINDING.segment, G), make)


def build_resident(m, G=1):
    from neuron_sim.rigid.integrators import resident_rk4 as _resident_rk4

    if type(G) is not int or G != 1:
        raise ValueError('resident RK4 requires G=1')

    def make():
        scalar, projection = advance_tables(m)
        return _resident_rk4.build(m, scalar, _commit(m, G, projection))

    return m.cache((__name__, 'resident', G), make)


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
