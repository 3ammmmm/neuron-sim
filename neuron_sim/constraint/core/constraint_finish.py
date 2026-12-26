"""Resident constraint finish. Lower the caller's instruction stream with execute_ops."""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.types import Binding, DisableBit

OPERATOR = Operator(
    name="constraint_finish",
    summary="Constraint row weights and reference accelerations from assembled rows.",
    reference=(),
    kernel=("build", "BINDING", "MINVAL", "emit", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('constraint_finish', ('qvel', 'efc_J', 'efc_pos', 'efc_margin', 'efc_pos_imp',
                  'efc_invweight', 'efc_solref', 'efc_solimp', 'efc_active'), ('efc_D', 'efc_aref'))
MINVAL = 1e-15


class _Rows:
    """Build one phase of row expressions; release everything but its results."""

    def __init__(self, cx):
        self.cx = cx
        self.temps = []

    def keep(self, tile):
        self.temps.append(tile)
        return tile

    def op(self, name, left, right=None):
        if name in ('floor', 'ceiling', 'power'):
            dest = self.cx.temp(*left.shape)
            self.cx.ops.append((name, dest.ref(), left.ref(), right.ref() if name == 'power' else right))
            self.cx.instructions['GpSimd' if name == 'power' else 'Vector'] += 1
            return self.keep(dest)
        return self.keep(self.cx.binary(name, left, right))

    def choose(self, mask, yes, no):
        return self.keep(self.cx.select(mask, yes, no))

    def inverse(self, value):
        return self.keep(emit_recip(self.cx, value))

    def finish(self, *outputs):
        for tile in self.temps:
            if tile not in outputs:
                self.cx.release(tile)


def _coefficients(cx, model, ref, maximum):
    rows = _Rows(cx)
    op, choose = rows.op, rows.choose
    time, ratio = ref.cols(0), ref.cols(1)
    mixed = op('abs', op('sub', op('le', time, 0.), op('le', ratio, 0.)))
    time = choose(mixed, op('fill', time, .02), time)
    ratio = choose(mixed, op('fill', ratio, 1.), ratio)
    direct = op('le', time, 0.)
    standard_time = time if model.opt.disableflags & DisableBit.REFSAFE else op(
        'floor', time, float(2 * model.opt.timestep))
    scale = op('mul', maximum, standard_time)
    spring = op('mul', scale, ratio)
    stiffness = choose(direct, op('mul', op('neg', time), rows.inverse(op('mul', maximum, maximum))),
                       rows.inverse(op('floor', op('mul', spring, spring), MINVAL)))
    damping = choose(direct, op('mul', op('neg', ratio), rows.inverse(maximum)),
                     op('scale', rows.inverse(op('floor', scale, MINVAL)), 2.))
    rows.finish(stiffness, damping)
    return stiffness, damping


def _impedance(cx, solimp, pos_imp, maximum):
    rows = _Rows(cx)
    op, choose = rows.op, rows.choose
    minimum = op('ceiling', op('floor', solimp.cols(0), .0001), .9999)
    width = solimp.cols(2)
    mid = op('ceiling', op('floor', solimp.cols(3), .0001), .9999)
    power = op('floor', solimp.cols(4), 1.)
    magnitude = op('abs', pos_imp)
    distance = op('ceiling', op('mul', magnitude, rows.inverse(op('floor', width, MINVAL))), 1.)
    one = op('fill', mid, 1.)
    upper = op('greater', distance, mid)
    span = choose(upper, op('sub', one, mid), mid)
    offset = choose(upper, op('sub', one, distance), distance)
    base = op('ceiling', op('mul', offset, rows.inverse(span)), 1.)
    curve = op('mul', span, op('power', base, power))
    curve = choose(upper, op('sub', one, curve), curve)
    value = op('add', minimum, op('mul', curve, op('sub', maximum, minimum)))
    endpoint = op('le', op('sub', width, magnitude), 0.)
    result = choose(op('le', width, MINVAL), op('scale', op('add', maximum, minimum), .5),
                    choose(endpoint, maximum, value))
    rows.finish(result)
    return result


def emit(cx, model):
    """Finish cx.fields in place. qvel is [P,G,nv,1]; no input tile is overwritten."""
    fields = cx.fields
    if not fields['efc_D'].shape[0]:
        return
    solimp = fields['efc_solimp']
    rows = _Rows(cx)
    op = rows.op
    maximum = op('ceiling', op('floor', solimp.cols(1), .0001), .9999)
    impedance = _impedance(cx, solimp, fields['efc_pos_imp'], maximum)
    stiffness, damping = _coefficients(cx, model, fields['efc_solref'], maximum)
    weight = op('mul', fields['efc_invweight'], op('sub', op('fill', impedance, 1.), impedance))
    resistance = op('floor', op('mul', weight, rows.inverse(impedance)), MINVAL)
    cx.issue('copy', fields['efc_D'], rows.inverse(resistance))
    if model.nv:
        velocity = rows.keep(_matvec.emit_jv(cx, fields['efc_J'], fields['qvel']))
    else:
        velocity = op('fill', impedance, 0.)
    displacement = op('sub', fields['efc_pos'], fields['efc_margin'])
    aref = op('sub', op('mul', op('neg', damping), velocity), op('mul', op('mul', stiffness, impedance), displacement))
    cx.issue('fill', fields['efc_aref'], fields['efc_aref'], 0.)
    cx.issue('copy_if', fields['efc_aref'], aref, fields['efc_active'])
    rows.finish()
    for tile in (impedance, stiffness, damping):
        cx.release(tile)


def execute_ops(slots, ops, lower=_matvec.execute_ops):
    for name, dest, left, right in ops:
        if name == 'power':
            nisa.tensor_tensor(dst=_conv._view(slots, dest), data1=_conv._view(slots, left),
                               data2=_conv._view(slots, right), op=nl.power, engine=nisa.engine.gpsimd)
        elif name in ('floor', 'ceiling'):
            nisa.tensor_scalar(dst=_conv._view(slots, dest), data=_conv._view(slots, left),
                               op0=nl.maximum if name == 'floor' else nl.minimum, operand0=right,
                               engine=nisa.vector_engine)
        else:
            lower(slots, ((name, dest, left, right),))


def build(model, G=1):
    """Thin standalone measurement wrapper; fused callers do not use this path."""
    cx = _conv.Context(G)
    count = make_constraint_layout(model).nefc_max
    if not count:
        @nki.jit
        def empty(time):
            return time

        return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                            empty, ((128, G),), input_names=('time',), output_names=('_empty',))
    widths = {'efc_J': model.nv, 'efc_solref': 2, 'efc_solimp': 5}
    inputs = tuple(name for name in BINDING.reads if model.nv or name not in ('qvel', 'efc_J'))
    for name in (*inputs, *BINDING.writes):
        dtype = nl.int32 if name == 'efc_active' else nl.float32
        cx.fields[name] = cx.temp(model.nv, 1) if name == 'qvel' else cx.temp(count, widths.get(name, 1), dtype)
    emit(cx, model)
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in BINDING.writes)
    cx.instructions['DMA'] += len(inputs) + len(destinations)

    def run(args):
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, arg in enumerate(args):
            nisa.dma_copy(dst=slots[index], src=arg)
        execute_ops(slots, ops)
        outputs = []
        for dest in destinations:
            out = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[dest])
            outputs.append(out)
        return tuple(outputs)

    if model.nv:
        @nki.jit
        def kernel(qvel, jac, pos, margin, pos_imp, weight, ref, imp, active):
            return run((qvel, jac, pos, margin, pos_imp, weight, ref, imp, active))
    else:
        @nki.jit
        def kernel(pos, margin, pos_imp, weight, ref, imp, active):
            return run((pos, margin, pos_imp, weight, ref, imp, active))

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.peak,
                        kernel, shapes[:len(inputs)], tuple(np.int32 if name == 'efc_active' else np.float32
                                                            for name in inputs), input_names=inputs)
