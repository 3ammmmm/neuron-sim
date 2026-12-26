"""Static tree substitutions on resident LᵀDL factors and RHS tiles."""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.runtime import conv
from neuron_sim.rigid.core.solve_m.static import BINDING
from neuron_sim.types import EnableBit


def _add(cx, total, term):
    cx.issue("add", total, total, term)
    cx.release(term)
    return total


def _dot_row(cx, factors, solution, start, ancestors):
    """Emit the reduction order of MuJoCo 4.1.0 mju_dotSparse on resident row views."""
    def product(offset):
        return cx.binary("mul", factors.rows(start + offset, 1), solution.rows(int(ancestors[offset]), 1))

    width = len(ancestors)
    stop = width - width % 4
    if stop:
        lanes = [product(offset) for offset in range(4)]
        for offset in range(4, stop):
            _add(cx, lanes[offset % 4], product(offset))
        total = _add(cx, _add(cx, lanes[0], lanes[2]), _add(cx, lanes[1], lanes[3]))
    else:
        total = product(0)
        stop = 1
    for offset in range(stop, width):
        _add(cx, total, product(offset))
    return total


def emit_solve(cx, qLD, qLDiagInv, b, x):
    """Solve one resident RHS; set cx.model once before emitting fused solves."""
    if cx.model.opt.enableflags & EnableBit.SLEEP:
        raise NotImplementedError("solve_m: enableflags SLEEP (awake-DoF filtering)")
    model = cx.model
    if x != b:
        cx.issue("copy", x, b)
    for row in reversed(range(model.nv)):
        start = int(model.M_rowadr[row])
        for address in range(start, start + int(model.M_rownnz[row]) - 1):
            ancestor = x.rows(int(model.M_colind[address]), 1)
            term = cx.binary("mul", qLD.rows(address, 1), x.rows(row, 1))
            cx.issue("sub", ancestor, ancestor, term)
            cx.release(term)
    cx.issue("mul", x, x, qLDiagInv)
    for row, (start, count) in enumerate(zip(model.M_rowadr, model.M_rownnz, strict=True)):
        if count > 1:
            total = _dot_row(cx, qLD, x, int(start), model.M_colind[start:start + count - 1])
            cx.issue("sub", x.rows(row, 1), x.rows(row, 1), total)
            cx.release(total)


def emit(cx, model, constants=()):
    cx.model = model
    emit_solve(cx, *(cx.fields[name] for name in (*BINDING.reads, *BINDING.writes)))


def _build(model, group):
    cx = conv.Context(group)
    for name in (*BINDING.reads, *BINDING.writes):
        cx.fields[name] = cx.temp(model.nC if name == "qLD" else model.nv, 1)
    emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    cx.instructions["DMA"] += 4

    @nki.jit
    def solve_kernel(factors, inverse, rhs):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((factors, inverse, rhs)):
            nisa.dma_copy(dst=slots[index], src=field.reshape(shapes[index]))
        conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[3][:3], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[3].reshape(shapes[3][:3]))
        return output

    return conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions,
                       cx.peak, solve_kernel, tuple(shape[:3] for shape in shapes[:3]))


def build(m, G=1):
    if type(G) is not int or G < 1:
        raise ValueError("G must be a positive integer")
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
