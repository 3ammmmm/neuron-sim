"""Experimental resident J @ p; never selected by the solver.

External tiles keep the vector matvec's environment partitions. Only scratch changes
partition meaning to (dof, environment within pack); permuting both operands'
contraction axes identically leaves the block-diagonal product unchanged.
The experiment assumes finite J and p: a zero weight cannot mask a NaN in J.

NKI 0.8.0 simulator trace, 128 environments, G=1, V=27. Compare only J @ p,
including identical two-load/one-store wrappers (not the vector matvec's other products).
Entries are calls x logical float32 elements; sizes are R=74 / R=256.

    operation                         vector matvec        packed
    DMA in (J; p)                     1x255744/884736; 1x3456, same for both
    Vector multiply                   1x255744/884736      -
    Vector reduce (27 -> 1)           1x9472/32768 rows    -
    Vector transpose J (free axes)    -                    1x255744/884736
    DMA align p; GpSimd masked copy   -                    32x108; 32x432
    DMA diagonal back to J staging    -                    32x432
    DMA regroup J and diagonal        -                    864x312/1040
    Tensor matmul (K=108)             -                    32x296/1024 outputs
    Vector PSUM copy; DMA restore     -                    32x296/1024 each
    DMA out                           1x9472/32768, same for both
    T/V/S/Gp/DMA                      0/2/0/0/3            32/33/0/32/963
    SBUF peak B/partition             16388/56428          17968/59464
    logical PSUM B (one pack)         0                    1184/4096
    extra SBUF-to-SBUF DMA bytes      0                    1185280/3794432

For nv=6/27/48, g=21/4/2 (the last pack can be short). No shared physics
operand or pre-packed host input. For this layout, do not prioritize a chip
benchmark: 960 additional on-chip DMA calls per batch, before timing.
"""

import nki
import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout_constraint
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="matvec_te",
    summary="Experimental Jacobian-vector product contracted on the Tensor engine in packed partitions.",
    reference=(),
    kernel=("build", "BINDING", "pack_width", "emit_jv", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)

BINDING = Binding('_matvec_te', ('efc_J', 'p'), ('jv',))


def pack_width(dofs):
    if not 1 <= dofs <= 128:
        raise ValueError(f'partition contraction requires 1 <= nv <= 128, got {dofs}')
    return 128 // dofs


def emit_jv(cx, jacobian, vector):
    rows, dofs = jacobian.shape
    if vector.shape != (dofs, 1) or rows > 512:
        raise ValueError(f'expected column p[{dofs},1] and nefc <= 512; got {vector.shape}, {rows}')
    result = cx.temp(rows, 1)
    if not rows:
        return result
    if not dofs:
        cx.issue('fill', result, result, 0.)
        return result
    width = pack_width(dofs)
    staging = cx.temp(dofs, rows + width)
    local_p = cx.temp(dofs, 1)
    diagonal = cx.temp(dofs, width)
    packed = cx.temp(1, rows + width)
    restored = cx.temp(1, rows)
    packs = (128 + width - 1) // width
    cx.ops.append(('packed_jv', result.ref(), (jacobian.ref(), vector.ref()),
                   (staging.slot, packed.slot, restored.slot, local_p.slot, diagonal.slot, width)))
    cx.instructions['Tensor'] += cx.G * packs
    cx.instructions['Vector'] += 1 + cx.G * packs
    cx.instructions['GpSimd'] += cx.G * packs
    cx.instructions['DMA'] += cx.G * packs * (dofs + 3)
    for scratch in (restored, packed, diagonal, local_p, staging):
        cx.release(scratch)
    return result


def execute_ops(slots, ops, lower=_conv.execute_ops):
    for op, dest, left, right in ops:
        if op != 'packed_jv':
            lower(slots, ((op, dest, left, right),))
        else:
            jac, vec = left
            matrix, direction, output = (_conv._view(slots, ref) for ref in (jac, vec, dest))
            staging_slot, packed_slot, restored_slot, local_slot, diagonal_slot, width = right
            staging = slots[staging_slot]
            diagonal = slots[diagonal_slot][:, 0, :, :]
            local_p = slots[local_slot][:, 0, :, :]
            packed = slots[packed_slot][:, 0, 0, :]
            restored = slots[restored_slot][:, 0, 0, :]
            _, group, rows, dofs = matrix.shape
            nisa.tensor_copy(dst=staging[:, :, :, :rows], src=matrix.permute((0, 1, 3, 2)), engine=nisa.vector_engine)
            for lane in range(group):
                for start in range(0, 128, width):
                    count = min(width, 128 - start)
                    nisa.dma_copy(dst=local_p[:count, :, :], src=direction[start:start + count, lane, :, :])
                    nisa.affine_select(dst=diagonal[:count, :, :],
                                       pattern=[[0, dofs], [-1, width]], channel_multiplier=1,
                                       on_true_tile=local_p[:count, :, :].broadcast(2, width),
                                       on_false_value=0.)
                    nisa.dma_copy(dst=staging[start:start + count, lane, :, rows:], src=diagonal[:count, :, :])
                    for dof in range(dofs):
                        begin = dof * count
                        nisa.dma_copy(dst=packed[begin:begin + count, :],
                                      src=staging[start:start + count, lane, dof, :])
                    psum = nl.ndarray((count, rows), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=psum, stationary=packed[:count * dofs, rows:rows + count],
                                   moving=packed[:count * dofs, :rows], accumulate=False)
                    nisa.tensor_copy(dst=restored[:count, :], src=psum, engine=nisa.vector_engine)
                    nisa.dma_copy(dst=output[start:start + count, lane, :, 0], src=restored[:count, :])


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def _build(model, group):
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    cx = _conv.Context(group)
    try:
        jacobian, direction = cx.temp(rows, model.nv), cx.temp(model.nv, 1)
        result = emit_jv(cx, jacobian, direction)
    except _conv.CapacityError as error:
        raise _conv.CapacityError(f'nv={model.nv}, nefc_max={rows}, G={group}: {error}') from error
    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), result.slot
    active = rows > 0 and model.nv > 0
    cx.instructions['DMA'] += 3 if active else int(rows > 0)

    if active:
        @nki.jit
        def kernel(matrix, vector):
            slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
            nisa.dma_copy(dst=slots[0], src=matrix)
            nisa.dma_copy(dst=slots[1], src=vector)
            execute_ops(slots, ops)
            output = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[dest])
            return output
    elif rows:
        @nki.jit
        def kernel():
            result = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=result, value=0., engine=nisa.vector_engine)
            output = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=result)
            return output
    else:
        @nki.jit
        def kernel():
            return ()

    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:2] if active else (), input_names=BINDING.reads if active else (),
                        output_names=BINDING.writes if rows else ())
