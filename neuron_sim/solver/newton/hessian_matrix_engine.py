"""Newton Hessian J^T D J on the matrix engine, one small matmul per environment.

Layout
------
The solver keeps one environment per partition: ``efc_J`` of environment ``e`` lives
on partition ``e // G``, lane ``e % G``, free offset ``(row, dof)``. The matrix engine
contracts over partitions, so a matmul on that layout would sum over environments.
This module moves the constraint rows onto the partitions instead:

1. Once per solve, ``emit_prepare`` builds ``jacobian_rows``: for each lane ``g``, row
   block ``b`` and dof ``d`` one ``nc_transpose`` turns the strided slice
   ``J[:, g, 128*b:128*b+pb, d]`` (environments on partitions) into rows on
   partitions. Element ``[r, g, 128*b + e, d]`` of the tile holds ``J_e[128*b + r, d]``.
   It also builds ``lower_mask`` (1.0 on and below the diagonal, 0.0 above).
2. Every Hessian, ``te_hessian`` transposes the weights ``D * active`` the same way,
   scales ``jacobian_rows`` by them in one Vector instruction per row block, and runs
   one ``nc_matmul`` per environment: stationary ``J_e`` and moving ``W_e``, both
   ``(pb, nv)`` with rows on partitions, give ``H_e = J_e^T W_e`` of shape
   ``(nv, nv)`` in PSUM. Row blocks accumulate into the same PSUM tile.
3. The results are copied to an SBUF tile with dof ``i`` on partitions, then each
   column ``j`` is transposed back so environments are on partitions again. Row ``j``
   of the stored tile holds column ``j`` of ``H_e``.
4. A multiply by ``lower_mask`` zeroes the upper triangle and an add of the dense lower
   inertia (``fields['mass_lower']``) completes the matrix, so the result has the same
   contract as the Vector form: a lower triangle with zero upper entries.

All movement between the partition and free axes goes through ``nc_transpose`` on the
matrix engine, which is an identity matmul in transpose mode. From NeuronCore-v3 on
(trn2) that transpose is bit-accurate, so moving data costs no precision and needs no
DMA.

Limits
------
- Contraction size ``K`` (rows in one block) is at most 128; more rows are split into
  128-row blocks that accumulate into one PSUM tile.
- Stationary free size ``M = nv`` is at most 128 (``MAX_DOFS``); larger models keep the
  Vector Hessian.
- Moving free size ``N = nv``. One PSUM bank holds ``PSUM_BANK_FLOATS = 512`` fp32 per
  partition, so ``k = min(128, 512 // nv)`` results share a bank (``per_bank``).
- Elliptic cones mix the rows of one contact inside the weight, which rows on
  different partitions cannot do on Vector; such models keep the Vector Hessian.
- At most two PSUM tiles are live at once; each is copied out before the next of the
  same kind is made.

SBUF tiles (bytes per partition, times ``G``; ``nb = ceil(nefc_max / 128)``)
------------------------------------------------------------------------------
- ``jacobian_rows``: ``(nb*128, nv)``, ``4 * nb * 128 * nv``; kept for the whole solve.
- ``lower_mask``: ``(nv, nv)``, ``4 * nv * nv``; kept for the whole solve.
- scratch per Hessian: ``wide`` ``(nb*128, nv)`` and ``column`` ``(nb*128, 1)``. The
  ``(128, nv)`` staging of step 3 (``half``, dof ``i`` on partitions ``:nv``) is the first
  128 columns of ``wide``: the results of environments ``e0 .. e0+n`` are copied there only
  after every row block of those environments has been multiplied, and no later matmul
  reads those columns of block 0, so the staging needs no tile of its own. Without the
  reuse the constraints test model (``nv = 48``, ``nb = 2``) needs 24,576 B more and does
  not fit at ``G = 1``.
Humanoid (``nv = 27``, ``nb = 1``): 13,824 B for each of ``jacobian_rows`` and ``wide``,
512 B for ``column`` and 2,916 B for ``lower_mask``. Every tile is a
``Context.temp`` tile, so the usual capacity checks count it. ``nc_transpose`` also needs
the shared fp32 identity, ``IDENTITY_BYTES = 128 * 4`` per partition, which is not a
``Context`` tile; ``sbuf_bound`` adds it to a kernel's bound when its stream has these ops.

Precision
---------
The matrix engine accumulates in fp32 but sums in its own order, and ``H_e[i][j]`` and
``H_e[j][i]`` round differently. Results are within fp32 rounding of the Vector Hessian,
not bit-identical to it.
"""

import nki.isa as nisa
import nki.language as nl

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime import layout_constraint
from neuron_sim.solver.core.solver_common.static import cone_rows

OPERATOR = Operator(
    name="hessian_matrix_engine",
    summary="Per-environment Newton Hessian J^T D J on the matrix engine, with constraint rows on partitions.",
    reference=(),
    kernel=("OPS", "JACOBIAN", "MASK", "PSUM_BANK_FLOATS", "MAX_DOFS", "IDENTITY_BYTES", "reason", "applies",
            "per_bank", "psum_tiles", "sbuf_bound", "slot_allocation", "emit_prepare", "emit_hessian", "execute_ops"),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

OPS = ('te_jacobian_t', 'te_hessian')
JACOBIAN = 'jacobian_rows'
MASK = 'lower_mask'
PSUM_BANK_FLOATS = 512
MAX_DOFS = 128
# The fp32 identity that nc_transpose lowers to, per partition.
IDENTITY_BYTES = 128 * 4

_BLOCK = 128


def reason(model) -> str | None:
    """Why the matrix Hessian does not apply to ``model``, or None when it does.

    Returns one of ``'the model has no constraint rows'``, ``'the model has elliptic
    cones'`` or ``'nv=<nv> is above 128'``, checked in that order.
    """
    if layout_constraint.make_constraint_layout(model).nefc_max == 0:
        return 'the model has no constraint rows'
    if len(cone_rows(model).slots) > 0:
        return 'the model has elliptic cones'
    if model.nv > MAX_DOFS:
        return f'nv={model.nv} is above 128'
    return None


def applies(model) -> bool:
    """True when the Newton Hessian of ``model`` can run on the matrix engine."""
    return reason(model) is None


def per_bank(nv) -> int:
    """Environments (or columns) of ``nv`` fp32 values that share one PSUM bank."""
    if nv < 1:
        raise ValueError('per_bank needs at least one dof')
    return min(_BLOCK, PSUM_BANK_FLOATS // nv)


def _blocks(rows):
    """Yield ``(b, pb)``: row block index and the rows it holds."""
    for b in range(-(-rows // _BLOCK)):
        yield b, min(_BLOCK, rows - _BLOCK * b)


def psum_tiles(model) -> tuple:
    """``(partitions, fp32 per partition)`` of every PSUM tile kind the lowering makes.

    Row transposes, the Hessian bank, and the back-transpose bank, in that order.
    """
    rows = layout_constraint.make_constraint_layout(model).nefc_max
    nv = model.nv
    k = per_bank(nv)
    return ((min(rows, _BLOCK), _BLOCK), (nv, k * nv), (_BLOCK, k * nv))


def sbuf_bound(cx) -> int:
    """SBUF bytes per partition of a kernel lowered from ``cx``: its live peak, plus the
    shared identity when the stream has a matrix-engine op.

    Raises ``CapacityError`` above ``CAPACITY``. A stream without these ops gets
    ``cx.peak`` unchanged.
    """
    bound = cx.peak + (IDENTITY_BYTES if any(item[0] in OPS for item in cx.ops) else 0)
    if bound > _conv.CAPACITY:
        raise _conv.CapacityError(f'{bound} bytes/partition, the nc_transpose identity included, exceeds '
                                  f'{_conv.CAPACITY}')
    return bound


def slot_allocation(cx):
    """``(size, offsets, identity)`` of a fused kernel's SBUF per partition, or ``CapacityError``.

    ``size`` and ``offsets`` are ``cx.allocation()``'s. ``identity`` is the shared fp32 identity
    ``nc_transpose`` lowers to (``IDENTITY_BYTES``), counted when the stream has any Tensor-engine
    instruction, as ``sbuf_bound`` counts it; otherwise 0. When it is counted, the slots are packed as soon
    as they no longer fit beside it.
    """
    identity = IDENTITY_BYTES if cx.instructions['Tensor'] else 0
    size, offsets = cx.allocation(compact=cx.slot_bytes + identity > _conv.CAPACITY)
    if size + identity > _conv.CAPACITY:
        message = (f'{size + identity} bytes/partition, the nc_transpose identity included, exceeds {_conv.CAPACITY}'
                   if identity else f'{size} bytes/partition exceeds {_conv.CAPACITY}')
        if cx.peak + identity <= _conv.CAPACITY:
            # The live tiles fit at every point; only their placement does not.
            raise _conv.PackingError(message, size + identity - _conv.CAPACITY)
        raise _conv.CapacityError(message)
    return size, offsets, identity


def emit_prepare(cx, model, jacobian) -> dict:
    """Build the tiles kept for a whole Newton solve; the caller owns and releases them.

    ``jacobian`` is the borrowed ``efc_J`` tile ``(rows, nv)``. Returns
    ``{JACOBIAN: (nb*128, nv) rows-on-partitions copy of J, MASK: (nv, nv) lower mask}``.
    """
    why = reason(model)
    if why is not None:
        raise ValueError(f'the matrix-engine Hessian does not apply: {why}')
    rows, nv = jacobian.shape
    nb = -(-rows // _BLOCK)
    jt = cx.temp(nb * _BLOCK, nv)
    cx.ops.append(('te_jacobian_t', jt.ref(), jacobian.ref(), (rows, nv)))
    cx.instructions['Tensor'] += cx.G * nb * nv
    cx.instructions['Vector'] += cx.G * nb * nv
    mask = cx.temp(nv, nv)
    cx.issue('fill', mask, mask, 0.)
    for i in range(nv):
        part = mask.rows(i, 1).cols(0, i + 1)
        cx.issue('fill', part, part, 1.)
    return {JACOBIAN: jt, MASK: mask}


def emit_hessian(cx, model, fields) -> _conv.Tile:
    """Return a writable lower triangle with zero upper entries, borrowing fields.

    Needs ``fields[JACOBIAN]`` and ``fields[MASK]`` from ``emit_prepare``, the dense lower
    inertia ``fields['mass_lower']``, and ``efc_J``, ``efc_D`` and ``active``.
    """
    rows, nv = fields['efc_J'].shape
    nb = -(-rows // _BLOCK)
    jt = fields[JACOBIAN]
    if jt.shape != (nb * _BLOCK, nv):
        raise ValueError(f'{JACOBIAN} has shape {jt.shape}, expected {(nb * _BLOCK, nv)}')
    k = per_bank(nv)
    matrix = cx.temp(nv, nv)
    weight = cx.select(fields['active'], fields['efc_D'], 0.)
    column = cx.temp(nb * _BLOCK, 1)
    wide = cx.temp(nb * _BLOCK, nv)
    # The back-transpose staging ("half") is the first 128 columns of wide; see the module notes.
    cx.ops.append(('te_hessian', matrix.ref(), (weight.ref(), jt.slot, wide.slot, column.slot, wide.slot),
                   (rows, nv)))
    cx.instructions['Tensor'] += cx.G * (nb + _BLOCK * nb + nv)
    cx.instructions['Vector'] += cx.G * (nb + -(-_BLOCK // k) + -(-nv // k)) + nb
    for tile in (column, wide, weight):
        cx.release(tile)
    cx.issue('mul', matrix, matrix, fields[MASK])
    cx.issue('add', matrix, matrix, fields['mass_lower'])
    return matrix


def _jacobian_t(slots, dest, left, rows, nv):
    """J with environments on partitions -> ``jacobian_rows`` with rows on partitions."""
    jt = slots[dest[0]]
    source = _conv._view(slots, left)
    for g in range(jt.shape[1]):
        for b, pb in _blocks(rows):
            span = slice(_BLOCK * b, _BLOCK * b + _BLOCK)
            for d in range(nv):
                t = nl.ndarray((pb, _BLOCK), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=t, data=source[:, g, _BLOCK * b:_BLOCK * b + pb, d])
                nisa.tensor_copy(dst=jt[:pb, g, span, d], src=t, engine=nisa.vector_engine)


def _hessian(slots, dest, left, rows, nv):
    """Weights to rows on partitions, scale J, one matmul per environment, back-transpose."""
    weight_ref, jt_slot, wide_slot, column_slot, half_slot = left
    jt, wide, column, half = slots[jt_slot], slots[wide_slot], slots[column_slot], slots[half_slot]
    weight = _conv._view(slots, weight_ref)
    result = _conv._view(slots, dest)
    lanes = jt.shape[1]
    k = per_bank(nv)
    blocks = tuple(_blocks(rows))
    for g in range(lanes):
        for b, pb in blocks:
            span = slice(_BLOCK * b, _BLOCK * b + _BLOCK)
            t = nl.ndarray((pb, _BLOCK), nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=t, data=weight[:, g, _BLOCK * b:_BLOCK * b + pb, 0])
            nisa.tensor_copy(dst=column[:pb, g, span, 0], src=t, engine=nisa.vector_engine)
    for b, pb in blocks:
        span = slice(_BLOCK * b, _BLOCK * b + _BLOCK)
        scale = column[:pb, :, span, 0:1].broadcast(3, nv)
        nisa.tensor_tensor(dst=wide[:pb, :, span, :], data1=jt[:pb, :, span, :], data2=scale, op=nl.multiply,
                           engine=nisa.vector_engine)
    for g in range(lanes):
        for e0 in range(0, _BLOCK, k):
            n = min(k, _BLOCK - e0)
            bank = nl.ndarray((nv, k, nv), nl.float32, buffer=nl.psum)
            for i in range(n):
                for b, pb in blocks:
                    env = _BLOCK * b + e0 + i
                    nisa.nc_matmul(dst=bank[:, i, :], stationary=jt[:pb, g, env, :], moving=wide[:pb, g, env, :],
                                   accumulate=b > 0)
            # The envs e0 .. e0+n of every row block are multiplied; their columns of block 0 are free.
            nisa.tensor_copy(dst=half[:nv, g, e0:e0 + n, :], src=bank[:, :n, :], engine=nisa.vector_engine)
        for j0 in range(0, nv, k):
            n = min(k, nv - j0)
            back = nl.ndarray((_BLOCK, k, nv), nl.float32, buffer=nl.psum)
            for i in range(n):
                nisa.nc_transpose(dst=back[:, i, :], data=half[:nv, g, :_BLOCK, j0 + i])
            nisa.tensor_copy(dst=result[:, g, j0:j0 + n, :], src=back[:, :n, :], engine=nisa.vector_engine)


def execute_ops(slots, ops):
    """Lower ``te_jacobian_t`` and ``te_hessian``; any other op is an error."""
    for op, dest, left, right in ops:
        if op == 'te_jacobian_t':
            _jacobian_t(slots, dest, left, *right)
        elif op == 'te_hessian':
            _hessian(slots, dest, left, *right)
        else:
            raise ValueError(f'unknown matrix-engine Hessian operation: {op}')
