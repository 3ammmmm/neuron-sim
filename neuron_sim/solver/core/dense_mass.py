"""Dense per-environment inertia tiles for the Newton solve.

The solver keeps M as CSR rows. emit_dense_mass expands it once per solve into a
full symmetric (nv, nv) tile and a lower-triangle tile with a zero upper part.
With the full tile, M @ v is the same two-instruction row product as J @ v.

Arguments are borrowed; each emitter returns caller-owned tiles, as the other
solver emitters do. The dense product sums in a different order than the sparse
CSR product, so results agree within tolerance, not bit for bit. Without a full
tile in the fields, emit_mass_product emits exactly the sparse product.
"""

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives import matvec as _matvec
from neuron_sim.runtime import conv as _conv

OPERATOR = Operator(
    name="dense_mass",
    summary="Dense per-environment inertia tiles and the dense inertia-vector product of the Newton solve.",
    reference=(),
    kernel=("FULL", "LOWER", "emit_dense_mass", "emit_mass_product"),
    static=(),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
)

FULL = 'mass_full'
LOWER = 'mass_lower'


def _row_runs(model):
    """Yield (row, CSR base, offset, first column, length) for every contiguous column run of M."""
    for row in range(int(model.nv)):
        base = int(model.M_rowadr[row])
        columns = model.M_colind[base:base + int(model.M_rownnz[row])]
        for offset, first, length in _conv._runs(columns):
            yield row, base, offset, first, length


def emit_dense_mass(cx, model, mass, factor_mass=None):
    """Return {FULL: dense symmetric M, LOWER: lower triangle with zero upper}, both (nv, nv).

    mass and factor_mass are borrowed CSR tiles of shape (len(M_colind), 1). LOWER is
    read from factor_mass when it is given, else from mass. Both tiles are caller-owned.
    Vector instructions: 2 fills plus 3 per contiguous column run of the CSR rows.
    """
    size = int(model.nv)
    runs = tuple(_row_runs(model))
    full = cx.temp(size, size)
    cx.issue('fill', full, full, 0.)
    for row, base, offset, first, length in runs:
        values = mass.rows(base + offset, length)
        _matvec._issue(cx, 'mv_transpose', full.rows(row, 1).cols(first, length), values)
        cx.issue('copy', full.rows(first, length).cols(row), values)
    source = mass if factor_mass is None else factor_mass
    lower = cx.temp(size, size)
    cx.issue('fill', lower, lower, 0.)
    for row, base, offset, first, length in runs:
        _matvec._issue(cx, 'mv_transpose', lower.rows(row, 1).cols(first, length),
                       source.rows(base + offset, length))
    return {FULL: full, LOWER: lower}


def emit_mass_product(cx, model, fields, vector):
    """Return M @ vector as a caller-owned (nv, 1) tile, borrowing fields and vector.

    Uses fields[FULL] when present. Otherwise emits the sparse CSR product of
    fields['M'], the same ops as the solver has always emitted.
    """
    dense = fields.get(FULL)
    if dense is None:
        return _matvec.emit_mp(cx, model, fields['M'], vector)
    return _matvec.emit_jv(cx, dense, vector)
