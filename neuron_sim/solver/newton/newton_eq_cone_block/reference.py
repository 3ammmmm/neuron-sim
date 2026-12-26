"""Single-trial Newton curvature for equality rows and one elliptic contact."""

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic


def eq_cone_block(model, data, ctx, cone=0):
    """Return (nenv, nv, nv) using the current Newton context and raw data.M."""
    eq = slice(0, make_constraint_layout(model).ne)
    base = mass_elliptic(model, data, ctx, cone)
    return equality_curvature(base, data.efc_J[:, eq], data.efc_D[:, eq], ctx.active[:, eq])
