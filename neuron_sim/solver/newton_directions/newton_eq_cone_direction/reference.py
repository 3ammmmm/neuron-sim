"""One Newton direction for equality rows and a single elliptic contact."""

from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_eq_cone_block.reference import eq_cone_block
from neuron_sim.solver.linesearch.search_row_slope import search_row_slope


def eq_cone_direction(model, data, ctx, grad, cone=0):
    """Return the acceleration direction and residual rates (zero in unused row slots)."""
    curvature = eq_cone_block(model, data, ctx, cone)
    direction = newton_direction(curvature, grad)
    return direction, search_row_slope(data.efc_J, data.efc_active, direction)
