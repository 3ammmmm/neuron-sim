"""Model-bound tendon path force kernel. All six snapshot ports are rebound at launch."""

from dataclasses import replace

from neuron_sim.ops.operator import Operator
from neuron_sim.solver.postconstraint import post_tendon_path_force as path_force

OPERATOR = Operator(
    name="tendon_wrench_current_path",
    summary="Model-bound tendon path wrench kernel whose six snapshot ports are rebound at launch.",
    reference=(),
    kernel=("build", "BINDING", "emit"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)

BINDING = replace(path_force.BINDING, segment='_tendon_wrench_current_path')
emit = path_force.emit


def build(model, G=1):
    """Cache only topology and physical layout, never a path or a root COM."""
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')
    return model.cache((__name__, G), lambda: replace(path_force.build(model, G), segment=BINDING.segment))
