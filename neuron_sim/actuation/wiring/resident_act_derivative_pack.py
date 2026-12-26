"""Drive ``resident_act_derivative_pack``: the actuation step with activation derivatives packed in SBUF.

The extension has the ports of ``actuation``. On the reference device it runs the ``actuation``
reference; on the simulator and the device it launches the fused kernel of the operator.
"""

from neuron_sim import ops
from neuron_sim.actuation.core.actuation.static import BINDING as ACTUATION
from neuron_sim.runtime import plan, step_extension
from neuron_sim.types import Binding

BINDING = Binding('resident_act_derivative_pack', ACTUATION.reads, ACTUATION.writes)


def run(m, d):
    return ops.reference('actuation')(m, d)


def build(model, G=1):
    from neuron_sim.actuation.core import resident_act_derivative_pack as unit

    return unit.build(model, G)


EXTENSION = step_extension.StepExtension(BINDING, 'replace_actuation',
                                         implementation=plan.Implementation(BINDING, run, build))
