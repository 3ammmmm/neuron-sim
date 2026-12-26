"""``Options(writeback="sensor_acc_mixed_writeback")``: one kernel writes the acceleration-stage sensors.

The fused kernel writes what ``sensor_acc_scalar``, ``sensor_acc_frame`` and the force-only, unreduced
CONTACT sensors (geom or wildcard endpoints, ``contact_unreduced_force``) write, from the same inputs;
``rne_postconstraint`` still runs before it. Kernel only: devices ``"simulator"`` and ``"trainium"``.
"""

from neuron_sim import ops
from neuron_sim.sensors.wiring._writeback import fused

SEGMENT = 'sensor_acc_mixed_writeback'
REPLACES = ('sensor_acc_scalar', 'sensor_acc_frame', 'sensor_contact')


def prepare(model):
    """``model`` whose step runs the fused writer in place of the three acceleration-stage segments."""
    contact = ops.locate('contact_unreduced_force', 'kernel')._targets(model)
    return fused(model, SEGMENT, REPLACES, contact)
