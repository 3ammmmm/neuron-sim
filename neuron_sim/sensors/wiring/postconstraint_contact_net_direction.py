"""``Options(writeback="postconstraint_contact_net_direction")``: body contact wrenches and net CONTACT forces.

The fused kernel writes the force-only net CONTACT sensors (geom or wildcard endpoints,
``contact_netforce_writeback``) in place of ``sensor_contact``. Without a frame acceleration sensor it
also writes ``cfrc_ext`` from the same solver snapshot: contact plus applied wrenches only, no equality,
spatial tendon or ``contact_adhesion`` terms. When a frame sensor puts ``rne_postconstraint`` in the
step, that segment writes the full ``cfrc_ext`` and the kernel writes only ``sensordata``. Kernel only:
devices ``"simulator"`` and ``"trainium"``.
"""

from neuron_sim import ops
from neuron_sim.sensors.wiring._writeback import fused

SEGMENT = 'postconstraint_contact_net_direction'
REPLACES = ('sensor_contact',)


def prepare(model):
    """``model`` whose step runs the fused writer in place of the acceleration-stage ``sensor_contact``."""
    contact = ops.locate('contact_netforce_writeback', 'kernel')._targets(model)
    return fused(model, SEGMENT, REPLACES, contact)
