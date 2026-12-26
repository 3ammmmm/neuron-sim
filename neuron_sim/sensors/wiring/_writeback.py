"""A fused acceleration-stage writer in place of the segments it covers (``Options(writeback=...)``)."""

from dataclasses import replace

import numpy as np

from neuron_sim.runtime import plan
from neuron_sim.types import DisableBit, SensorType

ACCELERATION = 3


def fused(model, segment, replaces, contact):
    """``model`` whose plan runs ``segment`` in place of the steps named in ``replaces``.

    ``contact`` is the list of CONTACT sensors the fused writer writes; every CONTACT sensor of the
    model must be one of them and be computed at the acceleration stage, or the fused segment would
    leave its readings unwritten.
    """
    if model.opt.disableflags & DisableBit.SENSOR:
        raise ValueError(f'{segment}: the model disables its sensors')
    types = np.asarray(model.sensor_type)
    covered = set(map(int, contact))
    missing = [int(index) for index in np.flatnonzero(types == SensorType.CONTACT)
               if int(index) not in covered or int(model.sensor_needstage[index]) != ACCELERATION]
    if missing:
        raise NotImplementedError(f'{segment}: CONTACT sensors {missing} are not written by it; '
                                  'the segment it replaces is kept only without such sensors')
    return replace(model, stat={**model.stat, plan.FUSED_SENSORS: (segment, tuple(replaces))})
