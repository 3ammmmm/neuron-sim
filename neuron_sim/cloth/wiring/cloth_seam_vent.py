"""Gas leaking through the gaps of failed stitches between closed cloth chambers: a cloth term that runs
after each step, on the stitch damage the step wrote.

Constants ``sides`` (as for cloth_chamber_exchange), ``openings`` ((S, 2) chamber pair of each material
seam, -1 the exterior), ``width`` (strip width per seam: one value or one per material seam),
``permeability`` (conductance per unit area: one value or one per material seam) and
``external_pressure``. Stitch points are the seam edges at the model's seam coordinates; only fully
failed stitches (``seam_damage`` 1) open. Needs the field ``cloth_gas`` (the amount pV per chamber).
Writes the gas and adds the pressure loads to ``cloth_applied_force``, which the next step applies.

With ``cloth_chamber_exchange`` among the terms too, the vent writes the gas only: the exchange adds the
pressure load of the gas before the next step, so the shell carries one pressure load per step, not two.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.cloth.wiring import _glue


def run(sim, count, face_id, faces, seam_id, seam_edges, position, gas, damage, total, sides, openings, width,
        permeability, external_pressure):
    model, options = _glue.cloth(sim)
    vent = ops.reference('cloth_seam_vent')
    press = not _exchanged(options)
    dt = _glue.timestep(sim)
    gas = np.array(gas)
    for row in range(len(count)):
        live, order, seams = count[row], face_id[row], seam_id[row]
        result = vent(position[row:row + 1, :live], gas[row], damage[row:row + 1],
                      _glue.by_id(permeability, seams, model.nseam), dt, external_pressure,
                      faces=faces[row], sides=_glue.by_id(sides, order, model.nface), edges=seam_edges[row],
                      coordinate=model.binding.coordinate[seams], width=_glue.by_id(width, seams, model.nseam),
                      openings=_glue.by_id(openings, seams, model.nseam))
        gas[row] = result.gas[0]
        if press:
            total = _glue.add_force(total, row, live, result.node_force)
    return {'gas': gas, 'total': total}


def _exchanged(options):
    """Whether ``cloth_chamber_exchange`` is among the terms of the cloth ``options`` (names or ``ops.Use``)."""
    for item in getattr(options, 'terms', ()) or ():
        name = item.name if isinstance(item, ops.Use) else item
        if isinstance(name, str) and ops.get(name).name == 'cloth_chamber_exchange':
            return True
    return False
