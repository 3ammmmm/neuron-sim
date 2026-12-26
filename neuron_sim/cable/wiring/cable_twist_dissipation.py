"""Viscous twisting of the committed cable chains and its heat: one step of the axial spins (``cable_spin``)
and of ``cable_node_temperature``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames


def run(sim, device, material, spin, temperature, damping, inv_inertia, heat_capacity):
    """Hinge ``damping``, the segments' inverse inertia ``inv_inertia`` and the node ``heat_capacity`` (J/K)
    are shared by all cables; no segment held fixed, ``dt`` the model timestep. A segment's spin is the
    tangent component of its local angular velocity; the step has no transverse section rotation, so the
    other two components enter as zero and only the new tangent component is kept. Returns the new spins and
    temperatures (bound frame) with the hinge power and heat per node (committed grid)."""
    dt = _frames.timestep(sim)

    def call(group, snapshot, rows):
        spin = rows['cable_spin']
        local = np.zeros((*spin.shape, 3), spin.dtype)
        local[..., 2] = spin
        result = ops.run('cable_twist_dissipation', group.nodes(snapshot['position']), group.edges,
                         rows['cable_material'], local, damping, inv_inertia, rows['cable_node_temperature'],
                         heat_capacity, dt, device=device)
        return {**result._asdict(), 'next_spin': result.next_omega[..., 2]}

    out, _ = _frames.advance(sim, call, {'cable_material': material, 'cable_spin': spin,
                                         'cable_node_temperature': temperature},
                             segment=('cable_material', 'cable_spin'),
                             updates={'next_spin': 'cable_spin', 'next_temperature': 'cable_node_temperature'},
                             nodes=('power', 'heat'))
    return {'spin': out['cable_spin'], 'temperature': out['cable_node_temperature'], 'power': out.get('power'),
            'heat': out.get('heat')}
