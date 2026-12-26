"""Torsion of the committed cable chains: one step of the material directors (``cable_material``) and the
axial spins (``cable_spin``) of the segments."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames


def run(sim, device, material, spin, stiffness, damping, inv_inertia):
    """Hinge torsional ``stiffness`` and ``damping``, and the segments' inverse axial inertia
    ``inv_inertia``, are shared by all cables; zero rest twist, no segment held fixed, ``dt`` the model
    timestep. Returns the new directors and spins (bound frame) with the hinge twist per node and the axial
    torque per segment (committed grid)."""
    dt = _frames.timestep(sim)
    out, _ = _frames.advance(sim, lambda group, snapshot, rows: ops.run(
        'cable_twist', group.nodes(snapshot['position']), group.edges, rows['cable_material'],
        rows['cable_spin'], stiffness, damping, inv_inertia, dt, device=device),
        {'cable_material': material, 'cable_spin': spin}, segment=('cable_material', 'cable_spin'),
        updates={'next_material': 'cable_material', 'next_omega': 'cable_spin'},
        nodes=('twist',), segments=('edge_torque',))
    return {'material': out['cable_material'], 'spin': out['cable_spin'], 'twist': out.get('twist'),
            'edge_torque': out.get('edge_torque')}
