"""Transverse shear of the committed cable chains against their sections (``cable_section_quat``,
``cable_section_omega``): its nodal loads are added to the coming step."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames


def run(sim, device, quat, omega, stiffness, damping):
    """Shear ``stiffness`` and ``damping`` (two transverse moduli each) are shared by all cables; the rest
    length of a segment is its reference length. The operator takes angular velocity per node: a node takes
    the mean of the stored world angular velocities of the sections that meet there. Returns the nodal force
    (added to the bound frame), the nodal torque, and the shear strain and energy per segment (committed
    grid)."""
    out, snapshot = _frames.advance(sim, lambda group, snapshot, rows: ops.run(
        'cable_shear', group.nodes(snapshot['position']), group.edges, group.nodes(snapshot['velocity']),
        rows['cable_section_quat'], _frames.node_mean(rows['cable_section_omega']),
        group.segments(snapshot['reference_length']), stiffness, damping, device=device),
        {'cable_section_quat': quat, 'cable_section_omega': omega},
        segment=('cable_section_quat', 'cable_section_omega'),
        nodes=('node_force', 'node_torque'), segments=('strain', 'energy'))
    if 'node_force' in out:
        sim.solver('cable').load(snapshot['node_id'], force=out['node_force'])
    return out
