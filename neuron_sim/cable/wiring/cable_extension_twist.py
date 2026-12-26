"""Coupled stretch and twist of the committed cable chains: its nodal loads are added to the coming step."""

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames


def run(sim, device, material, axial_stiffness, torsional_stiffness, coupling, rest_twist):
    """``axial_stiffness`` (EA), ``torsional_stiffness`` (GJ), ``coupling`` (B) and ``rest_twist`` are shared
    by all cables; the rest length of a segment is its reference length. Each node takes the stored director
    (``cable_material``) of the segment that leaves it, the last node that of the segment that enters it, so
    a segment twists by the angle between its own director and the next one (the last segment by none). Its
    axial part adds to the spring of the advance. Returns the nodal force (added to the bound frame), axial
    strain and twist per segment and the section torque per node (committed grid)."""
    out, snapshot = _frames.advance(sim, lambda group, snapshot, rows: ops.run(
        'cable_extension_twist', group.nodes(snapshot['position']), group.edges,
        _frames.node_rows(rows['cable_material']), group.segments(snapshot['reference_length']), axial_stiffness,
        torsional_stiffness, coupling, rest_twist, fixed=group.nodes(snapshot['fixed']), device=device),
        {'cable_material': material}, segment=('cable_material',),
        nodes=('node_force', 'section_torque'), segments=('strain', 'twist'))
    if 'node_force' in out:
        sim.solver('cable').load(snapshot['node_id'], force=out['node_force'])
    return out
