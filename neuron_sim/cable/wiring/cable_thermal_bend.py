"""Bending of the committed cable chains caused by a temperature gradient across their sections
(``cable_temperature_gradient``): its nodal loads are added to the coming step."""

import numpy as np

from neuron_sim import ops
from neuron_sim.cable.wiring import _frames


def run(sim, device, material, gradient, stiffness, expansion):
    """Principal bending ``stiffness`` (2,) and ``expansion`` are shared by all cables; zero mean temperature
    rise and cold rest curvature. A node's two transverse axes are the director and binormal of the segment
    that leaves it (the last node: that enters it), from the stored directors (``cable_material``); its
    reference length is half of every segment that meets it. ``gradient`` is the world temperature gradient
    per node. The bending adds to that of the advance. Returns the nodal force (added to the bound frame),
    the thermal curvature and the moment per node (committed grid)."""

    def call(group, snapshot, rows):
        frames = _frames.frames(group, snapshot, rows['cable_material'], device)
        axes = _frames.node_rows(np.stack((frames.director, frames.binormal), axis=-2))
        return ops.run('cable_thermal_bend', group.nodes(snapshot['position']), group.edges, axes, stiffness,
                       _frames.dual_length(group.segments(snapshot['reference_length'])), expansion,
                       rows['cable_temperature_gradient'], fixed=group.nodes(snapshot['fixed']), device=device)

    out, snapshot = _frames.advance(sim, call, {'cable_material': material, 'cable_temperature_gradient': gradient},
                                    segment=('cable_material',),
                                    nodes=('node_force', 'thermal_curvature', 'moment'))
    if 'node_force' in out:
        sim.solver('cable').load(snapshot['node_id'], force=out['node_force'])
    return out
