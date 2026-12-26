"""Static cable topology from sampled curves, in the precision of the attached cable grid."""

from collections.abc import Mapping

from neuron_sim import ops


def run(sim, curves, connections=(), fixed=()):
    """``build_cable_scene_layout`` of ``curves`` (``CableCurve`` values or mappings with ``points``,
    ``area`` and optionally ``closed``), endpoint ``connections`` and ``fixed`` endpoints, with the dtype
    of the attached cable positions."""
    layout = ops.locate('cable_scene_layout', 'host')
    curves = tuple(layout.CableCurve(**curve) if isinstance(curve, Mapping) else curve for curve in curves)
    dtype = sim.solver('cable').fields['position'][1]
    return layout.build_cable_scene_layout(curves, connections, fixed, dtype=dtype)
