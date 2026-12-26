"""Taxel grids on a geom or site face: normal and tangential force per taxel from the solved contacts."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="tactile_taxels",
    summary="Normal and tangential contact force and pressure on a grid of taxels over one face of a geom or site.",
    reference=("taxel_readings",),
    static=("TactileReading", "TaxelGrid", "taxel_grid"),
    host=("tactile_taxels",),
    status="reference",
    pattern="reference",
)
