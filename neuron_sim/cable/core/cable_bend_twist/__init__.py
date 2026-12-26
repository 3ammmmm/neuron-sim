"""Coupled bending and torsion of directed cable segments."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="cable_bend_twist",
    summary="Coupled bend and twist strains, moments, energies and restoring couples on directed cables.",
    reference=("CableBendTwist", "run"),
    kernel=("build", "CableBendTwist", "BINDING", "emit", "run"),
    static=(),
    host=(),
    device_entry="run",
    status="simulator",
    internal=False,
)
