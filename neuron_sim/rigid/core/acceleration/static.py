"""Shared field contract for unconstrained acceleration; no new static tables."""

from neuron_sim.types import Binding

BINDING = Binding(
    segment="acceleration",
    reads=(
        "qfrc_passive", "qfrc_bias", "qfrc_applied", "qfrc_actuator",
        "xfrc_applied", "xipos", "subtree_com", "cdof", "qLD", "qLDiagInv",
    ),
    writes=("qfrc_smooth", "qacc_smooth"),
    calls=("solve_m",),
)
