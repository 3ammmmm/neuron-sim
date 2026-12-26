"""Shared interface for the per-environment bad-state check."""

from neuron_sim.types import Binding

BINDING = Binding(
    segment="check_state",
    reads=("qpos", "qvel", "qacc", "flags"),
    writes=("flags",),
)
