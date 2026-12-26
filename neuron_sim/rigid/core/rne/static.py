from neuron_sim.types import Binding

BINDING = Binding(
    segment="rne",
    reads=("qvel", "cinert", "cdof", "cdof_dot", "cvel"),
    writes=("qfrc_bias",),
)
