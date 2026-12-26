"""Motion of one body projected onto axes attached to a reference body, for ``sim.query``."""

from neuron_sim import ops
from neuron_sim.sensors.wiring.view_material_points import batch, model

FIELDS = ("xpos", "xquat", "subtree_com", "cvel")


def run(sim, device, ref_body, obs_body, local_axis):
    """Observed minus reference body motion along ``local_axis`` ``[nenv, 3]`` or ``[nenv, ntask, 3]``
    (reference body axes), from the current ``xpos``, ``xquat``, ``subtree_com`` and ``cvel``.

    Body IDs are scalars, ``[nenv]`` or ``[nenv, ntask]``; body 0 is the world. Returns ``MovingAxes``.
    """
    data = batch(sim, *FIELDS)
    return ops.run("view_moving_axes", model(sim), data, ref_body, obs_body, local_axis, device=device)
