"""World velocities of one body from its timed poses across calls, by backward differences."""

from neuron_sim import ops
from neuron_sim.sensors.wiring import _frames


def run(xpos, xquat, time, device, body, sample_id, episode_id, state=None, *, valid=None, sim=None):
    """Return the ``DerivativeResult`` of ``observation_derivative`` for body ``body`` of every environment.

    The pose is the body's world position and orientation and the sample time the simulation time.
    ``sample_id`` and ``episode_id`` are (nenv,) signed integers; pass the previous result's ``state``.
    ``body`` is an id or a name; an id outside ``[0, nbody)`` raises OutOfRangeError.
    Nothing is written to the simulation.
    """
    body = _frames.element_ids('body', body, xpos.shape[1], None if sim is None else sim._model)
    return ops.run("observation_derivative", xpos[:, body], xquat[:, body], time, sample_id, episode_id, state,
                   valid=valid, device=device)
