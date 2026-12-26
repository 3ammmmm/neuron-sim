"""Pack simulation fields of selected environments into flat observation frames with group views."""

from neuron_sim import ops


def run(sim, device, fields, groups, *, sources=None, env_ids=None, env_valid=None, channel_valid=None,
        fill_value=0):
    """Return the ``ObservationLayout`` of ``env_observation_layout`` for the current state.

    ``fields`` maps names to ``(source, start, width)``. A source is a field of the simulation
    (``qpos``, ``sensordata``, ...) unless ``sources`` gives an array of that name. The result's
    ``restore`` scatters an edited frame into copies of the sources; nothing is written to the simulation.
    """
    given = dict(sources or {})
    names = dict.fromkeys(source for source, _, _ in fields.values())
    arrays = {name: given.pop(name) if name in given else sim.read(name)[name] for name in names}
    arrays.update(given)
    return ops.run("env_observation_layout", arrays, fields, groups, env_ids=env_ids, env_valid=env_valid,
                   channel_valid=channel_valid, fill_value=fill_value, device=device)
