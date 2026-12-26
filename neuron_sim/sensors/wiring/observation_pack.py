"""Pack routed simulation fields into dense observation frames, or restore a frame into copies of them."""

from neuron_sim import ops


def _fields(sim, routes, fields):
    """Caller arrays by name, completed with the simulation fields the routes name; other names stay holes."""
    arrays = dict(fields or {})
    for name in dict.fromkeys(route[0] for route in routes):
        if name not in arrays:
            try:
                arrays.update(sim.read(name))
            except ValueError:
                continue
    return arrays


def run(sim, device, routes, width, *, fields=None, available=None, fill_value=0, values=None, valid=None):
    """Pack, or with ``values`` and ``valid`` unpack, the routed fields of ``observation_pack``.

    A route names a field of the simulation (``qpos``, ``sensordata``, ...) or a caller array given in
    ``fields``; a name that is neither stays a hole of the frame. Without ``values`` it returns
    ``(values, valid)`` of shape (nenv, width). With them it returns independent copies of the routed
    fields with the valid slots restored; nothing is written to the simulation.
    """
    arrays = _fields(sim, routes, fields)
    if values is None and valid is None:
        return ops.run("observation_pack", arrays, routes, width, available=available, fill_value=fill_value,
                       device=device)
    if values is None or valid is None:
        raise ValueError("observation_pack: unpacking takes both values and valid")
    unpack = ops.entry("observation_pack", "observation_unpack", "observation_unpack")
    return unpack(arrays, routes, values, valid, device=device)
