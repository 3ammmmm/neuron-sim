"""Gravitational potential energy of the current bodies and body groups and its change by cause, for ``sim.query``."""

import numpy as np

from neuron_sim import ops
from neuron_sim.sensors.wiring.view_material_points import batch, body_records


def run(sim, device, body_mass, members, gravity=None, origin=None, previous=None, reset=None, valid=None):
    """Groups ``members`` ``[G, nbody]`` or ``[nenv, G, nbody]`` (bool) at the current ``xipos``.

    ``gravity`` is the model's unless the caller gives ``[3]`` or one per environment ``[nenv, 3]``;
    ``origin`` ``[nenv, 3]`` is the zero of potential (world origin when None). Pass the returned
    ``frame`` back as ``previous`` on the next call; ``reset`` ``[nenv]`` (bool) starts new baselines.
    ``valid`` ``[nenv]`` (bool) gates the frame commit, not the measurement: a row where it is False reports
    its values but returns the ``previous`` frame row unchanged, on every device (the cpu reference applies
    the gate here, as the device kernel does in its commit). Without a ``previous`` frame the cpu reference
    has no older row to keep and returns the current one. When the step uses
    per-environment body records (``ns.rigid.Options(body_override=...)`` or ``ns.randomize`` body ranges),
    each environment's record mass ``[nenv, nbody]`` replaces ``body_mass`` and ``xipos`` is the record
    centre of mass, as the step itself uses them; a record mass changed between two frames shows in the
    mass delta. Returns ``GravityEnergyView``.
    """
    data = batch(sim, "xipos")
    found = body_records(sim)
    if found is not None:
        body_mass = found[0]
    shape, dtype = (data.nenv, 3), data.dtype
    gravity = sim._model.opt.gravity if gravity is None else gravity
    gravity = np.ascontiguousarray(np.broadcast_to(np.asarray(gravity, dtype), shape))
    origin = np.zeros(shape, dtype) if origin is None else np.ascontiguousarray(np.broadcast_to(origin, shape), dtype)
    members = np.asarray(members, bool)
    if members.ndim == 2:
        members = np.ascontiguousarray(np.broadcast_to(members, (data.nenv, *members.shape)))
    body_mass = np.asarray(body_mass, dtype)
    if valid is None:
        return ops.run("gravity_energy_view", data, body_mass, gravity, origin, members,
                       previous=previous, reset=reset, device=device)
    valid = np.asarray(valid)
    if valid.shape != (data.nenv,) or valid.dtype != np.bool_:
        from neuron_sim.errors import InvalidArgumentError
        raise InvalidArgumentError(f'gravity_energy_view: valid is a boolean row mask ({data.nenv},); '
                                   f'got {valid.dtype} {valid.shape}')
    if device != "reference":
        return ops.run("gravity_energy_view", data, body_mass, gravity, origin, members,
                       previous=previous, reset=reset, valid=valid, device=device)
    result = ops.run("gravity_energy_view", data, body_mass, gravity, origin, members,
                     previous=previous, reset=reset, device=device)
    if previous is None or valid.all():
        return result
    return result._replace(frame=result.frame.restore(previous, ~valid))
