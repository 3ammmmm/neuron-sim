"""Heat conduction between SPH particles and rigid boundary samples after each step of the sph-rigid link.

The particle temperature is the link's own SPH ``temperature``, written back through the SPH writer.
Boundary samples follow their wall's body; poses are body centres of mass. With a centre-of-mass pass (any
``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) the samples are shifted to the record centre of
mass exactly as the sph-rigid step does, so the heat exchange sees the samples on the geoms.
"""

from types import SimpleNamespace

import numpy as np

from neuron_sim import ops


def _local(sim, boundary_local, xipos, body_id, dtype):
    """The samples relative to ``xipos``: shifted to the record centre of mass under a centre-of-mass pass."""
    from neuron_sim.coupling.sph_rigid import sph_rigid_step

    local = boundary_local.astype(dtype, copy=False)
    if not sph_rigid_step._com_pass(sim._model):
        return local
    data = SimpleNamespace(nenv=xipos.shape[0], dtype=dtype, xpos=np.asarray(sim._data.xpos, dtype),
                           xmat=np.asarray(sim._data.xmat, dtype), xipos=np.asarray(xipos, dtype), sph_local=local)
    return sph_rigid_step._record_local(sim._model, data, body_id)


def entry(pos, temperature, valid, boundary_local, boundary_valid, wall_id, owner, pair, pair_valid, xpos, xquat,
          body_temperature, sim, device, *, volume, conductivity, heat_capacity, boundary_volume,
          body_conductivity, body_heat_capacity, smoothing_length):
    dtype = pos.dtype
    walls = np.clip(wall_id, 0, owner.shape[1] - 1)
    body_id = np.where(boundary_valid, np.take_along_axis(owner, walls, axis=1), 0)
    particles, bodies = temperature.shape, body_temperature.shape

    def field(value, shape):
        return np.broadcast_to(np.asarray(value, dtype), shape)

    result = ops.run(
        'sph_rigid_heat', pos, field(volume, particles), temperature, field(conductivity, particles),
        field(heat_capacity, particles), valid, _local(sim, boundary_local, xpos, body_id, dtype),
        field(boundary_volume, boundary_valid.shape), boundary_valid, body_id, xpos, xquat, body_temperature,
        field(body_conductivity, bodies), field(body_heat_capacity, bodies), pair, pair_valid,
        dtype.type(smoothing_length), dtype.type(sim._model.opt.timestep), device=device)
    sim.solver('coupling').write(temperature=np.asarray(result['temperature'], dtype))
    return {'temperature_body': np.asarray(result['body_temperature'], dtype)}
