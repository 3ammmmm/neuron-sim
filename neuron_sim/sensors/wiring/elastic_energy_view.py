"""Spring energy and damper losses of the scalar joints and tendons: ``sim.query("elastic_energy_view", ...)``.

Binds ``qpos``, ``qvel``, ``ten_length`` and ``ten_velocity`` of the simulation and its model. Keywords:
``dt`` (elapsed time, default the model timestep), ``side``, ``group_ids``, ``history`` (the ``dissipated``
array of the previous result: the caller carries it) and ``reset``, as the operator documents them.
"""

from types import SimpleNamespace

from neuron_sim import ops


def run(sim, qpos, qvel, ten_length, ten_velocity, device, dt=None, side=0, group_ids=None, history=None,
        reset=None):
    model = sim._model.cast(qpos.dtype)
    data = SimpleNamespace(nenv=len(qpos), dtype=qpos.dtype, qpos=qpos, qvel=qvel, ten_length=ten_length,
                           ten_velocity=ten_velocity)
    return ops.run('elastic_energy_view', model, data, model.opt.timestep if dt is None else dt, side=side,
                   group_ids=group_ids, history=history, reset=reset, device=device)
