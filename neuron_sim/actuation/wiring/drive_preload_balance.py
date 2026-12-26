"""Binds the simulation's joint positions and actuator moments to drive_preload_balance.

On device ``"reference"`` the tool calls the NumPy reference. On ``"simulator"`` and ``"trainium"`` it
builds the operator's kernel for the simulation's sizes and launches it port by port (float32, the
moments transposed to (nv, nu), the bounds broadcast per actuator and the selection as an int32 mask).
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.actuation.drives.drive_preload_balance.reference import PreloadState


def _launch(state, qpos, target, actuator_moment, stiffness, force_min, force_max, env_ids, device):
    nenv, nu, nv = actuator_moment.shape
    ids = np.arange(nenv) if env_ids is None else np.asarray(env_ids, dtype=np.intp).reshape(-1)
    if np.any(ids < 0) or np.any(ids >= nenv):
        raise IndexError('drive_preload_balance: env_ids out of range')
    selected = np.zeros(nenv, np.int32)
    selected[ids] = 1

    def real(value, shape):
        return np.ascontiguousarray(np.broadcast_to(np.asarray(value, np.float32), shape))

    ports = {name: real(value, value.shape) for name, value in zip(PreloadState._fields, state, strict=True)}
    ports['energy'] = ports['energy'].reshape(nenv, 1)
    ports.update(qpos=real(qpos, (nenv, nv)), target=real(target, (nenv, nv)),
                 actuator_moment=real(actuator_moment.swapaxes(1, 2), (nenv, nv, nu)),
                 stiffness=real(stiffness, (nenv, nu)), force_min=real(force_min, (nenv, nu)),
                 force_max=real(force_max, (nenv, nu)), selected=selected.reshape(nenv, 1))
    outputs = ops.launch(ops.build('drive_preload_balance', nu=nu, nv=nv), device=device, **ports)
    result = PreloadState(*(outputs[name].reshape(field.shape).astype(field.dtype)
                            for name, field in zip(PreloadState._fields, state, strict=True)))
    return result, outputs['committed'].reshape(nenv) != 0


def run(target, stiffness, qpos, actuator_moment, device, state=None, force_min=0, force_max=np.inf, env_ids=None):
    """Return the static preload ``(PreloadState, selected)`` that balances ``target`` at the current pose.

    The drives are the simulation's actuator outputs. ``state`` is the series-elastic state to update;
    by default every field starts at zero. Nothing is written to the simulation.
    """
    nenv, nu, nv = actuator_moment.shape
    if qpos.shape != (nenv, nv):
        raise ValueError(f'drive_preload_balance: qpos has {qpos.shape[1]} coordinates and the model {nv} '
                         'degrees of freedom; it needs hinge and slide joints only')
    if state is None:
        shapes = [(nenv, nu)] * 4 + [(nenv, nv)] * 2 + [(nenv,)]
        state = PreloadState(*(np.zeros(shape, qpos.dtype) for shape in shapes))
    if device == 'reference':
        return ops.run('drive_preload_balance', state, qpos, target, actuator_moment, stiffness,
                       force_min=force_min, force_max=force_max, env_ids=env_ids, device=device)
    return _launch(state, qpos, target, actuator_moment, stiffness, force_min, force_max, env_ids, device)
