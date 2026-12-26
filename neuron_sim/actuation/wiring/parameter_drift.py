"""Advances mean-reverting parameter drift for every environment of a simulation by one call.

``sim.tool('parameter_drift', baseline=..., bias=..., innovation=..., tau=..., sigma=..., bounds=...)``
returns ``{'parameter': (nenv, P) published values, 'bias': (nenv, P) next history}``; the caller keeps
``bias`` for the next call and applies ``parameter`` where it randomizes the scene. ``dt`` defaults to
the model timestep. ``group``, ``enabled``, ``frozen``, ``reset`` and ``restore`` are the operator's.
On the simulator and the trainium device the drift kernel is built for the parameter and innovation
counts and launched on the batch; it needs float32 arrays.
"""

import numpy as np

from neuron_sim import ops


def run(sim, device, baseline, bias, innovation, tau, sigma, bounds, dt=None, group=None,
        enabled=True, frozen=False, reset=False, restore=False):
    bias = np.asarray(bias)
    if bias.ndim != 2 or bias.shape[0] != sim._data.nenv:
        raise ValueError(f'parameter_drift: bias must be (nenv, P) with nenv={sim._data.nenv}, got {bias.shape}')
    if dt is None:
        dt = sim._model.opt.timestep
    masks = dict(enabled=enabled, frozen=frozen, reset=reset, restore=restore)
    if device == 'reference':
        parameter, history = ops.run('parameter_drift', baseline, bias, innovation, dt, tau, sigma, bounds,
                                     group=group, device=device, **masks)
        return {'parameter': parameter, 'bias': history}
    from neuron_sim.actuation.drives.parameter_drift.kernel import DriftSpec, bind

    innovation = np.asarray(innovation)
    spec = DriftSpec(bias.shape[1], innovation.shape[1], None if group is None else tuple(group))
    kernel = ops.build('parameter_drift', spec)
    data = bind(baseline, bias, innovation, dt, tau, sigma, bounds, **masks)
    result = ops.launch(kernel, device=device, **{name: getattr(data, name) for name in kernel.reads})
    return {'parameter': result['value'].reshape(bias.shape), 'bias': result['bias'].reshape(bias.shape)}
