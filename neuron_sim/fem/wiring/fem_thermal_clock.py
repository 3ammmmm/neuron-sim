"""Binds the advance's entry state, temperature and clock fields to fem_thermal_clock as the advance option.

Each step adds dt[:, 0] to the outstanding work; the clock fields carry the rest to the next step.

On cpu the NumPy reference takes the whole batch, with one density row per environment. The kernel takes one
density per element, shared by every environment of a launch; in the simulator the glue therefore launches it
once per distinct density row, with the environments that share that row, and puts the results back in order.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.fem.wiring._advance import device, refuse_loads, step

CONSTANTS = ('mechanical_dt', 'thermal_period', 'max_substeps', 'faces', 'capacity', 'ambient', 'coefficient',
             'thermal_fixed', 'insulated')
INITIAL = {'next_thermal_time': 'thermal_period'}
EXTERNAL_LOAD = False
CLOCK = ('position', 'velocity', 'temperature', 'clock_time', 'pending_heat', 'pending_dt', 'next_thermal_time',
         'remaining_dt')
OUTPUTS = ('position', 'velocity', 'temperature', 'time', 'pending_heat', 'pending_dt', 'next_thermal_time',
           'remaining_dt')


def run(inputs, mechanical_dt, thermal_period, max_substeps, faces, capacity, ambient, coefficient, thermal_fixed,
        insulated):
    refuse_loads('fem_thermal_clock', inputs)
    if not np.all(inputs['valid']):
        raise ValueError('fem_thermal_clock advances every element; every element must be valid')
    faces = np.asarray(faces)
    geometry = dict(reference=inputs['reference'], tets=inputs['tets'], faces=faces,
                    lame_lambda=inputs['lame_lambda'], lame_mu=inputs['lame_mu'], bulk=inputs['bulk'],
                    shear=inputs['shear'])
    target = device(inputs)
    if target == 'reference':
        result = ops.run(
            'fem_thermal_clock', *(inputs[name] for name in CLOCK), step(inputs), mechanical_dt, thermal_period,
            max_substeps, inputs['acceleration'], inputs['fixed'], capacity, ambient, coefficient, thermal_fixed,
            insulated, density=inputs['density'], device=target, **geometry)
        fields = {name: getattr(result, name) for name in OUTPUTS}
    else:
        fields = _launch_by_density(inputs, target, geometry, mechanical_dt, thermal_period, max_substeps, capacity,
                                    ambient, coefficient, thermal_fixed, insulated)
    return dict(position=fields['position'], velocity=fields['velocity'], temperature=fields['temperature'],
                clock_time=fields['time'], pending_heat=fields['pending_heat'], pending_dt=fields['pending_dt'],
                next_thermal_time=fields['next_thermal_time'], remaining_dt=fields['remaining_dt'])


def _launch_by_density(inputs, target, geometry, mechanical_dt, thermal_period, max_substeps, capacity, ambient,
                       coefficient, thermal_fixed, insulated):
    """The kernel once per distinct ``(element,)`` density row, on the environments that share it.

    The constants are first broadcast to the whole batch the way the kernel broadcasts them (scalars per
    environment, ``capacity`` and ``thermal_fixed`` per node, ``ambient``, ``coefficient`` and ``insulated`` per
    face), so that each launch gets its own environments' rows.
    """
    count = len(inputs['position'])
    nodes, nfaces = len(inputs['reference']), len(geometry['faces'])
    density = np.asarray(inputs['density'])
    rows, group = np.unique(density, axis=0, return_inverse=True)
    group = np.asarray(group).reshape(-1)
    shapes = ((), (), (), (nodes,), (nfaces,), (nfaces,), (nodes,), (nfaces,))
    constants = [np.broadcast_to(np.asarray(value), (count, *tail))
                 for value, tail in zip((mechanical_dt, thermal_period, max_substeps, capacity, ambient, coefficient,
                                         thermal_fixed, insulated), shapes, strict=True)]
    batch = [inputs[name] for name in CLOCK]
    dt, acceleration, fixed = step(inputs), inputs['acceleration'], inputs['fixed']
    fields = {}
    for index, row in enumerate(rows):
        envs = np.flatnonzero(group == index)
        clocks = [np.ascontiguousarray(value[envs]) for value in batch]
        steady = [np.ascontiguousarray(value[envs]) for value in constants]
        result = ops.run(
            'fem_thermal_clock', *clocks, dt[envs], *steady[:3], acceleration[envs], fixed[envs], *steady[3:],
            density=row, device=target, **geometry)
        for name in OUTPUTS:
            value = np.asarray(getattr(result, name))
            if name not in fields:
                fields[name] = np.empty((count, *value.shape[1:]), value.dtype)
            fields[name][envs] = value
    return fields
