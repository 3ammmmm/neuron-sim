"""Install a decoded point set as the MPM frame: ``sim.tool('mpm_scene_layout', points=..., ...)``.

The tool packs the points into the attached frame's particle slots (sorted by material, then particle
id; the same rows in every environment) with ``load_mpm_scene`` and writes the frame for the next
step: positions, masses, reference volumes (mass / density), the active mask, the particle history
(given columns, else the batch defaults), ``particle_id`` and the grid node positions. The capacity,
the environment count, the grid shape and the precision are the attached frame's. Material
parameters are given per material id in ``parameters`` (field -> {material id: value}) for
``lame_lambda``, ``shear_modulus``, ``bulk_modulus`` and ``viscosity``; a field not given is zero.
``env_id``, the external force and the boundary planes stay as they are; scratch is cleared. When the
frame carries the added field ``material_id`` it receives the dense material index of each slot.
Only the frame without fibers is written this way (a fiber frame also needs its groups). A model whose
wide step keeps its bucket order (``mpm_rebucket``, on the simulator and trainium) owns ``particle_id``;
the tool is refused there (NotImplementedError).
"""

import numpy as np

from neuron_sim.mpm.core import mpm_step_state
from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_scene_layout import load_mpm_scene

__all__ = ['run']

PARAMETERS = ('lame_lambda', 'shear_modulus', 'bulk_modulus', 'viscosity')
PACKED = (*batch.STATE, 'particle_valid', 'particle_mass', 'reference_volume', 'grid_position')


def run(sim, points, particle_id, material, mass, density, origin, spacing, parameters=None, **history):
    """Write the packed frame and return the ``MpmScene`` (slot table, material index, grid box).

    ``points`` is (N, 3); ``particle_id``, ``material`` (material ids), ``mass`` and ``density`` are
    (N,). ``history`` may give ``particle_velocity``, ``deformation_gradient``, ``affine``,
    ``volume_ratio`` and ``plastic_ratio`` per point.
    """
    solver = sim.solver('mpm')
    if solver.options.fibers:
        raise ValueError('mpm_scene_layout: the tool writes the frame without fibers')
    if getattr(solver, '_bricks', None) is not None:
        raise NotImplementedError('mpm_scene_layout: the model keeps its particles in bucket order '
                                  '(mpm_rebucket), where particle_id says which particle a slot holds and is not '
                                  'written; build the scene with scene.build and attach its frame instead')
    plan = mpm_step_state.build(sim._model, sim._data.nenv, sim._data.dtype)
    sizes = plan.dimensions
    scene = load_mpm_scene(points, particle_id=particle_id, material=material, mass=mass, density=density,
                           origin=origin, spacing=spacing, grid_shape=sizes.grid_shape, capacity=sizes.nparticle,
                           nenv=sim._data.nenv, dtype=sim._data.dtype, **history)
    if np.any(scene.particle_id > np.iinfo(np.int32).max):
        raise ValueError('mpm_scene_layout: particle_id exceeds the frame\'s int32 identity')
    parameters = {} if parameters is None else dict(parameters)
    unknown = sorted(set(parameters) - set(PARAMETERS))
    if unknown:
        raise ValueError(f'mpm_scene_layout: unknown material parameters {", ".join(unknown)}; '
                         f'expected {", ".join(PARAMETERS)}')
    frame = {name: np.array(getattr(scene.data, name), dtype=plan.dtypes[name]) for name in PACKED}
    frame['particle_id'] = np.broadcast_to(scene.particle_id.astype(np.int32), plan.shapes['particle_id']).copy()
    slots = scene.material
    for name in PARAMETERS:
        table = parameters.get(name, {})
        values = np.zeros(len(scene.material_ids), plan.dtypes[name])
        for index, label in enumerate(scene.material_ids):
            values[index] = table.get(int(label), 0)
        missing = sorted(set(map(int, table)) - set(map(int, scene.material_ids)))
        if missing:
            raise ValueError(f'mpm_scene_layout: {name} given for absent materials {missing}')
        frame[name] = np.where(slots >= 0, values[np.maximum(slots, 0)], 0).astype(plan.dtypes[name])
    for name in mpm_step_state.CLEAR:
        frame[name] = np.zeros(plan.shapes[name], plan.dtypes[name])
    if 'material_id' in solver.fields:
        shape, dtype = solver.fields['material_id']
        frame['material_id'] = np.broadcast_to(np.maximum(slots, 0), (sim._data.nenv, *shape)).astype(dtype)
    base = {name: value for name, value in frame.items() if name in plan.shapes}
    plan.validate({**solver.read(*plan.shapes), **base}, plan.axes)
    solver.write(**frame)
    return scene
