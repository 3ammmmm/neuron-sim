"""Heat exchange at paired FEM and cloth surface samples after each step of the fem-cloth link.

The FEM temperature is the link's own ``fem_temperature`` field; the cloth temperature is ``temperature_cloth``.
"""

from neuron_sim import ops


def entry(fem_position, fem_temperature, cloth_position, cloth_temperature, opt, device, **constants):
    dt = fem_position.dtype.type(opt.timestep)
    result = ops.run('fem_cloth_heat', fem_position=fem_position, fem_temperature=fem_temperature,
                     cloth_position=cloth_position, cloth_temperature=cloth_temperature, dt=dt, device=device,
                     **constants)
    return {'fem_temperature': result.fem.temperature, 'temperature_cloth': result.cloth.temperature}
