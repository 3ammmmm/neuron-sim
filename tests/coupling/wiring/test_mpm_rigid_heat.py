"""mpm_rigid_heat switched on in the mpm-rigid link, against the reference on the same state, environment by
environment."""

from functools import partial

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
from tests.coupling.mpm_rigid.test_mpm_rigid_step_behaviour import SHAPE, _sim
from tests.coupling.wiring.test_cable_rigid_heat import build, temperatures

CONSTANTS = dict(specific_heat=1.5, body_capacity=4., body_id=np.array([1, 1]),
                 local_point=np.zeros((2, 3), np.float32), conductance=.5)


def test_mpm_rigid_heat():
    temperature = dict(mpm=temperatures(3, 2, 300), body=temperatures(3, 2, 350))
    start = partial(_sim, 'reference', 'support', 3)
    plain = build(mpm_rigid_step, ('mpm', 'rigid'), start, temperature=temperature)
    heated = build(mpm_rigid_step, ('mpm', 'rigid'), start, temperature=temperature,
                   terms=(ops.Use('mpm_rigid_heat', **CONSTANTS),))
    plain.step()
    heated.step()
    before = plain.solver('coupling').read('particle_position', 'particle_mass', 'particle_valid', 'temperature_mpm',
                                           'grid_origin', 'grid_spacing', 'temperature_body')
    pose = plain.read('xpos', 'xquat')
    actual = heated.solver('coupling').read('temperature_mpm', 'temperature_body')
    dtype = before['particle_mass'].dtype
    for env in range(3):
        row = slice(env, env + 1)
        expected = ops.reference('mpm_rigid_heat')(
            before['particle_position'][row], before['particle_mass'][row],
            np.full((1, 2), CONSTANTS['specific_heat'], dtype), before['temperature_mpm'][row],
            before['particle_valid'][row], before['grid_origin'][env], before['grid_spacing'][env], SHAPE,
            dtype.type(plain._model.opt.timestep),
            xpos=pose['xpos'][row], xquat=pose['xquat'][row], body_capacity=np.full((1, 2), 4., dtype),
            body_temperature=before['temperature_body'][row], body_id=CONSTANTS['body_id'][None],
            local_point=CONSTANTS['local_point'][None], conductance=np.full((1, 2), .5, dtype))
        assert_array_equal(actual['temperature_mpm'][row], expected.particle_temperature)
        assert_array_equal(actual['temperature_body'][row], expected.body_temperature)
