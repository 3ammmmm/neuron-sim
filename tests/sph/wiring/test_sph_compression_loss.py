"""The ``before`` term ``sph_compression_loss`` against the operator on the frame the step starts from.

The kicked velocity and the temperature raised by the dissipated heat are compared.

Also defines ``CONFIG``, ``state``, ``simulation``, ``one``, ``before_term``, ``after_term`` and
``same``, the small SPH simulation and the expectations the other term tests of this folder import.
"""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.wiring._frame import frame
from tests.runtime.test_step_extension_behaviour import XML

CONFIG = ns.sph.Config(4, 6, origin=(-.5,) * 3, cell_size=.5, viscosity=.03125)
COMPARED = ('pos', 'vel', 'temperature')


def state(config=CONFIG, nenv=2):
    """Four particles inside one support radius; even environments approach, odd ones recede.

    Even environments use support 0.5, odd ones 0.4375, so the step and the glue form two groups.
    """
    data = ns.sph.state(config, nenv)
    data.pos[:] = [[0., 0., 0.], [.25, 0., 0.], [0., .25, .0625], [.1875, .1875, .25]]
    data.vel[:] = [[.5, 0., 0.], [-.5, .125, 0.], [0., -.25, .125], [-.125, .0625, -.25]]
    data.vel[1::2] *= -1
    data.mass[:] = [1., 1.25, .75, 1.]
    data.temperature[:] = [300., 310., 305., 295.]
    data.material_params[..., 1] = .25
    data.support[:] = .5
    data.support[1::2] = .4375
    data.dt[:] = .015625
    return data


def simulation(data, config=CONFIG, terms=()):
    """A reference-device simulation with the SPH advance attached and ``terms`` switched on."""
    sim = ns.Sim(XML, data.nenv, device='reference', dtype=data.dtype)
    sim.attach(ns.sph.Options(config, data, terms=terms))
    return sim


def one(fields, env):
    """Environment ``env`` of every field, keeping the batch axis."""
    return {name: value[env:env + 1] for name, value in fields.items()}


def _check_changed(written, fields):
    for name, value in written.items():
        assert not np.array_equal(value, fields[name]), f'{name} is unchanged; the case does not test the term'


def before_term(data, update, config=CONFIG):
    """The state after one plain step from ``data`` once ``update(frame, dt, solver)`` was written by hand."""
    plain = simulation(data, config)
    solver = plain.solver('sph')
    fields = frame(plain)
    written = update(fields, solver.read('dt')['dt'], solver)
    _check_changed(written, fields)
    solver.write(**written)
    plain.step()
    return solver.read(*COMPARED)


def after_term(data, update, config=CONFIG):
    """The state after one plain step from ``data`` and ``update(frame, dt, solver)`` written by hand."""
    plain = simulation(data, config)
    plain.step()
    solver = plain.solver('sph')
    fields = frame(plain)
    written = update(fields, solver.read('dt')['dt'], solver)
    _check_changed(written, fields)
    solver.write(**written)
    return solver.read(*COMPARED)


def same(sim, expected):
    actual = sim.solver('sph').read(*expected)
    for name, value in expected.items():
        assert_array_equal(actual[name], value, strict=True, err_msg=name)


def test_compression_loss_before_step():
    loss, advance = ops.reference('sph_compression_loss'), ops.reference('sph_particle_step')

    def update(fields, dt, solver):
        vel, temperature = fields['vel'].copy(), fields['temperature'].copy()
        for env in range(len(vel)):
            row = one(fields, env)
            result = loss(row['pos'], row['vel'], row['mass'], row['density'], fields['support'][env], 2.,
                          row['valid'], row['pair'], row['pair_valid'])
            vel[env] = advance(row['pos'], row['vel'], row['mass'], result['force'], 0, dt[env:env + 1],
                               row['valid'])[1][0]
            heat = result['internal_energy_rate'][0] * row['mass'][0] * dt[env] / 1e-3
            temperature[env] += np.where(row['valid'][0], heat, 0).astype(temperature.dtype)
        assert not np.array_equal(temperature, fields['temperature'])
        return {'vel': vel, 'temperature': temperature}

    expected = before_term(state(), update)
    sim = simulation(state(), terms=(ops.Use('sph_compression_loss', sound_speed=2., heat_capacity=1e-3),))
    sim.step()
    same(sim, expected)
