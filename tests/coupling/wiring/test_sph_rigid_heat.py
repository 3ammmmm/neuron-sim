"""sph_rigid_heat switched on in the sph-rigid link, against the reference on the same state."""

import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.solver import Link, Options
from tests.coupling.sph_rigid.test_sph_rigid_step_behaviour import CONFIG, scene
from tests.coupling.wiring.test_cable_rigid_heat import temperatures

CONSTANTS = dict(volume=.25, conductivity=2., heat_capacity=3., boundary_volume=.5, body_conductivity=4.,
                 body_heat_capacity=5., smoothing_length=.5)


def _sim(**options):
    sim, data, local, owner = scene('reference', 3)
    data.temperature[:] = temperatures(3, data.temperature.shape[1], 280)
    sim.attach(Options(Link('sph', 'rigid', config=CONFIG, initial=data, boundary_local=local, wall_body_id=owner),
                       temperature=dict(body=temperatures(3, 2, 370)), **options))
    return sim, local, owner


def test_sph_rigid_heat():
    plain, local, owner = _sim()
    heated, _, _ = _sim(terms=(ops.Use('sph_rigid_heat', **CONSTANTS),))
    plain.step()
    heated.step()
    before = plain.solver('coupling').read('pos', 'temperature', 'valid', 'boundary_valid', 'wall_id',
                                           'boundary_pair', 'boundary_pair_valid', 'temperature_body')
    pose = plain.read('xipos', 'xquat')
    particles, bodies = before['temperature'].shape, before['temperature_body'].shape
    samples = before['boundary_valid'].shape
    body_id = np.where(before['boundary_valid'], np.take_along_axis(owner, before['wall_id'], axis=1), 0)
    expected = ops.reference('sph_rigid_heat')(
        before['pos'], np.full(particles, .25, np.float32), before['temperature'], np.full(particles, 2., np.float32),
        np.full(particles, 3., np.float32), before['valid'], local, np.full(samples, .5, np.float32),
        before['boundary_valid'], body_id, pose['xipos'], pose['xquat'], before['temperature_body'],
        np.full(bodies, 4., np.float32), np.full(bodies, 5., np.float32), before['boundary_pair'],
        before['boundary_pair_valid'], np.float32(.5), np.float32(plain._model.opt.timestep))
    actual = heated.solver('coupling').read('temperature', 'temperature_body')
    assert_array_equal(actual['temperature'], expected['temperature'])
    assert_array_equal(actual['temperature_body'], expected['body_temperature'])


def _drawn_sim(heated):
    """The scene above on a body with one geom and a drawn centre of mass (``ns.randomize.Options(com=...)``)."""
    import neuron_sim as ns
    from tests.coupling.sph_rigid.test_sph_rigid_drawn_mass import XML

    _, data, local, owner = scene('reference', 3)
    data.temperature[:] = temperatures(3, data.temperature.shape[1], 280)
    terms = (ops.Use('sph_rigid_heat', **CONSTANTS),) if heated else ()
    link = Options(Link('sph', 'rigid', config=CONFIG, initial=data, boundary_local=local, wall_body_id=owner),
                   temperature=dict(body=temperatures(3, 2, 370)), terms=terms)
    # Options attach once: the drawn centre of mass and the link go in together
    sim = ns.Sim(XML.format(mass=2, inertia=1), 3, 'reference',
                 options=[ns.randomize.Options(com=(.02, .04), seed=3), link])
    speed = np.zeros((3, 6), np.float32)
    speed[:, 0] = .125 + np.arange(3) / 512
    speed[:, 5] = -.375
    sim.write(qvel=speed)
    return sim, local, owner


def test_sph_rigid_heat_drawn_centre_of_mass_keeps_samples_on_body():
    """With a drawn centre of mass the heat exchange places the samples where the sph-rigid step does: on the
    geoms, ``xpos + xmat @ (body_ipos + local)``, not ``xipos + xmat @ local``."""
    plain, local, owner = _drawn_sim(False)
    heated, _, _ = _drawn_sim(True)
    plain.step()
    heated.step()
    before = plain.solver('coupling').read('pos', 'temperature', 'valid', 'boundary_valid', 'wall_id',
                                           'boundary_pair', 'boundary_pair_valid', 'temperature_body')
    pose = plain.read('xipos', 'xquat', 'xpos', 'xmat')
    nenv, nbody = pose['xipos'].shape[:2]
    xmat = np.asarray(pose['xmat'], np.float64).reshape(nenv, nbody, 3, 3)
    record = np.einsum('ebji,ebj->ebi', xmat, pose['xipos'] - pose['xpos'])
    shift = np.asarray(plain._model.body_ipos, np.float64)[None] - record
    assert np.abs(shift).max() > 1e-3, 'the drawn centre of mass must move xipos for the check to mean anything'
    particles, bodies = before['temperature'].shape, before['temperature_body'].shape
    samples = before['boundary_valid'].shape
    body_id = np.where(before['boundary_valid'], np.take_along_axis(owner, before['wall_id'], axis=1), 0)
    on_body = (local + shift[np.arange(nenv)[:, None], body_id]).astype(np.float32)

    def expected(sample_local):
        return ops.reference('sph_rigid_heat')(
            before['pos'], np.full(particles, .25, np.float32), before['temperature'],
            np.full(particles, 2., np.float32), np.full(particles, 3., np.float32), before['valid'], sample_local,
            np.full(samples, .5, np.float32), before['boundary_valid'], body_id, pose['xipos'], pose['xquat'],
            before['temperature_body'], np.full(bodies, 4., np.float32), np.full(bodies, 5., np.float32),
            before['boundary_pair'], before['boundary_pair_valid'], np.float32(.5),
            np.float32(plain._model.opt.timestep))

    actual = heated.solver('coupling').read('temperature', 'temperature_body')
    np.testing.assert_allclose(actual['temperature'], expected(on_body)['temperature'], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual['temperature_body'], expected(on_body)['body_temperature'], rtol=1e-6,
                               atol=1e-6)
