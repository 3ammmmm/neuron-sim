"""noninertial_frame_load as a load term of the rigid step."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops, rigid
from neuron_sim.primitives.vector_math.reference import quat_to_mat
from neuron_sim.rigid.solver import model_overrides
from neuron_sim.sim import Sim
from tests.rigid.wiring.test_disturbance_event import MODEL, NENV, check_load_term

CONSTANTS = dict(acceleration=np.array([.5, 0, -1], np.float32), omega=np.array([0, .3, .4], np.float32),
                 alpha=np.array([[.1, 0, 0], [0, 0, .2]], np.float32))


def _central(model, dtype):
    """The model's central inertia in the body frame, ``(nbody, 3, 3)``, as ``term_state.body_tables`` builds it."""
    rotation = quat_to_mat(np.asarray(model.body_iquat, dtype))
    return (rotation * np.asarray(model.body_inertia, dtype)[..., None, :]) @ rotation.swapaxes(-1, -2)


def test_noninertial_frame_load_term():
    model = Sim(ns.asset(MODEL), NENV, 'reference')._model
    expected = {}

    def load_of(state, dt):
        dtype = state['xipos'].dtype
        cvel = state['cvel']
        rotation = state['xmat'].reshape(NENV, model.nbody, 3, 3)
        offset = state['xipos'] - state['subtree_com'][:, model.body_rootid]
        velocity = cvel[..., 3:] + np.cross(cvel[..., :3], offset)
        central = np.broadcast_to(_central(model, dtype), (NENV, model.nbody, 3, 3))
        inertia = rotation @ central @ rotation.swapaxes(-1, -2)
        # The central inertia in world axes is the same through the model's inertial frame.
        principal = np.asarray(model.body_inertia, dtype)
        ximat = state['ximat']
        assert_allclose(inertia, (ximat * principal[None, :, None, :]) @ ximat.swapaxes(-1, -2),
                        rtol=1e-4, atol=1e-5 * np.abs(inertia).max())
        selected = np.broadcast_to(np.arange(model.nbody) > 0, (NENV, model.nbody))
        mass = np.broadcast_to(np.asarray(model.body_mass, dtype), (NENV, model.nbody))
        result = ops.reference('noninertial_frame_load')(
            state['xipos'], velocity, np.ascontiguousarray(mass), inertia, CONSTANTS['acceleration'],
            CONSTANTS['omega'], CONSTANTS['alpha'], angular_velocity=cvel[..., :3], moment_origin=state['xipos'],
            selected=selected)
        expected['load'] = np.concatenate((result.force, result.moment), axis=-1)
        return expected['load']

    sim = check_load_term('noninertial_frame_load', CONSTANTS, load_of)
    load = sim.solver('rigid').read('noninertial_frame_load_load')['noninertial_frame_load_load']
    assert_array_equal(load, expected['load'])
    assert not np.any(load[:, 0])
    assert np.any(load[:, 1:, 3:])


def _translation_load(options):
    """The term's load after one direct call, with only a linear acceleration of the world frame."""
    constants = dict(acceleration=np.array([1, 0, 0], np.float32), omega=np.zeros(3, np.float32),
                     alpha=np.zeros(3, np.float32))
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    sim.attach(rigid.Options(terms=(ops.Use('noninertial_frame_load', **constants),), **options))
    sim.forward()
    sim.step()
    return sim.solver('rigid').read('noninertial_frame_load_load')['noninertial_frame_load_load']


def test_noninertial_frame_load_uses_each_environment_body_records():
    """A doubled record mass doubles the translation load; the moments about each centre of mass stay zero."""
    model = Sim(ns.asset(MODEL), NENV, 'reference')._model
    tables = model_overrides(model, NENV, np.float32, ('body_mass',))
    plain = _translation_load({})
    doubled = _translation_load({'body_override': {'body_mass': 2 * tables['body_mass']}})
    assert np.any(plain[:, 1:, :3] != 0)
    assert_allclose(doubled[..., :3], 2 * plain[..., :3], rtol=1e-6, atol=1e-7)
    assert_allclose(doubled[..., 3:], plain[..., 3:], rtol=1e-6, atol=1e-7)
