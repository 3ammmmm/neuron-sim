"""tgs_frame_warmstart with Options(method="tgs", tgs_warmstart=True): history and seeded frame against it."""

from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, contact_ids, entry, stepped

TOLERANCE = .05


def saved(state, args, trace):
    save = ops.reference('tgs_frame_warmstart', 'save_frame_history')
    return save(contact_ids(state), args['body'], args['anchor'], args['valid'], args['frame'],
                trace.contact_impulse.sum(axis=2), state.dt)


def test_tgs_frame_warmstart_two_frames():
    sim = stepped(Options(method='tgs', tgs_warmstart=True, tgs_anchor_tol=TOLERANCE, **SETTINGS))
    state, args = entry()
    assert args['valid'].any()
    trace = tgs_contact_joint(**args)
    check_commit(sim, *committed(state, trace))
    history = saved(state, args, trace)
    solver = sim.solver('solver')
    kept = solver.read('tgs_frame_valid', 'tgs_frame_contact_id', 'tgs_frame_impulse')
    assert_array_equal(kept['tgs_frame_valid'], history.valid)
    assert_array_equal(kept['tgs_frame_contact_id'][history.valid], history.contact_id[history.valid])
    assert_allclose(kept['tgs_frame_impulse'], history.impulse, rtol=1e-6, atol=1e-9)

    current = sim.read('qpos', 'qvel')
    state, args = entry(qpos=current['qpos'], qvel=current['qvel'])
    previous = history._replace(timestep=state.dt)

    def seed(linear, angular, arm):
        result = ops.reference('tgs_frame_warmstart')(
            contact_ids(state), args['body'], args['anchor'], args['valid'], args['frame'], args['friction'], arm,
            linear, angular, args['inv_mass'], args['inv_inertia'], state.dt, 0, previous, anchor_tol=TOLERANCE)
        assert (result.source >= 0).any()
        linear[...], angular[...] = result.linear, result.angular
        return result.impulse

    sim.step()
    check_commit(sim, *committed(state, tgs_contact_joint(**args, seed=seed)))
