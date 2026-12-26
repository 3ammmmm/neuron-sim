"""tgs_history_timestep with Options(method="tgs", tgs_contact="history_timestep"): step and history against it."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_tgs_active_rows import SETTINGS, check_commit, committed, contact_ids, entry, stepped


def test_tgs_history_timestep_first_frame():
    sim = stepped(Options(method='tgs', tgs_contact='history_timestep', tgs_anchor_tol=.05, **SETTINGS))
    state, args = entry()
    valid, steps = args['valid'], SETTINGS['substeps']
    assert valid.any()
    duration = np.full((len(valid), steps), state.dt / steps)
    trace = ops.reference('tgs_history_timestep')(
        args['xpos'], args['xquat'], args['linear'], args['angular'], args['inv_mass'], args['inv_inertia'],
        np.zeros_like(args['xpos']), contact_ids(state), args['body'], args['anchor'], args['frame'], args['gap0'],
        args['friction'], np.broadcast_to(valid[..., None], (*valid.shape, steps)).copy(), duration,
        args['iterations'], None, anchor_tol=.05)
    check_commit(sim, *committed(state, trace))
    kept = sim.solver('solver').read('tgs_frame_valid', 'tgs_frame_impulse', 'tgs_frame_timestep')
    assert_array_equal(kept['tgs_frame_valid'], trace.history.valid)
    assert_allclose(kept['tgs_frame_impulse'], trace.history.impulse, rtol=1e-6, atol=1e-9)
    assert_allclose(kept['tgs_frame_timestep'], np.where(trace.history.valid, trace.history.timestep, 0),
                    rtol=1e-6, atol=1e-12)
    sim.step()
