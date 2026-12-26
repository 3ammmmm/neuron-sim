"""Restoring a Sim with decomposed meshes keeps the stored contact ids in model (piece) geom ids.

``sim.read('contact_geom')`` reports MJCF geom ids; the restore copies the stored state, so it must not
write those user-facing ids back into the step's own contact rows.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.contact.wiring import _state

pytest.importorskip('scipy')

from tests.contact.wiring.test_nonconvex_contacts import ball_resting_on_the_groove  # noqa: E402

BALL = 3


def test_restore_keeps_piece_ids_in_the_stored_contacts(tmp_path):
    sim = ball_resting_on_the_groove()
    path = tmp_path / 'state.bin'
    sim.save(path)
    sim.restore(path)
    stored = _state.raw(sim, 'contact_geom', 'contact_dist')
    active = stored['contact_dist'] < 0
    assert active.any(axis=1).all()
    # the ball is model geom 3; the stored rows still name it so after the restore
    assert (stored['contact_geom'][active] == BALL).any(axis=1).all()
    reported = sim.read('contact_geom')['contact_geom']
    assert_array_equal(np.sort(reported[active], axis=1), np.tile([0, 1], (int(active.sum()), 1)))
