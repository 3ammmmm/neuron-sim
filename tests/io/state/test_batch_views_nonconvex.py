"""Batch views of a Sim with decomposed meshes report contacts on the MJCF geoms, as sim.read does.

The scene is the groove mesh (MJCF geom 0, three convex pieces, model geoms 0 to 2) with a ball (MJCF geom 1,
model geom 3) resting on its top faces.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.io.state import step_batch_views as views
from neuron_sim.runtime import launcher

pytest.importorskip('scipy')

from tests.contact.wiring.test_nonconvex_contacts import ball_resting_on_the_groove  # noqa: E402


@pytest.fixture(autouse=True)
def clear_recorder():
    yield
    launcher.set_recorder(None)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_view_contacts_name_the_mjcf_geoms(device):
    sim = ball_resting_on_the_groove(device)
    views.enable(sim)
    views.publish(sim)
    view = views.snapshot(sim).read()
    valid = view['contact_valid']
    assert valid.any(axis=1).all()
    geom = view['contact_geom']
    assert_array_equal(np.sort(geom[valid], axis=1), np.tile([0, 1], (int(valid.sum()), 1)))
    assert (geom[~valid] == -1).all()
