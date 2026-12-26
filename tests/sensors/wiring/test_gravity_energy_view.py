"""gravity_energy_view as a query: two ``sim.query`` frames against the operator on a stepped pendulum prop."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.errors import InvalidArgumentError
from tests.sensors.wiring.test_view_material_points import DEVICES, assert_same, batch, stepped

# bodies: world, link1, link2, link3, slider
MEMBERS = np.array([[0, 1, 1, 1, 0], [0, 0, 0, 0, 1]], bool)


@pytest.mark.parametrize('device', DEVICES)
def test_gravity_energy_view_query(device):
    mjm, sim = stepped(device, 'energy')
    mass = mjm.body_mass.astype(np.float32)
    gravity = np.broadcast_to(mjm.opt.gravity.astype(np.float32), (3, 3)).copy()
    origin = np.zeros((3, 3), np.float32)
    members = np.broadcast_to(MEMBERS, (3, *MEMBERS.shape)).copy()
    first = sim.query('gravity_energy_view', members=MEMBERS)
    expected = ops.run('gravity_energy_view', batch(sim, 'xipos'), mass, gravity, origin, members, device=device)
    assert_same(first, expected)
    sim.step(5)
    second = sim.query('gravity_energy_view', members=MEMBERS, previous=first.frame)
    expected = ops.run('gravity_energy_view', batch(sim, 'xipos'), mass, gravity, origin, members,
                       previous=expected.frame, device=device)
    assert_same(second, expected)
    assert np.any(second.group_delta != 0)


FRAME_FIELDS = ('xipos', 'gravity', 'origin', 'body_mass')


@pytest.mark.parametrize('device', DEVICES)
def test_gravity_energy_view_valid_gates_the_frame(device):
    """``valid`` works on every device: rows where it is False measure as usual and keep the previous frame."""
    _, sim = stepped(device, 'energy')
    first = sim.query('gravity_energy_view', members=MEMBERS)
    assert_same(sim.query('gravity_energy_view', members=MEMBERS, valid=np.ones(3, bool)), first)
    sim.step(5)
    valid = np.array([True, False, True])
    plain = sim.query('gravity_energy_view', members=MEMBERS, previous=first.frame)
    gated = sim.query('gravity_energy_view', members=MEMBERS, previous=first.frame, valid=valid)
    for name in plain._fields[:-1]:
        np.testing.assert_array_equal(getattr(gated, name), getattr(plain, name), err_msg=name)
    for name in FRAME_FIELDS:
        np.testing.assert_array_equal(getattr(gated.frame, name)[valid], getattr(plain.frame, name)[valid])
        np.testing.assert_array_equal(getattr(gated.frame, name)[~valid], getattr(first.frame, name)[~valid])


def test_gravity_energy_view_refuses_a_bad_valid_mask():
    _, sim = stepped('reference', 'energy')
    for bad in (np.ones(2, bool), np.ones(3, np.int64)):
        with pytest.raises(InvalidArgumentError, match='valid'):
            sim.query('gravity_energy_view', members=MEMBERS, valid=bad)
