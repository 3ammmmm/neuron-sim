"""cloth_cable_eyelet on the joined cloth-cable link: the link carries the eyelet coordinates; one call of the row
advances them and adds the eyelet loads to the cloth's applied force and the cable's bound frame."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.cable.wiring.test_cable_buoyancy import close
from tests.coupling.wiring.test_cloth_cable_coupling import call, loads
from tests.coupling.wiring.test_cloth_cable_heat import joined
from tests.coupling.wiring.test_cloth_pbd_heat import NENV, ZERO_LOAD

FACES = np.array([[0, 1, 2], [1, 0, 3]])
USE = ops.Use('cloth_cable_eyelet', coordinate=np.array([1., 2.], np.float32), faces=FACES,
              weights=np.array([.25, .25, .5], np.float32), stiffness=4.)


@pytest.mark.simulator
def test_cloth_cable_eyelet():
    sim = joined(USE, cloth=(ZERO_LOAD,))
    coupling = sim.solver('coupling')
    start = coupling.read('eyelet_coordinate')['eyelet_coordinate']
    close(start, np.broadcast_to(USE.options()['coordinate'], (NENV, 2)))
    cloth = sim.solver('cloth').read('position', 'fixed', 'count')
    snapshot = sim.solver('cable').committed()
    applied, external = loads(sim)
    call(sim, USE)
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    cloth_fixed = cloth['fixed'] | ~present
    reference = ops.reference('cloth_cable_eyelet')
    want_cloth, want_cable, want_coordinate = np.zeros_like(applied), np.zeros_like(external), np.zeros_like(start)
    for env in range(NENV):
        row = slice(env, env + 1)
        held = snapshot['fixed'][row, 0]
        result = reference(cloth['position'][row], snapshot['position'][row, 0], FACES,
                           np.broadcast_to(np.float32([.25, .25, .5]), (1, 2, 3)),
                           snapshot['reference_length'][env, 0], start[row], np.float32([[4.]]),
                           cloth_fixed=cloth_fixed[row], cable_fixed=held)
        want_coordinate[env] = result.coordinate[0]
        want_cloth[env] = np.where(cloth_fixed[env, :, None], 0, result.cloth.node_force[0])
        want_cable[env, 0] = np.where(held[0, :, None], 0, result.cable.node_force[0])
    assert np.any(want_cloth)
    close(coupling.read('eyelet_coordinate')['eyelet_coordinate'], want_coordinate)
    after, moved = loads(sim)
    close(after - applied, want_cloth)
    close(moved - external, want_cable)
    sim.step()


@pytest.mark.simulator
def test_a_nan_cloth_position_skips_its_row():
    """A NaN cloth position on a threaded node of environment 1 neither stops the batch nor loads: the eyelet
    coordinates and the loads of that row stay as they were, and the other rows run as without it."""
    from neuron_sim.runtime import attach

    clean, held = (joined(USE, cloth=(ZERO_LOAD,)) for _ in range(2))
    position = held.solver('cloth').read('position')['position']
    position[1, int(FACES[0, 0]), 0] = np.nan
    attach.write_state(held, **attach.qualified(held, 'cloth', {'position': position}))
    start = held.solver('coupling').read('eyelet_coordinate')['eyelet_coordinate']
    before = loads(held)
    call(clean, USE)
    call(held, USE)
    moved = held.solver('coupling').read('eyelet_coordinate')['eyelet_coordinate']
    np.testing.assert_array_equal(moved[1], start[1])
    close(moved[[0, 2]], clean.solver('coupling').read('eyelet_coordinate')['eyelet_coordinate'][[0, 2]])
    for kept, new, want in zip(before, loads(held), loads(clean), strict=True):
        np.testing.assert_array_equal(new[1], kept[1])
        close(new[[0, 2]], want[[0, 2]])
