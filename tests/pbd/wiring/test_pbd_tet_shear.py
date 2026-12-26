"""pbd_tet_shear as an after term, and the device check the PBD tetrahedron and frame terms of this folder share.

The mixed scene is flat; the rest frame ``REST`` of its four nodes is a unit tetrahedron, so every
tetrahedral term starts far from its rest state.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.pbd.wiring import pbd_tet_shear
from tests.pbd.core.test_pbd_step_state import scene
from tests.pbd.wiring.test_pbd_curve_length import ENABLED, check_continued, check_missing_constants

REST = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
TET = np.array([[0, 1, 2, 3]])


def device_state():
    """Float32 node arrays of a step that stretched the mixed scene by a quarter; the second environment is off."""
    nodes = scene(2, np.float32)
    start = nodes['position']
    return dict(timestep=np.full(2, .5, np.float32), position=start * np.float32(1.25), original_position=start,
                velocity=np.zeros_like(start), inv_mass=nodes['inv_mass'], valid=nodes['valid'], enabled=ENABLED)


def check_device(run, constants):
    """The glue on the simulator agrees with the glue on the reference, both in float32."""
    state = device_state()
    expected = run(**state, device='reference', **constants)
    actual = run(**state, device='sim', **constants)
    for field in ('position', 'velocity'):
        value, target = actual[field], expected[field]
        assert value.dtype == target.dtype == np.float32
        assert np.all(np.abs(value - target) <= 2.**-17 * (1 + np.abs(target))), field
        assert_array_equal(value[~ENABLED], state[field][~ENABLED])
    assert not np.array_equal(expected['position'][ENABLED], state['position'][ENABLED])


CONSTANTS = dict(reference=REST, compliance=np.zeros((2, 1, 2)), tets=TET, axis_pairs=np.array([[0, 1], [1, 2]]),
                 constraint_valid=np.ones((2, 1), bool), iterations=2)


def test_pbd_tet_shear_term():
    check_continued('pbd_tet_shear', CONSTANTS)


def test_pbd_tet_shear_constants():
    check_missing_constants('pbd_tet_shear', CONSTANTS)


@pytest.mark.simulator
def test_pbd_tet_shear_simulator():
    check_device(pbd_tet_shear.run, CONSTANTS)
