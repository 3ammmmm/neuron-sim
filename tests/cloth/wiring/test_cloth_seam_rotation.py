"""cloth_seam_rotation as a term: twist springs across the seams of the shuffled strip push the nodes before
each step."""

import numpy as np

from neuron_sim import ops
from tests.cloth.core.test_cloth_batch_state import SIDES
from tests.cloth.wiring import case

CONSTANTS = dict(stiffness=np.array([2., 1., .5], np.float32), damping=.25)
USE = ops.Use('cloth_seam_rotation', **CONSTANTS)
FIELDS = {'cloth_seam_angle': np.array([0., .5, -.25], np.float32)}


def frames(state, row):
    """Seam frames (S, 2, 3, 2) of one row: each side's stitched edge and the third corner of its face."""
    faces, slots = state['faces'][row], list(state['face_id'][row])
    nodes = [[[faces[slots.index(face)][(corner + turn) % 3] for turn in range(3)] for face, corner in SIDES[seam]]
             for seam in state['seam_id'][row]]
    return np.repeat(np.array(nodes)[..., None], 2, axis=-1)


def expected(state):
    angle, force = state['cloth_seam_angle'].copy(), np.zeros_like(state['position'])
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        order = state['seam_id'][row]
        result = ops.reference('cloth_seam_rotation')(
            state['position'][live], state['velocity'][live], frames(state, row), 0.,
            stiffness=CONSTANTS['stiffness'][order], damping=CONSTANTS['damping'], fixed=state['fixed'][live],
            active=state['seam_active'][row:row + 1], previous_angle=state['cloth_seam_angle'][row:row + 1])
        angle[row], force[live] = result.angle[0], result.node_force
    return {'cloth_seam_angle': angle, 'cloth_applied_force': force}


def test_cloth_seam_rotation_term():
    model, snapshot = case.seamed()
    before, called, _ = case.check_before_term(model, snapshot, USE, expected, fields=FIELDS)
    assert before['seam_active'].any() and not before['seam_active'].all()
    assert not np.array_equal(called['cloth_seam_angle'], before['cloth_seam_angle'])
