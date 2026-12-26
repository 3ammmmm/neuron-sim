"""pbd_volume_step as an after term: the lifted tetrahedron toward volume 0.6 at full strength."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import TET, check_lifted, node_arguments

CONSTANTS = dict(endpoints=TET, rest_volume=np.full((2, 1), .6), strength=np.ones((2, 1)),
                 constraint_valid=np.ones((2, 1), bool), iterations=3)


def _arguments(state):
    """The operator's valid is the element participation; every node of the scene is valid."""
    keywords = node_arguments(state)
    assert keywords.pop('valid').all()
    rest = {key: value for key, value in CONSTANTS.items() if key != 'constraint_valid'}
    return {**keywords, **rest, 'valid': CONSTANTS['constraint_valid']}


def test_pbd_volume_step_term():
    check_lifted('pbd_volume_step', CONSTANTS, _arguments)


def test_pbd_volume_step_constants():
    check_missing_constants('pbd_volume_step', CONSTANTS)
