"""pbd_region_centroid as an after term: nodes 0, 1 and 3 pulled toward one centroid target."""

import numpy as np

from tests.pbd.wiring.test_pbd_curve_length import check_missing_constants
from tests.pbd.wiring.test_pbd_region_volume import check_lifted, node_arguments

CONSTANTS = dict(membership=np.array([[True, True, False, True]]), target=np.tile([[[1.4, 1., .6]]], (2, 1, 1)),
                 compliance=np.full((2, 1, 3), 1e-3), fixed_mass=np.full((2, 4), 2.), iterations=3)


def _arguments(state):
    """Mass 1 / inv_mass on dynamic nodes and the given fixed mass on the fixed node 0."""
    keywords = node_arguments(state)
    inv_mass, valid = keywords.pop('inv_mass'), keywords['valid']
    dynamic = valid & (inv_mass > 0)
    mass = np.divide(1, inv_mass, out=CONSTANTS['fixed_mass'].copy(), where=dynamic)
    rest = {key: value for key, value in CONSTANTS.items() if key != 'fixed_mass'}
    return {**keywords, **rest, 'mass': mass, 'fixed': valid & (inv_mass == 0)}


def test_pbd_region_centroid_term():
    check_lifted('pbd_region_centroid', CONSTANTS, _arguments)


def test_pbd_region_centroid_constants():
    check_missing_constants('pbd_region_centroid', CONSTANTS)
