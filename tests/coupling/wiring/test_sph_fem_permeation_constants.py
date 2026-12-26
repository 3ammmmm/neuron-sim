"""sph_fem_permeation permeability, smoothing_length and solid_pressure are checked when the term is attached.

The term runs after the step. Its operator refused a negative or NaN permeability, or a smoothing_length that is
not finite and > 0, for the whole batch after the step had advanced, with a message that named neither the term nor
the constant; a NaN solid_pressure made every flux of its face NaN. The coupling CONSTANT_CHECKS now refuse them at
attach and in Sim.configure, naming the term, the constant and the row.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling import solver
from neuron_sim.errors import OptionsError

SIM = SimpleNamespace(_data=SimpleNamespace(nenv=2, dtype=np.float32), _model=SimpleNamespace(nbody=3))
FACES = np.array([[0, 1, 2], [1, 2, 3]], np.int32)
GOOD = dict(faces=FACES, inventory=0., permeability=.5, smoothing_length=.5)


def check(**constants):
    solver.CONSTANT_CHECKS['sph_fem_permeation'](SIM, None, {**GOOD, **constants})


def test_good_constants_pass():
    check()
    check(permeability=np.array([.5, 0.]), smoothing_length=np.array([.5, .25]), solid_pressure=np.zeros((2, 2)))


@pytest.mark.parametrize('constants, match', [
    (dict(permeability=-1.), 'sph_fem_permeation permeability: expected finite values >= 0, got -1.0'),
    (dict(permeability=np.array([[.5, .5], [.5, np.nan]])),
     r'sph_fem_permeation permeability: expected finite values >= 0; row 1 entry \(1,\) is nan'),
    (dict(permeability=np.ones(3)), r'sph_fem_permeation permeability: expected a value broadcastable to \(2, 2\)'),
    (dict(smoothing_length=0.), 'sph_fem_permeation smoothing_length: expected finite values > 0'),
    (dict(smoothing_length=np.array([.5, np.inf])), 'sph_fem_permeation smoothing_length: .*row 1 is inf'),
    (dict(smoothing_length=np.ones((2, 2))), r'smoothing_length: expected a value broadcastable to \(2,\)'),
    (dict(solid_pressure=np.nan), 'sph_fem_permeation solid_pressure: expected finite values'),
    (dict(faces=np.zeros((2, 3))), 'sph_fem_permeation faces: expected integers'),
])
def test_bad_constants_are_refused_with_the_term_and_the_constant(constants, match):
    with pytest.raises(OptionsError, match=match):
        check(**constants)


def test_faces_left_out_by_face_valid_are_not_checked():
    check(permeability=np.array([.5, -1.]), solid_pressure=np.array([0., np.nan]),
          face_valid=np.array([True, False]))
    with pytest.raises(OptionsError, match='sph_fem_permeation permeability'):
        check(permeability=np.array([.5, -1.]), face_valid=np.array([False, True]))
