"""pbd_dihedral constants are checked when the term is attached, and rest angles reach the operator in the step
precision and shape.

The operator takes rest angles of exactly (nenv, nhinge) in the particle precision. The wiring casts and
broadcasts them, so a float64 table on a float32 Sim or one (nhinge,) table for every environment works; a NaN
active angle, an out-of-range hinge or a mask that is not boolean is refused at attach, naming the term and the
constant.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.errors import OptionsError
from neuron_sim.pbd import solver as pbd
from neuron_sim.pbd.wiring import pbd_dihedral

SIM = SimpleNamespace(_data=SimpleNamespace(nenv=2, dtype=np.float32))
OPTIONS = SimpleNamespace(position=np.zeros((2, 4, 3), np.float32))
GOOD = dict(rest_angle=np.full((2, 1), .5), hinges=np.array([[1, 2, 0, 3]]), constraint_valid=np.ones((2, 1), bool),
            iterations=2)


def _check(**changes):
    pbd.Solver.CONSTANT_CHECKS['pbd_dihedral'](SIM, OPTIONS, {**GOOD, **changes})


def test_documented_constants_are_taken():
    _check()
    _check(rest_angle=np.float32(.5), constraint_valid=np.ones(1, bool))
    _check(rest_angle=np.array([.5]))
    # a hinge the mask switches off may hold any angle, as the operator allows
    _check(rest_angle=np.array([[.5], [np.nan]]), constraint_valid=np.array([[True], [False]]))


@pytest.mark.parametrize('changes, match', [
    (dict(rest_angle=np.array([[.5], [np.nan]])), r'pbd_dihedral rest_angle: expected finite values; row 1'),
    (dict(rest_angle=np.ones(3)), r'pbd_dihedral rest_angle: expected a value broadcastable to \(2, 1\)'),
    (dict(rest_angle='flat'), 'pbd_dihedral rest_angle: expected real numbers'),
    (dict(hinges=np.array([[1, 2, 0, 4]])), r'pbd_dihedral hinges: expected node indices 0\.\.3'),
    (dict(hinges=np.array([[1., 2., 0., 3.]])), 'pbd_dihedral hinges: expected integers'),
    (dict(hinges=np.array([1, 2, 0, 3])), 'pbd_dihedral hinges: expected integers with 2 axes and 4 entries'),
    (dict(constraint_valid=np.ones((2, 1))), 'pbd_dihedral constraint_valid: expected booleans'),
    (dict(constraint_valid=np.ones((3, 1), bool)), 'pbd_dihedral constraint_valid: expected booleans broadcastable'),
    (dict(iterations=1.5), 'pbd_dihedral iterations: expected an integer >= 0'),
])
def test_bad_constants_are_refused_by_name(changes, match):
    with pytest.raises(OptionsError, match=rf'^pbd Options\.terms: {match}'):
        _check(**changes)


def test_iterations_alone_need_no_options():
    """``Sim.configure`` and the runtime table test pass only the constants they change."""
    pbd.Solver.CONSTANT_CHECKS['pbd_dihedral'](SIM, None, dict(iterations=3))


def _inputs():
    position = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .25]]] * 2, np.float32)
    original = position.copy()
    original[:, 3, 2] = 0
    return dict(timestep=np.full(2, np.float32(.01)), position=position, original_position=original,
                velocity=np.zeros_like(position), inv_mass=np.ones((2, 4), np.float32), valid=np.ones((2, 4), bool),
                enabled=np.ones(2, bool), device='reference')


def test_the_wiring_casts_and_broadcasts_rest_angles():
    hinges = np.array([[1, 2, 0, 3]])
    exact = pbd_dihedral.run(**_inputs(), rest_angle=np.full((2, 1), .5, np.float32), hinges=hinges,
                             constraint_valid=np.ones((2, 1), bool), iterations=2)
    for rest_angle, valid in ((np.full((2, 1), .5), np.ones((2, 1), bool)),
                              (np.float64(.5), np.ones(1, bool)),
                              (np.array([.5]), True)):
        result = pbd_dihedral.run(**_inputs(), rest_angle=rest_angle, hinges=hinges.tolist(),
                                  constraint_valid=valid, iterations=2)
        assert_array_equal(result['position'], exact['position'])
        assert_array_equal(result['velocity'], exact['velocity'])
        assert result['position'].dtype == np.float32
