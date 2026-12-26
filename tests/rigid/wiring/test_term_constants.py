"""The event and slot tables of the rigid load terms are checked by name before they size the term state.

A scalar ``body_id`` (one event given as ``body_id=3``) or a ``group_id`` with a NaN failed inside the sizing of
the term state with a bare IndexError or ValueError at attach; ``term_state.CONSTANT_CHECKS`` refuses them with
the term and the constant named, at attach and through ``Sim.configure``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.errors import OptionsError
from neuron_sim.rigid import solver
from neuron_sim.rigid.wiring import term_state
from tests.rigid.wiring.test_correlated_external_load import CONSTANTS as CORRELATED
from tests.rigid.wiring.test_disturbance_event import EVENT
from tests.rigid.wiring.test_impulse_envelope import CONSTANTS as IMPULSE

SIM = SimpleNamespace(_data=SimpleNamespace(nenv=2, dtype=np.float32), _model=SimpleNamespace(nbody=4))


def _check(term, constants, **changes):
    term_state.CONSTANT_CHECKS[term](SIM, None, {**constants, **changes})


def test_the_tables_of_the_tests_pass():
    _check('disturbance_event', EVENT)
    _check('impulse_envelope', IMPULSE)
    _check('correlated_external_load', CORRELATED)
    _check('disturbance_event', EVENT, body_id=np.array([[1, 2], [2, 3]]))


@pytest.mark.parametrize('term, constants', [('disturbance_event', EVENT), ('impulse_envelope', IMPULSE),
                                             ('correlated_external_load', CORRELATED)])
def test_a_scalar_body_id_is_refused_by_name(term, constants):
    with pytest.raises(OptionsError, match=f'rigid Options.terms: {term} body_id: expected integers with 1 or 2 '
                                           r'axes, got shape \(\)'):
        _check(term, constants, body_id=3)


def test_a_body_table_per_environment_needs_one_row_per_environment():
    with pytest.raises(OptionsError, match=r'disturbance_event body_id: expected integer \(N,\) or \(2, N\), got '
                                           r'shape \(3, 2\)'):
        _check('disturbance_event', EVENT, body_id=np.ones((3, 2), np.int64))


def test_event_tables_have_one_length():
    with pytest.raises(OptionsError, match='disturbance_event body_id, start, stop: expected one entry per event'):
        _check('disturbance_event', EVENT, stop=np.array([4, 4, 4]))
    with pytest.raises(OptionsError, match='disturbance_event start: expected integers'):
        _check('disturbance_event', EVENT, start=np.array([0., 1.]))


def test_impulse_times_are_finite():
    with pytest.raises(OptionsError, match=r'impulse_envelope stop: expected finite values; entry \(1,\) is inf'):
        _check('impulse_envelope', IMPULSE, stop=np.array([.05, np.inf], np.float32))


def test_group_ids_are_integers_and_nonnegative_on_active_slots():
    with pytest.raises(OptionsError, match='correlated_external_load group_id: expected integers'):
        _check('correlated_external_load', CORRELATED, group_id=np.array([0, np.nan, 1]))
    with pytest.raises(OptionsError, match=r'correlated_external_load group_id: expected IDs >= 0 on the active '
                                           r'slots; entry \(0, 1\) is -1'):
        _check('correlated_external_load', CORRELATED, group_id=np.array([0, -1, 1]))
    # an inactive slot (body 0, the world) takes any group, as the operator ignores it
    _check('correlated_external_load', CORRELATED, group_id=np.array([0, -1, 1]), body_id=np.array([1, 0, 3]))
    with pytest.raises(OptionsError, match=r'correlated_external_load coefficient: expected values in \[-1, 1\]'):
        _check('correlated_external_load', CORRELATED, coefficient=np.array([.5, -1.5, 0], np.float32))


def test_the_solver_runs_the_same_checks():
    assert solver.Solver.CONSTANT_CHECKS is term_state.CONSTANT_CHECKS
    for term in term_state.CONSTANT_CHECKS:
        assert term in solver.OPERATORS, term
