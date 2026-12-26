"""The step-start wrapper of the rigid load terms: its signature, and the constants attach asks for."""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops, rigid
from neuron_sim.rigid.solver import OPERATORS
from neuron_sim.rigid.wiring import term_state
from neuron_sim.sim import Sim
from tests.rigid.wiring.test_correlated_external_load import CONSTANTS as CORRELATED
from tests.rigid.wiring.test_disturbance_envelope import _constants as envelope_constants
from tests.rigid.wiring.test_disturbance_event import EVENT, MODEL, NENV, term_sim
from tests.rigid.wiring.test_impulse_envelope import CONSTANTS as IMPULSE


def test_at_step_start_shows_the_entry_signature():
    def entry(*, xpos, xquat, device, start, knots=None):
        return dict(xpos=xpos, xquat=xquat, device=device, start=start, knots=knots)

    run = term_state.at_step_start(entry, 'xpos', 'xquat')
    parameters = inspect.signature(run).parameters
    assert list(parameters) == ['sim', 'device', 'start', 'knots']
    assert parameters['start'].default is inspect.Parameter.empty
    assert parameters['knots'].default is None
    assert not any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


def test_load_term_rows_show_their_constants():
    for name in term_state.TERM_STATE:
        stage = OPERATORS[name]
        parameters = inspect.signature(stage.entry).parameters
        assert 'sim' in parameters, name
        assert not {'xpos', 'xquat', 'xipos', 'xmat', 'ximat', 'cvel', 'subtree_com'} & set(parameters), name
        # Body mass and inertia come from each environment's body records, not from the model or the caller.
        assert not {'body_mass', 'body_inertia'} & set(parameters), name
        assert not {'body_mass', 'body_inertia'} & set(stage.reads), name
        assert set(stage.constants) <= set(parameters), name


@pytest.mark.parametrize('name, constants, left_out', [
    ('disturbance_event', EVENT, 'torque'),
    ('disturbance_envelope', envelope_constants(), 'force'),
    ('impulse_envelope', IMPULSE, 'heights'),
    ('correlated_external_load', CORRELATED, 'direction'),
])
def test_missing_constant_is_refused_at_attach(name, constants, left_out):
    sim = Sim(ns.asset(MODEL), NENV, 'reference')
    given = {key: value for key, value in constants.items() if key != left_out}
    with pytest.raises(ValueError, match=left_out):
        sim.attach(rigid.Options(terms=(ops.Use(name, **given),)))


def _stepped(name, constants):
    sim = term_sim(name, constants)
    sim.step(2)
    return sim.read('qpos', 'qvel', 'xfrc_applied')


@pytest.mark.parametrize('name, constants, defaults', [
    ('disturbance_envelope', envelope_constants(), dict(knots=None, values=None)),
    ('correlated_external_load', {key: value for key, value in CORRELATED.items() if key not in ('seed', 'channel')},
     dict(seed=0, channel=0)),
])
def test_optional_constants_take_their_defaults(name, constants, defaults):
    actual, expected = _stepped(name, constants), _stepped(name, {**constants, **defaults})
    assert np.any(actual['xfrc_applied'] != 0)
    for field, value in expected.items():
        assert_array_equal(actual[field], value, err_msg=field)


STEP_INDEXED = ('disturbance_event', 'spatial_load_regions', 'resident_mocap_sequence')


def test_step_count_is_exact_past_float32_time():
    """The index comes from the carried counter: exact where rint(time / timestep) in float32 is off by one."""
    index, after = term_state.step_count(np.array([0, 10221, 2 ** 40], np.uint64))
    assert index.dtype == np.int64 and after.dtype == np.uint64
    assert_array_equal(index, [0, 10221, 2 ** 40])
    assert_array_equal(after, np.array([1, 10222, 2 ** 40 + 1], np.uint64))


def test_step_indexed_terms_carry_a_counter():
    model = SimpleNamespace(nbody=4)
    for name in STEP_INDEXED:
        spec, value = term_state.CARRIED[name](model, 3, np.float32, {})[f'{name}_step']
        assert spec.kind == 'uint64' and spec.shape == (), name
        assert value.dtype == np.uint64, name
        assert_array_equal(value, np.zeros(3, np.uint64), err_msg=name)
        stage = OPERATORS[name]
        assert stage.reads['step'] == f'state.{name}_step', name
        assert stage.writes['step'] == f'state.{name}_step', name
        assert 'data.time' not in stage.reads.values(), name
    assert set(term_state.TERM_STATE) <= set(term_state.CARRIED)
    assert 'resident_mocap_sequence' not in term_state.TERM_STATE
