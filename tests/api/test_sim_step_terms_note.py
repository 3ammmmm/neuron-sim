"""Sim.step with terms saves each term's outputs at once and rolls nothing back; an error raised part way through a
step carries a note that names the failing step, whether its physics step ran and the terms that already wrote."""

from types import SimpleNamespace

import pytest

from neuron_sim.runtime import attach
from neuron_sim.sim import Sim
from tests.api.test_sim_api import XML

WRITES = {'qvel': 'data.qvel'}


def _term(mode, name, writes=WRITES):
    return 'solver', name, SimpleNamespace(mode=mode, writes=writes, reads={}), {}


def _sim(monkeypatch, terms, fail, *, fail_at=0):
    """A Sim whose terms are ``terms``; the term named ``fail`` raises at step ``fail_at`` (from 0). The terms and
    the physics step only record that they ran."""
    sim = Sim(XML, nenv=2)
    sim._terms = tuple(terms)
    ran = []
    steps = [0]

    def call(_sim, topic, name, stage, constants):
        if name == fail and steps[0] == fail_at:
            raise ValueError(f'{name}: bad constant')
        ran.append(name)

    def run_plan(nstep):
        steps[0] += 1
        ran.append('step')

    monkeypatch.setattr(attach, 'call', call)
    monkeypatch.setattr(sim, '_run_plan', run_plan)
    return sim, ran


def test_a_failing_before_term_names_the_terms_that_already_wrote(monkeypatch):
    sim, ran = _sim(monkeypatch, [_term('before', 'first'), _term('before', 'second')], 'second')
    with pytest.raises(ValueError, match='bad constant') as caught:
        sim.step()
    assert ran == ['first']
    note, = caught.value.__notes__
    assert 'step 1 of 1 failed' in note
    assert 'its physics step did not complete' in note
    assert "'solver:first'" in note and 'solver:second' not in note


def test_a_term_that_writes_nothing_is_not_named(monkeypatch):
    terms = [_term('before', 'quiet', writes={}), _term('before', 'second')]
    sim, _ = _sim(monkeypatch, terms, 'second')
    with pytest.raises(ValueError) as caught:
        sim.step()
    note, = caught.value.__notes__
    assert 'no term of this step had written yet' in note


def test_a_failing_after_term_says_the_step_ran(monkeypatch):
    terms = [_term('before', 'first'), _term('after', 'later'), _term('after', 'second')]
    sim, ran = _sim(monkeypatch, terms, 'second', fail_at=3)
    with pytest.raises(ValueError) as caught:
        sim.step(3)
    assert ran == ['first', 'step', 'later', 'second'] * 2 + ['first', 'step', 'later']
    note, = caught.value.__notes__
    assert 'step 3 of 3 failed' in note
    assert 'the physics step of it ran and an after term failed' in note
    assert 'steps 1 to 2 ran in full' in note
    assert "['solver:first', 'solver:later']" in note
