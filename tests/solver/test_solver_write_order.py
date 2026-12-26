"""A solver-topic write that refuses one field stores none: the sleep inputs stay as they were next to a bad
sleep history, and sleep ids the step would index out of range are refused at the write and at attach."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal


def _attached():
    from neuron_sim.sim import Sim
    from neuron_sim.solver.solver import Options, Sleep, SleepExcitation
    from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
    from tests.solver.wiring.test_sleep_excitation import LIMITS
    from tests.solver.wiring.test_sleep_hysteresis import LINKED, bodies

    sleep = Sleep(nbody=3, nedge=1, initial={**bodies(), **LINKED}, wake='excitation',
                  excitation=SleepExcitation(**LIMITS), **PARAMS)
    return Sim(XML, 2, 'reference', options=(Options(sleep=sleep),))


def test_sleep_inputs_are_kept_when_a_history_is_refused():
    sim = _attached()
    before = {name: getattr(sim._data, 'sleep_' + name).copy() for name in ('xfrc_applied', 'activity_load')}
    load = np.full_like(before['xfrc_applied'], .25)
    history = before['activity_load']
    wrong = history.astype(np.float32 if history.dtype == np.float64 else np.float64)
    with pytest.raises(ValueError, match='activity_load: expected shape'):
        sim.solver('solver').write(xfrc_applied=load, activity_load=wrong)
    for name, value in before.items():
        assert_array_equal(getattr(sim._data, 'sleep_' + name), value, err_msg=name)
    sim.solver('solver').write(xfrc_applied=load, activity_load=history)
    assert_array_equal(sim._data.sleep_xfrc_applied, load)


def test_a_history_is_kept_when_a_sleep_input_is_refused():
    sim = _attached()
    before = sim._data.sleep_activity_load.copy()
    load = sim._data.sleep_xfrc_applied
    wrong = load.astype(np.float32 if load.dtype == np.float64 else np.float64)
    with pytest.raises(ValueError, match='xfrc_applied: expected'):
        sim.solver('solver').write(xfrc_applied=wrong, activity_load=before + 1)
    assert_array_equal(sim._data.sleep_activity_load, before)


def _linked(nenv=2, **settings):
    from neuron_sim.sim import Sim
    from neuron_sim.solver.solver import Options, Sleep
    from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML
    from tests.solver.wiring.test_sleep_hysteresis import LINKED, bodies

    initial = {**bodies(nenv), **LINKED, **settings.pop('initial', {})}
    return Sim(XML, nenv, 'reference', options=(Options(sleep=Sleep(nbody=3, nedge=1, initial=initial, **PARAMS,
                                                                    **settings)),))


def _stored(sim, *names):
    return {name: getattr(sim._data, 'sleep_' + name).copy() for name in names}


def _unchanged(sim, before):
    for name, value in before.items():
        assert_array_equal(getattr(sim._data, 'sleep_' + name), value, err_msg=name)


@pytest.mark.parametrize('body', [3, -1])
def test_a_valid_edge_out_of_range_is_refused_and_nothing_changes(body):
    sim = _linked()
    before = _stored(sim, 'edges', 'valid', 'xfrc_applied')
    edges = before['edges'].copy()
    edges[1, 0, 1] = body
    with pytest.raises(ValueError, match=rf'solver solver: sleep: edges\[1, 0, 1\] = {body} .*\[0, nbody=3\)'):
        sim.solver('solver').write(edges=edges, xfrc_applied=np.full_like(before['xfrc_applied'], .25))
    _unchanged(sim, before)


def test_validating_a_slot_that_holds_a_bad_edge_is_refused():
    sim = _linked()
    edges, valid = sim._data.sleep_edges.copy(), sim._data.sleep_valid.copy()
    edges[:] = -1
    valid[:] = False
    sim.solver('solver').write(edges=edges, valid=valid)          # a slot that is not valid may hold -1
    before = _stored(sim, 'edges', 'valid')
    with pytest.raises(ValueError, match=r'edges\[0, 0, 0\] = -1 of a slot with valid True'):
        sim.solver('solver').write(valid=np.ones_like(valid))
    _unchanged(sim, before)


def test_an_enabled_attachment_out_of_range_is_refused_and_nothing_changes():
    sim = _linked(nsupport=1, nattachment=1)
    before = _stored(sim, 'attachments', 'enabled')
    assert np.all(before['attachments'] == -1) and not before['enabled'].any()
    solver = sim.solver('solver')
    for row, column in (([0, 3], 'body'), ([1, 0], 'support')):
        attachments = np.broadcast_to(np.array(row, before['attachments'].dtype), before['attachments'].shape)
        with pytest.raises(ValueError, match=rf'attachments\[0, 0\] \({column} column\)'):
            solver.write(attachments=attachments.copy(), enabled=np.ones_like(before['enabled']))
        _unchanged(sim, before)
    with pytest.raises(ValueError, match=r'attachments\[0, 0\] \(support column\) = -1 of a slot with enabled True'):
        solver.write(enabled=np.ones_like(before['enabled']))
    _unchanged(sim, before)
    attachments = np.broadcast_to(np.array([0, 2], before['attachments'].dtype), before['attachments'].shape)
    solver.write(attachments=attachments.copy(), enabled=np.ones_like(before['enabled']))
    assert_array_equal(sim._data.sleep_attachments, attachments)


def test_a_valid_contact_body_out_of_range_is_refused():
    sim = _linked(contacts=2)
    before = _stored(sim, 'contact_body', 'contact_valid')
    body = np.zeros_like(before['contact_body'])
    body[0, 1] = [1, 7]
    valid = np.ones_like(before['contact_valid'])
    with pytest.raises(ValueError, match=r'contact_body\[0, 1, 1\] = 7'):
        sim.solver('solver').write(contact_body=body, contact_valid=valid)
    _unchanged(sim, before)
    valid[0, 1] = False                       # a slot that is not valid may hold any id
    sim.solver('solver').write(contact_body=body, contact_valid=valid)
    assert_array_equal(sim._data.sleep_contact_body, body)


def test_bad_starting_edges_are_refused_at_attach():
    from neuron_sim.errors import OptionsError

    edges = np.broadcast_to(np.array([[0, 5]], np.int32), (2, 1, 2)).copy()
    with pytest.raises(OptionsError, match=r'^solver Options\.sleep: initial: edges\[0, 0, 1\] = 5'):
        _linked(initial={'edges': edges})
