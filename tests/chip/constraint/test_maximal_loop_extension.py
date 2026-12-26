"""Public Trainium advances of loaded bars with changing directed tip joints."""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.constraint.maximal import maximal_loop_extension as loops
from neuron_sim.sim import Sim
from neuron_sim.constraint.maximal.supported_loop_step import static as schema
from tests.support.cases import closed_loop_sequence as sequence
from tests.support.cases import loop_step_reference as bars
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

STATE = ('loop_xpos', 'loop_xquat', 'loop_velocity', 'loop_omega')
CAPABILITY = 'closed_loop'
LEVELS = ('3', '4')


def cases(capability, seed):
    """Start from the loaded free prediction, then change only the edge mask."""
    if capability != CAPABILITY:
        raise ValueError('expected closed_loop')
    case = next(sequence.cases(capability, seed))
    graph = case.pop('graph')
    case.pop('sequence')
    initial = {key: case['inputs'].pop(key) for key in schema.BINDING.reads}
    supports = initial['loop_resident'][:, :2]
    frames = [dict(loop_enabled=np.column_stack((supports, sequence.paths(case['nenv'], number))))
              for number in range(1, sequence.PERIOD + 1)]
    yield dict(case, extensions=(loops.extension(graph),), initial=initial, frames=frames)


def _launches(plan, count):
    steps = plan['steps']
    names = [step['segment'] for step in steps]
    assert names[-2:] == ['integrate_euler', schema.SEGMENT] and names.count(schema.SEGMENT) == 1
    launches = [event for step in steps for event in step['launches'] if event['kernel'] == schema.SEGMENT]
    assert [event['nenv'] for event in launches] == [min(128, count - start) for start in range(0, count, 128)]
    assert all(event['executed'] == 'chip' and event['path'] == schema.SEGMENT for event in launches)


def _record(report):
    assert report['capability'] == CAPABILITY and report['case_module'] == __name__
    assert report['levels'] == list(LEVELS)
    case, = cases(CAPABILITY, report['seed'])
    record = report['project_specific'][case['name']]
    assert record['nenv'] == case['nenv'] and record['device'] == 'trn'
    assert list(record['required_segments']) == [schema.SEGMENT]
    assert record['input_sha256'] == {name: gate.digest(value) for name, value in case['inputs'].items()}
    assert set(record['levels']) == set(LEVELS)
    layout = {spec.name: (shape, np.dtype(dtype)) for spec, shape, dtype in
              schema.layout(sequence.GRAPH, case['nenv'], np.float32)}
    for level in record['levels'].values():
        assert min(level['warmup_allocations'].values()) > 0
        previous = {name: gate.digest(value) for name, value in (case['inputs'] | case['initial']).items()}
        for sample, drive in zip(level['frames'], case['frames'], strict=True):
            gate.check_step(sample, case['nenv'], case['segments'])
            _launches(sample['plan'], case['nenv'])
            assert sample['accounting']['copies'] == {'in': 0, 'out': 0}
            previous.update({name: gate.digest(value) for name, value in drive.items()})
            assert previous.items() <= sample['entry_sha256'].items()
            assert sample['checks'].keys() == set(sequence.OUTPUTS)
            enabled = drive['loop_enabled']
            for name, value in {
                'loop_active': enabled,
                'loop_closure': enabled & ~case['initial']['loop_resident'],
                'loop_cycle': enabled & enabled[:, 2:].any(axis=1, keepdims=True),
                'loop_history_id': np.where(enabled, sequence.GRAPH.joint_id, -1),
                'loop_history_body_id': np.where(enabled[..., None], sequence.GRAPH.body_id, -1),
            }.items():
                assert sample['checks'][name]['actual_sha256'] == gate.digest(value)
            for name, check in sample['checks'].items():
                if name in layout:
                    assert (tuple(check['shape']), np.dtype(check['dtype'])) == layout[name]
                if check['dtype'] == 'float32':
                    assert check['kind'] == 'float' and 0 <= check['max_ratio'] <= 1
                else:
                    assert check['kind'] == 'exact' and check['actual_sha256'] == check['reference_sha256']
                if name in sample['entry_sha256']:
                    previous[name] = check['actual_sha256']


@pytest.fixture(scope='module')
def run():
    measure = gate.measure
    simulations = []

    def observe(sim, count, required):
        simulations.append(sim)
        return measure(sim, count, required)

    try:
        with patch.object(gate, 'measure', observe):
            report = gate.run(CAPABILITY, __name__, seed=914)
        first, second = simulations[::sequence.PERIOD]
        assert first is not second and simulations == [first] * sequence.PERIOD + [second] * sequence.PERIOD
        yield report, dict(zip(LEVELS, (first, second), strict=True))
    finally:
        launcher.set_recorder(None)


def test_continuous_levels(run):
    _record(run[0])


def _check(entry, actual, reference):
    expected, rules = reference(entry)
    checks = gate.compare(actual, expected, rules, len(entry['time']))
    enabled = entry['loop_enabled']
    np.testing.assert_array_equal(actual['loop_active'], enabled)
    np.testing.assert_array_equal(actual['loop_cycle'], enabled & enabled[:, 2:].any(axis=1, keepdims=True))
    np.testing.assert_array_equal(actual['loop_closure'], enabled & ~entry['loop_resident'])
    for name in STATE:
        assert actual[name][:, 0].tobytes() == entry[name][:, 0].tobytes()
    for name in ('xpos', 'xquat'):
        np.testing.assert_array_equal(actual[name], expected[name])
    return checks


@pytest.mark.parametrize('level', LEVELS)
def test_loaded_recovery(run, level):
    """Use chip exits, not reference exits, for every subsequent loaded prediction."""
    sim = run[1][level]
    case, = cases(CAPABILITY, run[0]['seed'])
    count = case['nenv']
    sim.reset()
    sim.write(**case['inputs'])
    previous = sequence.initial_state(count, run[0]['seed'], np.float32)
    for number in range(1, sequence.PERIOD + 1):
        loaded = bars.loop_step(previous, number, sequence.paths(count, number))
        drives = dict(zip(STATE, loaded.free, strict=True), loop_enabled=loaded.valid)
        loops.set_inputs(sim, **drives)
        entry = sim.read(*sequence.PUBLIC, *schema.BINDING.reads)
        for name, value in drives.items():
            assert entry[name].tobytes() == value.tobytes()
        sample = gate.measure(sim, count, case['segments'])
        _launches(sample['plan'], count)
        actual = sim.read(*sequence.OUTPUTS)
        _check(entry, actual, case['reference'])
        previous = bars.State(*(actual[name] for name in STATE))


@pytest.mark.parametrize('count', [1, 129])
def test_reset_and_tail(count):
    from neuron_sim.runtime import device as _device

    case, = cases(CAPABILITY, 0)
    frame = next(sequence.sequence(count, frames=1))
    initial = {name: frame.inputs[name] for name in schema.BINDING.reads}
    sim = Sim(sequence.SOURCE, count, 'trn')
    loops.enable(sim, sequence.GRAPH, **initial)
    fields = (*sequence.PUBLIC, *(spec.name for spec in schema.FIELDS))
    original = sim.read(*fields)
    sim.write(**{name: frame.inputs[name] for name in sequence.PUBLIC})
    sim.step(2)
    before = sim.read(*fields)
    sim.reset([count - 1])
    entry = sim.read(*fields)
    for name, value in entry.items():
        assert value[:-1].tobytes() == before[name][:-1].tobytes()
        assert value[-1:].tobytes() == original[name][-1:].tobytes()
    assert not np.array_equal(before['loop_active'][-1], entry['loop_active'][-1])
    _, session = _device._runtime()
    with ExitStack() as stack:
        for method in ('allocate_tensor', 'tensor_read', 'tensor_write', 'tensor_read_to_pybuffer',
                       'tensor_write_from_pybuffer'):
            stack.enter_context(patch.object(type(session), method, side_effect=AssertionError(method)))
        sim.step()
    _launches(launcher.last_run(), count)
    _check(entry, sim.read(*sequence.OUTPUTS), case['reference'])


@pytest.mark.parametrize('fault', ['support', 'repeat', 'xpos', 'xquat'])
def test_reject_fault(fault):
    case, = cases(CAPABILITY, 0)
    entry = case['inputs'] | case['initial']
    actual, _ = case['reference'](entry)
    if fault == 'support':
        actual, _ = case['reference'](dict(entry, loop_resident=np.zeros_like(entry['loop_resident'])))
    elif fault == 'repeat':
        actual, _ = case['reference'](entry | {name: actual[name] for name in STATE})
    else:
        actual[fault] = actual['loop_' + fault][:, :2]
    with pytest.raises(ValueError, match='error/bound|bit mismatch'):
        _check(entry, actual, case['reference'])
