"""Continuous mixed-drive public-step case.

Check selective reset, resident launches and same-entry error detection.
"""

from functools import partial

import numpy as np
import pytest

from neuron_sim.runtime import plan, step_extension
from neuron_sim.actuation.core import step_explicit_actuator as drives
from neuron_sim.sim import Sim
from neuron_sim.actuation.core.explicit_actuator.static import MLP, Channel, Motor
from neuron_sim.actuation.core.explicit_actuator import reference as explicit_actuator
from tests.support.extension_case_runner import compare, measure
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

CAPABILITY = 'explicit_actuator'
XML = '''<mujoco><option timestep="0.015625" gravity="0 0 0"/><worldbody><body>
<joint name="slide" type="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body></worldbody>
<actuator><motor joint="slide" gear="2"/><general joint="slide" gainprm="3"/>
<motor joint="slide" gear="-1"/><motor joint="slide"/></actuator></mujoco>'''
GEAR = np.array([2., 1., -1., 1.])
NETWORKS = (
    MLP([[1., -.5, .25], [-.75, .5, -.25]], [.125, -.25], [.75, -.5], .125),
    MLP([[-.5, .25, .5], [1., -.25, -.5]], [.25, .125], [-.25, .5], -.125),
)
CHANNELS = (Channel(0, Motor(4, 8, 3, .25)), Channel(1, delay=3),
            Channel(2, NETWORKS[0]), Channel(3, NETWORKS[1], 1))
EXACT = ('ctrl', 'saved_ctrl', 'explicit_history', 'explicit_next', 'time')
OUTPUTS = (*EXACT, 'explicit_ctrl', 'actuator_force', 'qfrc_actuator', 'qacc', 'qvel', 'qpos')


def replay(sim, entry):
    position, velocity = entry['qpos'].astype(float), entry['qvel'].astype(float)
    data = sim._data.replace(ctrl=entry['ctrl'].astype(float), actuator_length=position * GEAR,
                            actuator_velocity=velocity * GEAR,
                            explicit_history=entry['explicit_history'].astype(float))
    result = explicit_actuator.run(sim._model, data)
    force = result.explicit_ctrl * [1, 3, 1, 1]
    generalized = force @ GEAR[:, None]
    updated = velocity + generalized / 128
    return dict(ctrl=data.ctrl, saved_ctrl=data.ctrl, explicit_history=result.explicit_next,
                explicit_next=result.explicit_next, explicit_ctrl=result.explicit_ctrl, actuator_force=force,
                qfrc_actuator=generalized, qacc=generalized / 2, qvel=updated, qpos=position + updated / 64,
                time=entry['time'].astype(float) + 1 / 64)


def reference(sim, entry):
    values = replay(sim, entry)
    rules = {name: dict(kind='exact' if name in EXACT else 'float') for name in OUTPUTS}
    terms = values['actuator_force'] * GEAR
    rules['qfrc_actuator'] = dict(kind='sum', terms=terms.T[:, :, None], rounds=1)
    return {name: values[name].astype(np.float32) for name in OUTPUTS}, rules


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError(capability)
    count = 129
    numpy_ref = Sim(XML, count, dtype=np.float64)
    drives.enable(numpy_ref, *CHANNELS)
    rng = np.random.default_rng(seed)
    inputs = {name: rng.integers(-8, 9, (count, 1)).astype('f') / 32 for name in ('qpos', 'qvel')}
    controls = rng.integers(-16, 17, (8, count, 4)).astype('f') / 16
    controls[:, :, 0] = np.array([2, -2, .5, -.25, 0, 2, -2, .25])[:, None]
    yield dict(name='motor_fifo_two_networks', capability=capability, source=XML, nenv=count,
               inputs=inputs, frames=[dict(ctrl=action) for action in controls], outputs=OUTPUTS,
               extensions=plan.declarations(numpy_ref._model), segments=[CAPABILITY], models={},
               reference=partial(reference, numpy_ref))


@pytest.mark.parametrize('channel', CHANNELS, ids=['motor', 'fifo', 'network_a', 'network_b'])
def test_individual_response(channel):
    sim = Sim(XML, dtype=np.float64)
    drives.enable(sim, channel)
    forces = []
    for command in (2., -2., .5, -.25, 1., -1.):
        sim.write(ctrl=np.full((1, 4), command))
        sim.step()
        forces.append(sim.read('actuator_force')['actuator_force'][0, channel.actuator])
    assert np.ptp(forces) > 0
    if channel.actuator == 0:
        assert forces[:2] == [3, -3]
    if channel.actuator == 1:
        assert forces == [0, 0, 0, 6, -6, 1.5]


def test_continuous_reference():
    case = next(cases(CAPABILITY, 0))
    sim = Sim(XML, case['nenv'])
    drives.enable(sim, *CHANNELS)
    sim.write(**case['inputs'])
    for frame in case['frames']:
        sim.write(**frame)
        expected, rules = case['reference'](vars(sim._data))
        sim.step()
        compare({name: getattr(sim._data, name) for name in OUTPUTS}, expected, rules, case['nenv'])


def test_reject_double_gain():
    case = next(cases(CAPABILITY, 0))
    sim = Sim(XML.replace('<motor joint="slide" gear="2"/>', '<general joint="slide" gainprm="2"/>'))
    step_extension.enable(sim, *case['extensions'])
    with pytest.raises(ValueError, match='unit transmission'):
        sim.step()


SEGMENTS = dict(actuator_force='actuation', qfrc_actuator='actuation', qacc='acceleration',
                qpos='integrate_euler', qvel='integrate_euler', time='integrate_euler')


def ratios(table, actual, expected):
    result = {}
    for name, segment in SEGMENTS.items():
        field = 'qacc_smooth' if name == 'qacc' else name
        floor, tolerance = table.lookup(segment, field, 'chip')
        result[name] = float(metrics.scaled(actual[name], expected[name], floor).max() / tolerance)
    return result


def test_selective_reset():
    from neuron_sim.actuation.core.explicit_actuator import kernel as kernel_explicit_actuator

    case = next(cases(CAPABILITY, 19))
    count = case['nenv']
    chip = Sim(XML, count, device='trn')
    numpy_ref = Sim(XML, count, dtype=np.float64)
    for sim in (chip, numpy_ref):
        drives.enable(sim, *CHANNELS)
    chip.write(**case['frames'][0])
    chip.step()
    drives.reset(chip)
    chip.write(**case['inputs'])
    numpy_ref.write(**{name: value.astype(float) for name, value in case['inputs'].items()})
    table = metrics.Tolerances.load()
    selected = [1, 128]
    records = []
    queue = np.zeros((count, 4), dtype='f')
    for index, frame in enumerate(case['frames']):
        if index == 4:
            before = chip.read(*OUTPUTS)
            assert np.all(np.any(before['explicit_history'][selected] != 0, axis=1))
            for sim in (chip, numpy_ref):
                drives.reset(sim, selected)
            queue[selected] = 0
            for name, value in chip.read(*OUTPUTS).items():
                before[name][selected] = 0
                assert value.tobytes() == before[name].tobytes(), name
        chip.write(**frame)
        entry = chip.read('qpos', 'qvel', 'time', 'ctrl', 'explicit_history')
        np.testing.assert_array_equal(entry['explicit_history'], queue)
        expected, rules = case['reference'](entry)
        sample = measure(chip, count, case['segments'])
        actual = chip.read(*OUTPUTS)
        compare(actual, expected, rules, count)
        force = actual['actuator_force']
        np.testing.assert_array_equal(force[:, 1], 3 * queue[:, 0])
        queue = np.column_stack((queue[:, 1:3], frame['ctrl'][:, [1, 3]]))
        np.testing.assert_array_equal(actual['explicit_history'], queue)
        if index in (0, 1):
            assert np.all(force[:, 0] == (3 if index == 0 else -3))
        if index >= 3:
            assert np.all(np.any(force != 0, axis=0))
        same = ratios(table, actual, replay(numpy_ref, entry))
        assert max(same.values()) <= 1, same
        numpy_ref.write(ctrl=frame['ctrl'].astype(float))
        numpy_ref.step()
        free = ratios(table, actual, numpy_ref.read(*SEGMENTS))
        records.append(dict(frame=index, same=same, free=free, launches=len(sample['execute_seconds']),
                            wall_seconds=sample['wall_seconds']))
    allocated = kernel_explicit_actuator.build(chip._model).sbuf_allocated
    assert 0 < allocated <= 212984


@pytest.mark.parametrize(('fault', 'field'), [('shift', 'explicit_ctrl'), ('swap', 'explicit_ctrl'),
                                             ('omit', 'qfrc_actuator')])
def test_reject_wrong_step(fault, field):
    case = next(cases(CAPABILITY, 7))
    count = case['nenv']
    entry = dict(case['inputs'], time=np.zeros(count, 'f'), ctrl=case['frames'][3]['ctrl'],
                 explicit_history=np.column_stack([frame['ctrl'][:, 1] for frame in case['frames'][:3]]
                                                  + [case['frames'][2]['ctrl'][:, 3]]))
    expected, rules = case['reference'](entry)
    channels = CHANNELS
    if fault == 'shift':
        entry['explicit_history'][:, 0] = entry['explicit_history'][:, 1]
    if fault == 'swap':
        channels = (*CHANNELS[:2], Channel(2, NETWORKS[1]), Channel(3, NETWORKS[0], 1))
    numpy_ref = Sim(XML, count, dtype=np.float64)
    drives.enable(numpy_ref, *channels)
    wrong, _ = reference(numpy_ref, entry)
    if fault == 'omit':
        wrong['qfrc_actuator'].fill(0)
    with pytest.raises(ValueError, match=field):
        compare(wrong, expected, rules, count)
