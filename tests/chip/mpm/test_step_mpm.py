"""Continuous elastic PIC through the public Trainium step."""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.mpm.core import step_mpm
from tests.chip.mpm.test_mpm_resident import SEGMENT, XML
from tests.support.cases.mpm_compare_frames import MpmFrames
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip


def cases(capability, seed):
    if capability != 'mpm':
        raise ValueError(capability)
    nenv = 129
    scene = MpmFrames(nenv)
    layout = scene.layout
    initial = scene.incoming(1)
    for name in ('grid_mass', 'grid_momentum', 'grid_force', 'grid_velocity'):
        initial[name].fill(7)
    initial['particle_position'][1, 1, 0] = 3
    force = initial['external_force'].copy()
    force[-1, :, 1] += np.random.default_rng(seed).uniform(.0005, .001)
    outputs = [name for name, value in initial.items() if value.size] + ['time', 'qvel', 'qpos']
    fixed = set(layout.read_only) | {'affine', 'plastic_ratio', 'pressure', 'stress', 'impulse',
                                     'time', 'qpos', 'qvel'}

    def reference(entry):
        dt = np.float32(scene.model.opt.timestep)
        values = {name: entry[name] for name in layout.shapes}
        expected = scene.replay(1 + int(entry['time'][0].item() / dt), values).expected
        velocity = entry['qvel'] + dt * np.float32(scene.model.opt.gravity[2])
        expected.update(time=entry['time'] + dt, qvel=velocity, qpos=entry['qpos'] + dt * velocity)
        target = {name: expected[name] for name in outputs}
        rules = {name: dict(kind='exact' if name in fixed or value.dtype.kind != 'f' else 'float')
                 for name, value in target.items()}
        return target, rules

    yield dict(capability=capability, name='shared_crossing', source=XML, nenv=nenv,
               inputs={'qvel': np.zeros((nenv, 1), np.float32)}, read_inputs=['qpos'],
               extensions=[step_mpm.extension(layout)], initial=initial, segments=[SEGMENT], models={},
               frames=[{}, {'external_force': force}, {}, {}], outputs=outputs, reference=reference)


@pytest.fixture(scope='module')
def trajectory():
    case, = cases('mpm', 0)
    samples = []
    measure = gate.measure

    def observe(sim, nenv, required):
        entry = sim.read(*gate._entry_fields(case))
        sample = measure(sim, nenv, required)
        samples.append((entry, sim.read(*case['outputs'])))
        return sample

    with patch.object(gate, 'measure', observe):
        report = gate.run('mpm', __name__)
    return case, samples, report


def test_transfer_and_refresh(trajectory):
    case, samples, _ = trajectory
    for entry, actual in samples:
        expected, _ = case['reference'](entry)
        inactive = ~expected['deformation_valid']
        empty = expected['grid_mass'] == 0
        for name in ('particle_position', 'particle_velocity', 'deformation_gradient', 'particle_velocity_new',
                     'piola', 'tau', 'slot_force', 'velocity_gradient'):
            np.testing.assert_array_equal(actual[name][inactive], expected[name][inactive], err_msg=name)
        for name in ('grid_mass', 'grid_momentum', 'grid_force', 'grid_velocity', 'free_velocity'):
            np.testing.assert_array_equal(actual[name][empty], expected[name][empty], err_msg=name)
    first, second, third = [actual for _, actual in samples[:3]]
    np.testing.assert_array_equal(first['node_index'][0, 0], first['node_index'][0, 1])
    assert first['grid_mass'][0].sum() == 2.75
    assert (first['grid_mass'][0, :4] > 0).all() and not first['grid_mass'][0, 8:].any()
    assert (second['grid_mass'][0, 8:] > 0).all() and not third['grid_mass'][0, :4].any()
    assert not first['neighbor_valid'][:, 2].any() and not first['neighbor_valid'][1, 1].any()
    assert not np.array_equal(first['particle_velocity_new'][0, 0], case['initial']['particle_velocity'][0, 0])


def test_history_drives_stress(trajectory):
    case, samples, _ = trajectory
    entry, actual = samples[1]
    reset = entry | {'deformation_gradient': case['initial']['deformation_gradient']}
    wrong, rules = case['reference'](reset)
    with pytest.raises(ValueError, match='piola'):
        gate.compare({'piola': actual['piola']}, {'piola': wrong['piola']}, {'piola': rules['piola']}, case['nenv'])


def test_tail_environment_ownership(trajectory):
    case, samples, _ = trajectory
    entry, actual = samples[2]
    expected, rules = case['reference'](entry)
    position = actual['particle_position'].copy()
    position[[0, -1]] = position[[-1, 0]]
    with pytest.raises(ValueError, match='particle_position'):
        gate.compare(actual | {'particle_position': position}, expected, rules, case['nenv'])


def test_invalid_slot_deposit(trajectory):
    case, samples, _ = trajectory
    entry, actual = samples[0]
    expected, rules = case['reference'](entry)
    wrong = entry['particle_valid'].copy()
    wrong[0, 2] = True
    ids = entry['particle_id'].copy()
    ids[0, 2] = ids.max() + 1
    polluted, _ = case['reference'](entry | {'particle_valid': wrong, 'particle_id': ids})
    with pytest.raises(ValueError, match='grid_mass'):
        gate.compare(actual | {'grid_mass': polluted['grid_mass']}, expected, rules, case['nenv'])


@pytest.mark.parametrize('name', ['grid_mass', 'grid_momentum', 'grid_force', 'grid_velocity',
                                  'deformation_gradient', 'particle_velocity', 'plastic_ratio', 'particle_id'])
def test_bad_commit(trajectory, name):
    case, samples, _ = trajectory
    entry, actual = samples[2]
    expected, rules = case['reference'](entry)
    bad = actual[name].copy()
    if name.startswith('grid_'):
        bad[0, :4] = entry[name][0, :4]
    else:
        bad[0, :2] = bad[0, [1, 0]]
    with pytest.raises(ValueError, match=name):
        gate.compare(actual | {name: bad}, expected, rules, case['nenv'])
