"""Continuous public SHADOW steps on Trainium, with independent post-step images."""

from functools import partial
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.render.lighting import step_shadow
from tests.support.cases import shadow_compare_frames
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

IMAGES = ('shadow_visibility', 'shadow_ray_geomid', 'shadow_geomid', 'shadow_position', 'shadow_rgb')


def _reference(model, entry):
    timestep = np.float32(model.opt.timestep)
    tick = int(entry['time'][0] / timestep)
    expected = shadow_compare_frames.reference(model, entry, tick).expected
    expected.update(qpos=entry['qpos'] + timestep * entry['qvel'], qvel=entry['qvel'], time=entry['time'] + timestep)
    rules = {name: dict(kind='float' if name in ('shadow_rgb', 'shadow_position') else 'exact') for name in expected}
    return expected, rules


def _sequence(model):
    tracks = [shadow_compare_frames.inputs(model, motion, count)
              for motion, count in [('static', 1), ('moving', 7), ('swap', 1)]]
    for group in zip(*tracks, strict=True):
        yield {name: np.concatenate([batch[name] for _, batch in group]) for name in ('qpos', 'qvel')}


def cases(capability, seed):
    if capability != 'step_shadow':
        raise ValueError(capability)
    model = shadow_compare_frames.scene(reverse=True)
    sequence = list(_sequence(model))
    yield dict(capability=capability, name='static_moving_swap', source=model, nenv=len(sequence[0]['qpos']),
               inputs=sequence[0], frames=tuple({} for _ in sequence), extensions=(step_shadow.SHADOW,),
               segments=('step_shadow', 'render_shadow_step', 'shadow_slots', 'shadow_lighting', 'resident_splice'),
               models={}, outputs=(*IMAGES, 'qpos', 'qvel', 'time'), reference=partial(_reference, model))


@pytest.fixture(scope='module', params=['3', '4'], ids=['compare_l3', 'compare_l4'])
def record(request):
    level = request.param
    history = []
    measure = extension_case_runner.measure

    def observe(sim, nenv, required):
        sample = measure(sim, nenv, required)
        history.append(sim.read(*IMAGES))
        return sample

    with patch.object(extension_case_runner, 'measure', observe):
        report = extension_case_runner.run('step_shadow', __name__, levels=level)
    samples = report['project_specific']['static_moving_swap']['levels'][level]['frames']
    assert len(history) == len(samples) == 33
    return samples, history


def test_resident_launches(record):
    for sample in record[0]:
        steps = sample['plan']['steps']
        assert [step['segment'] for step in steps[-2:]] == ['integrate_euler', 'step_shadow']
        assert sum(step['segment'] == 'step_shadow' for step in steps) == 1
        kernels = [launch['kernel'] for launch in steps[-1]['launches']]
        assert kernels.count('render_shadow_step') == kernels.count('shadow_slots')
        assert kernels.count('shadow_slots') == 2 * kernels.count('shadow_lighting')
        assert sample['accounting']['host_segments'] == sample['accounting']['host_copies'] == 0


def test_image_history(record):
    samples, history = record
    for tick, batch in enumerate(_sequence(shadow_compare_frames.scene(reverse=True))):
        sample = samples[tick]
        for name, value in batch.items():
            assert sample['entry_sha256'][name] == extension_case_runner.digest(value)
        for name in IMAGES:
            check = sample['checks'][name]
            assert check['shape'][:4] == [9, 2, 1, 33]
            assert check['actual_sha256'] == extension_case_runner.digest(history[tick][name])
            if tick:
                assert sample['entry_sha256'][name] == samples[tick - 1]['checks'][name]['actual_sha256']


@pytest.mark.parametrize('light,channel,start,stop', [('left', 0, 6, 11), ('right', 2, 16, 22)])
def test_crossing(record, light, channel, start, stop):
    model = shadow_compare_frames.scene(reverse=True)
    slot = model.light(light).id
    pixel = (0, model.camera('center').id, 0, 16)
    for tick, image in enumerate(record[1]):
        visible = not start <= tick < stop
        assert image['shadow_visibility'][pixel][slot] == visible
        assert image['shadow_ray_geomid'][pixel][slot] == (-1 if visible else model.geom('crossing').id)
        assert (image['shadow_rgb'][pixel][channel] > 0) == visible


def test_recovery(record):
    history = record[1]
    for name in IMAGES:
        np.testing.assert_array_equal(history[0][name][0], history[-1][name][0])


def test_fixed_channels(record):
    model = shadow_compare_frames.scene(reverse=True)
    for image in record[1]:
        rgb = image['shadow_rgb']
        np.testing.assert_array_equal(rgb[..., 1], model.light_ambient[:, 1].sum() * model.geom('receiver').rgba[1])
        for name, channel in [('left', 0), ('right', 2)]:
            visible = image['shadow_visibility'][..., model.light(name).id]
            np.testing.assert_array_equal(rgb[..., channel] > 0, visible)
            np.testing.assert_array_equal(rgb[..., channel][~visible], 0)


def test_light_exchange(record):
    history = record[1]
    center = shadow_compare_frames.scene(reverse=True).camera('center').id
    for tick, sign in [(0, 1), (16, 0), (32, -1)]:
        red, _, blue = history[tick]['shadow_rgb'][-1, center, 0, 0]
        assert np.sign(red - blue) == sign
