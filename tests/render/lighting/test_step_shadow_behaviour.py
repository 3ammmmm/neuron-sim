"""Post-integration pixel centres coincide with the 33 receiver sites."""

from contextlib import nullcontext
from unittest.mock import patch
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, step_extension
from neuron_sim.render.lighting import step_shadow
from neuron_sim.sim import Sim
from tests.support.cases.shadow_step_reference import check_shadow_boundaries, check_shadow_step, shadow_reference, shadow_scene, shadow_trajectory
from tests.render.lighting.test_render_shadow_step import compiled as compiled

BOUND = 16 * float(np.finfo(np.float32).eps)
LEAVES = ('kinematics', 'com_pos', 'camlight', 'raster', 'render_shadow_step', 'shadow_lighting')


def _scene(tmp_path, reverse=False):
    path = tmp_path / 'receiver.xml'
    mujoco.mj_saveLastXML(str(path), shadow_scene(reverse))
    xml = ElementTree.parse(path).getroot()
    body = xml.find('worldbody/body')
    ElementTree.SubElement(body, 'camera', pos='0 0 1', resolution='33 1', xyaxes='0 1 0 -1 0 0',
                           fovy=str(np.rad2deg(2 * np.arctan(1 / 32))))
    for light in body.findall('light'):
        light.set('diffuse', '1 0 0' if light.get('name') == 'left' else '0 0 1')
        light.set('specular', '0 0 0')
        light.set('ambient', '0 .125 0')
    return mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding='unicode'))


def _trajectory(source, count):
    for tick, states in shadow_trajectory(source, count):
        reference = shadow_reference(source, states, tick, np.float32)
        velocity = np.stack([state.qvel for state in states])
        start = np.stack([state.qpos for state in states]) - source.opt.timestep * velocity
        yield reference, start.astype(np.float32), velocity.astype(np.float32)


def _ratio(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == np.float32
    ratio = np.max(np.abs(actual - expected) / (BOUND * (1 + np.abs(expected))))
    assert ratio <= 1, ratio
    return ratio


def _check(state, reference, selection):
    def pixels(name):
        return state['shadow_' + name][selection, 0, 0]

    assert_array_equal(pixels('geomid'), reference.owner)
    position = _ratio(pixels('position'), reference.pnt)
    visible, blocker = (pixels(name).transpose(0, 2, 1)[:, reference.light_id]
                        for name in ('visibility', 'ray_geomid'))
    check_shadow_step(reference, visible, blocker)
    delta = reference.light_xpos[:, :, None] - reference.pnt[:, None]
    lambert = delta[..., 2] / np.linalg.norm(delta, axis=-1)
    direct = .5 * lambert * np.where(reference.boundary, visible, reference.visible)
    rgb = np.stack((direct[:, 0], np.full_like(direct[:, 0], .125), direct[:, 1]), axis=-1)
    return position, _ratio(pixels('rgb'), rgb)


def _step(sim):
    sim.step()
    record = launcher.last_run()['steps'][-1]
    assert record['segment'] == 'step_shadow'
    if record['device'] == 'sim':
        assert record['execution'] == 'simulator'
        assert tuple(dict.fromkeys(item['kernel'] for item in record['steps'])) == LEAVES
    return step_extension.read_state(sim)


def _replay(source, state, starts, velocities, refs):
    numpy_ref = Sim(source, len(refs), 'reference')
    step_shadow.enable(numpy_ref)
    numpy_ref.reset(qpos=np.concatenate(starts), qvel=np.concatenate(velocities))
    expected = _step(numpy_ref)
    boundary = np.concatenate([ref.boundary[:, np.argsort(ref.light_id)] for ref in refs])
    boundary = boundary.transpose(0, 2, 1)[:, None, None]
    for name in ('shadow_visibility', 'shadow_ray_geomid'):
        assert_array_equal(state[name][~boundary], expected[name][~boundary])
    assert_array_equal(state['shadow_geomid'], expected['shadow_geomid'])
    same = np.all(state['shadow_visibility'] == expected['shadow_visibility'], axis=-1)
    (_ratio(state['shadow_position'], expected['shadow_position']),
     _ratio(state['shadow_rgb'][same], expected['shadow_rgb'][same]))


@pytest.mark.parametrize('level', [pytest.param('reference', marks=pytest.mark.simulator),
                                   pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def test_all_frames(tmp_path, level, request):
    from neuron_sim.runtime import conv as _conv

    source = _scene(tmp_path)
    refs, starts, velocities = zip(*_trajectory(source, 1), strict=True)
    check_shadow_boundaries(refs)
    sim = Sim(source, len(refs), 'reference' if level == 'reference' else 'sim')
    sim.reset(qpos=np.concatenate(starts), qvel=np.concatenate(velocities))
    step_shadow.enable(sim)
    context = nullcontext()
    if level == 'trn2':
        compile_batch = request.getfixturevalue('compiled')
        original = _conv.Kernel.simulate_batch
        seen = set()

        def launch(stage, *args):
            if stage.segment not in LEAVES:
                return original(stage, *args)
            seen.add(stage.segment)
            return compile_batch(stage, *args)

        context = patch.object(_conv.Kernel, 'simulate_batch', launch)
    with context:
        state = _step(sim)
    if level == 'trn2':
        assert seen == set(LEAVES)
    for index, ref in enumerate(refs):
        _check(state, ref, slice(index, index + 1))
    if level != 'reference':
        _replay(source, state, starts, velocities, refs)
    center = state['shadow_rgb'][:, 0, 0, 16]
    assert_array_equal(center[[0, 4, 12, 20, 28, 40]] > 0,
                       [[0, 1, 1], [1, 1, 1], [0, 1, 1], [1, 1, 1], [1, 1, 0], [1, 1, 1]])


@pytest.mark.parametrize(('device', 'count'), [('reference', 1), ('reference', 7),
                                               pytest.param('sim', 1, marks=pytest.mark.simulator),
                                               pytest.param('sim', 7, marks=pytest.mark.simulator)])
def test_consecutive_steps(tmp_path, device, count):
    source = _scene(tmp_path, reverse=True)
    sim = Sim(source, count, device)
    step_extension.enable(sim, step_shadow.SHADOW)
    samples = list(_trajectory(source, count))[2:5]
    check_shadow_boundaries([ref for ref, _, _ in samples])
    sim.reset(qpos=samples[0][1], qvel=samples[0][2])
    for ref, _, _ in samples:
        state = _step(sim)
        _check(state, ref, slice(None))
    before = state['shadow_rgb'].copy()
    state['shadow_rgb'].fill(-1)
    sim.forward()
    assert_array_equal(step_extension.read_state(sim)['shadow_rgb'], before)


@pytest.mark.parametrize(('device', 'count'), [('reference', 129),
                                               pytest.param('sim', 129, marks=pytest.mark.simulator),
                                               pytest.param('sim', 1, marks=pytest.mark.simulator)])
def test_per_light_switches(device, count):
    sim = Sim('''<mujoco><option gravity="0 0 0"/><worldbody>
        <camera pos="0 0 1" resolution="1 1"/>
        <light type="point" pos="0 0 4" diffuse="1 0 0" specular=".25 0 0"/>
        <light type="point" pos="0 0 4" diffuse="0 1 0" castshadow="false" specular="0 0 0"/>
        <light type="point" pos="0 0 4" diffuse="0 0 1" active="false"/>
        <geom type="plane" size="1 1 .125"/>
        <body pos="0 0 2"><joint type="slide" axis="1 0 0"/><geom size=".25"/></body>
        </worldbody></mujoco>''', count, device)
    step_shadow.enable(sim)
    offset = np.zeros((count, 1), np.float32)
    offset[1::2] = 1
    if count > 128:
        offset[-1] = 1
    sim.reset(qpos=offset)
    state = _step(sim)
    mask = state['shadow_visibility'][:, 0, 0, 0]
    assert_array_equal(mask[:, 0], offset[:, 0] != 0)
    assert mask[:, 1].all() and not mask[:, 2].any()
    rgb = state['shadow_rgb'][:, 0, 0, 0]
    _ratio(rgb[:, 0], .625 * (offset[:, 0] != 0))
    _ratio(rgb[:, 1], np.full(count, .5))
    assert_array_equal(rgb[:, 2], 0)


@pytest.mark.parametrize('device', [pytest.param('reference', marks=pytest.mark.simulator),
                                    pytest.param('sim', marks=pytest.mark.simulator)])
def test_moving_source_and_background(device):
    from tests.support import kernel_contract_checks as _testing

    sim = Sim('''<mujoco><option gravity="0 0 0" timestep=".25"/><worldbody>
        <camera pos="0 0 1" resolution="1 1"/><camera pos="3 0 1" resolution="1 1"/>
        <geom type="box" size="1 1 .125" pos="0 0 -.125"/><geom pos="0 0 2" size=".25"/>
        <body><joint type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
        <light type="point" pos="0 0 4" diffuse="1 1 1" specular="0 0 0"/></body>
        </worldbody></mujoco>''', 1, device)
    step_shadow.enable(sim)
    sim.reset(qpos=np.array([[-2]], np.float32), qvel=np.array([[8]], np.float32))
    with _testing.simulator_only() if device == 'sim' else nullcontext():
        blocked = _step(sim)
        clear = _step(sim)
    assert_array_equal(blocked['shadow_rgb'], 0)
    assert_array_equal(blocked['shadow_ray_geomid'].ravel(), [1, -1])
    assert_array_equal(clear['shadow_visibility'].ravel(), [True, False])
    assert_array_equal(clear['shadow_geomid'].ravel(), [0, -1])
    assert_array_equal(clear['shadow_rgb'][:, 1], 0)
    _ratio(clear['shadow_rgb'][0, 0, 0, 0], np.full(3, 2 / np.sqrt(20)))
