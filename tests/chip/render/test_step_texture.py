"""Independent pre-integration texture and post-integration shadow publications."""

from copy import copy
from dataclasses import replace
from functools import partial
from itertools import groupby

import mujoco
import numpy as np
import pytest

from neuron_sim.render.lighting import step_shadow
from neuron_sim.render.texture import step_texture
from neuron_sim.sim import Sim
from tests.support.cases.render_chain import OUTPUTS, Frame, replay, schedule
from tests.support.extension_case_runner import compare, measure, warm_up
from tests.support.cases import texture_sequence
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

TEXTURE = replace(step_texture.CHAIN, outputs=OUTPUTS)
FIELDS = OUTPUTS + step_shadow.BINDING.writes + ('raster_uv', 'qpos', 'qvel', 'time', 'flags', 'overflow_count')
SEGMENTS = ('camlight', 'raster', 'render_texture_step', 'step_shadow', 'render_shadow_step', 'shadow_lighting')


def _resources(frame):
    return tuple(getattr(frame.source, name).tobytes() for name in
                 ('light_diffuse', 'geom_matid', 'mat_texid', 'tex_data'))


def _reference(source, entry):
    start = entry['qpos']
    dt = np.float32(source.opt.timestep)
    end = start + dt * entry['qvel']
    white = copy(source)
    white.tex_data[:] = 255
    surface, shadow = replay((Frame('texture', source, start), Frame('shadow', white, end)))
    assert not surface['near'].any() and not shadow['near'].any()
    owner = surface['raster_geomid']
    shade = .3 + .7 * np.maximum(0, surface['raster_normal'] @ -source.light_dir[0])
    base = source.geom_rgba[owner, :3] * shade[..., None]
    modulation = np.where(surface['sampled'][..., None], surface['texture'], 1.)
    rgb = np.where(surface['valid'][..., None], base * modulation, 0.)
    expected = dict(raster_geomid=owner, raster_depth=surface['raster_depth'], raster_normal=surface['raster_normal'],
                    raster_rgb=rgb, raster_uv=surface['uv'], shadow_geomid=shadow['raster_geomid'],
                    shadow_visibility=shadow['visibility'], shadow_ray_geomid=shadow['ray_geomid'],
                    shadow_position=shadow['position'], shadow_rgb=shadow['raster_rgb'],
                    qpos=end, qvel=entry['qvel'], time=entry['time'] + dt,
                    flags=np.zeros_like(entry['flags']), overflow_count=np.zeros_like(entry['overflow_count']))
    planes = {name: value.astype(np.float32) if value.dtype.kind == 'f' else value for name, value in expected.items()}
    rules = {name: dict(kind='exact' if value.dtype.kind != 'f' or name in ('qvel', 'raster_uv') else 'float')
             for name, value in planes.items()}
    return planes, rules


def cases(capability, seed):
    """Batch adjacent equal resources; the two steps share the scheduled pose at their boundary."""
    for _, group in groupby(schedule(seed), _resources):
        frames = list(group)
        source = frames[0].source
        center = np.concatenate([frame.qpos for frame in frames])
        velocity = np.broadcast_to(np.array([0., 62.5, -62.5, 62.5], np.float32), center.shape).copy()
        delta = velocity * np.float32(source.opt.timestep)
        start = center - delta
        images = replay([Frame('entry', source, start), Frame('next', source, start + delta)])
        drives = tuple(dict(raster_uv=image['uv'].astype(np.float32)) for image in images)
        yield dict(capability=capability, name='_'.join(frame.name for frame in frames), source=source,
                   nenv=len(start), inputs=dict(qpos=start, qvel=velocity), frames=drives, initial=drives[0],
                   extensions=(TEXTURE, step_shadow.SHADOW), read_inputs=('flags', 'overflow_count'),
                   outputs=FIELDS, reference=partial(_reference, source), segments=SEGMENTS,
                   models=dict(camlight='humanoid', raster='humanoid'))


@pytest.mark.parametrize('seed', [0, 17])
def test_sequence_coverage(seed):
    frames = list(schedule(seed))
    images = replay(frames)
    assert any((~image['valid']).any() for image in images)
    assert any((image['visibility'][..., 0] != image['visibility'][..., 1]).any() for image in images)
    changes = {frame.name: (before, after) for frame, before, after in zip(frames[1:], images[:-1], images[1:],
                                                                         strict=True)}
    for phase, field in [('enter', 'visibility'), ('exit', 'visibility'), ('camera', 'uv'), ('point', 'direct'),
                         ('sun', 'direct'), ('texture', 'texture'), ('material', 'ambient')]:
        before, after = changes[phase]
        assert not np.array_equal(before[field], after[field]), phase
    batches = list(cases('render_chain', seed))
    assert '_'.join(case['name'] for case in batches) == '_'.join(frame.name for frame in frames)
    for case in batches:
        count = case['nenv']
        entry = dict(**case['inputs'], time=np.zeros(count, np.float32), flags=np.zeros(count, np.int32),
                     overflow_count=np.zeros((count, 1), np.int32))
        for drive in case['frames']:
            entry, rules = case['reference'](entry)
            assert entry.keys() == rules.keys() == set(FIELDS)
            np.testing.assert_array_equal(drive['raster_uv'], entry['raster_uv'])


def _order(steps, lights):
    phases = ['camlight', 'raster', 'render_texture_step', 'integrate_euler', 'step_shadow']
    assert [step['segment'] for step in steps if step['segment'] in phases] == phases
    assert steps[-1]['segment'] == 'step_shadow'
    for step in steps:
        if step['segment'] in phases[:-1]:
            assert step['segment'] in [event['kernel'] for event in step['launches']]
    launches = steps[-1]['launches']
    kernels = [event['kernel'] for event in launches]
    assert kernels[:3] == ['kinematics', 'com_pos', 'camlight']
    first_commit = kernels.index('resident_splice')
    assert all(kernel == 'resident_splice' for kernel in kernels[first_commit:])
    commits = [event['path'].split('/')[1] for event in launches[first_commit:]]
    assert tuple(key for key, _ in groupby(commits)) == step_shadow.BINDING.writes
    blocks = 0
    for index, event in enumerate(launches[:first_commit]):
        if event['kernel'] != 'shadow_receivers':
            continue
        prefix = event['path'].removesuffix('/gather')
        raster = prefix.rsplit('/', 1)[0] + '/raster'
        assert any(item['path'] == raster and item['kernel'] == 'raster' for item in launches[:index])
        expected = [(f'{prefix}/{role}_{slot}', kernel) for slot in range(lights)
                    for role, kernel in [('light', 'render_shadow_step'), ('slot', 'shadow_slots')]]
        expected.append((prefix + '/shade', 'shadow_lighting'))
        assert [(item['path'], item['kernel']) for item in launches[index + 1:index + 1 + len(expected)]] == expected
        blocks += 1
    assert blocks == kernels.count('shadow_lighting') > 0
    assert blocks * lights == kernels.count('render_shadow_step')


@pytest.fixture(scope='module')
def measured():
    case = next(item for item in cases('render_chain', 17) if item['name'] == 'texture')
    sim, allocations = warm_up(case)
    assert allocations['bytes'] > 0
    sim.reset()
    sim.write(**case['inputs'])
    history = []
    for drive in case['frames']:
        sim.write(**drive)
        entry = sim.read('qpos', 'qvel', 'time', 'flags', 'overflow_count')
        expected, rules = case['reference'](entry)
        sample = measure(sim, case['nenv'], SEGMENTS)
        actual = sim.read(*FIELDS)
        compare(actual, expected, rules, case['nenv'])
        steps = sample['plan']['steps']
        history.append((actual, expected, rules, steps))
    return history


def test_device_frames(measured):
    for actual, expected, _, steps in measured:
        _order(steps, expected['shadow_visibility'].shape[-1])
        for prefix in ('raster', 'shadow'):
            miss = expected[prefix + '_geomid'] < 0
            assert miss.any() and not miss.all()
            for name in FIELDS:
                if name.startswith(prefix + '_'):
                    np.testing.assert_array_equal(actual[name][miss], expected[name][miss])
    np.testing.assert_array_equal(measured[0][0]['shadow_geomid'], measured[1][0]['raster_geomid'])


@pytest.mark.parametrize('name', ['raster_depth', 'raster_geomid', 'raster_uv', 'raster_rgb', 'shadow_position',
                                  'shadow_rgb', 'shadow_visibility', 'shadow_ray_geomid', 'qpos', 'time'])
def test_reject_previous_frame(measured, name):
    actual, expected, rules, _ = measured[1]
    stale = dict(actual, **{name: measured[0][0][name]})
    with pytest.raises(ValueError, match=name):
        compare(stale, expected, rules, len(expected['qpos']))


@pytest.mark.parametrize('pair', [('raster', 'render_texture_step'), ('integrate_euler', 'step_shadow')])
def test_reject_swapped_phases(measured, pair):
    actual, _, _, steps = measured[0]
    broken = steps.copy()
    names = [step['segment'] for step in steps]
    first, second = map(names.index, pair)
    broken[first], broken[second] = broken[second], broken[first]
    with pytest.raises(AssertionError):
        _order(broken, actual['shadow_visibility'].shape[-1])


def test_reject_swapped_lights(measured):
    actual, expected, rules, _ = measured[0]
    swapped = dict(actual, shadow_visibility=actual['shadow_visibility'][..., ::-1])
    with pytest.raises(ValueError, match='shadow_visibility'):
        compare(swapped, expected, rules, len(expected['qpos']))


CHAIN = step_texture.resident_chain()


def _scene(original):
    source = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 0" timestep=".125"><flag contact="disable"/></option>
      <asset>
        <texture name="wide" type="2d" builtin="flat" width="7" height="4"/>
        <texture name="gap" type="2d" builtin="flat" width="3" height="2"/>
        <texture name="tall" type="2d" builtin="flat" width="5" height="6"/>
        <material name="cool" texture="tall"/><material name="warm" texture="wide"/>
      </asset><worldbody>
        <camera pos="0 0 4" fovy="60" resolution="11 7"/>
        <camera pos=".125 0 -4" quat="0 0 1 0" fovy="60" resolution="11 7"/>
        <body mocap="true"><geom type="box" size="1.32 .83 .1" material="warm" rgba=".8 .5 .7 1"/></body>
        <body mocap="true"><geom type="box" size="1.05 1.18 .1" material="cool" rgba=".4 .9 .6 1"/></body>
        <body><joint type="slide" axis="1 0 0"/>
          <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
      </worldbody></mujoco>''')
    source.tex_data[:] = original.tex_data
    return source


def _surfaces(source, entry):
    frames = []
    local = copy(source)
    for pose, materials in zip(entry['mocap_pos'], entry['geom_matid'], strict=True):
        local.geom_matid[:] = materials
        frames.append(texture_sequence.render(local, {'mocap_pos': pose[None]}))
    return frames


def _images(source, entry):
    frames = _surfaces(source, entry)
    expected = {name: np.concatenate([getattr(frame, name) for frame in frames])
                for name in CHAIN.outputs}
    uv = np.concatenate([frame.raster_uv for frame in frames])
    np.testing.assert_array_equal(entry['raster_uv'], uv)
    return expected


def _texture_reference(source, entry):
    expected = _images(source, entry)
    expected.update(qpos=entry['qpos'] + entry['qvel'] * np.float32(source.opt.timestep),
                    qvel=entry['qvel'], time=entry['time'] + np.float32(source.opt.timestep))
    return expected, {name: {'kind': 'exact' if name in ('raster_geomid', 'qvel', 'time') else 'float'}
                      for name in expected}


def texture_cases(capability, seed):
    sequence = list(texture_sequence.cases(capability, seed))
    source = _scene(sequence[0]['source'])
    for index, start in enumerate(sequence):
        frames = []
        for item in sequence[index:] + sequence[:index]:
            pose = np.roll(item['inputs']['mocap_pos'], index, axis=0)
            materials = np.tile(item['source'].geom_matid, (len(pose), 1))
            materials[index % len(pose)] = materials[index % len(pose), ::-1].copy()
            image = texture_sequence.render(source, {'mocap_pos': pose})
            frames.append(dict(mocap_pos=pose, geom_matid=materials, raster_uv=image.raster_uv))
        velocity = np.array([[.25], [-.5], [.125]], np.float32) * (index + 1)
        initial = {name: frames[-1][name] for name in ('geom_matid', 'raster_uv')}
        yield dict(name=start['name'], capability=capability, source=source, nenv=len(velocity),
                   inputs=dict(qpos=np.zeros_like(velocity), qvel=velocity), frames=frames,
                   extensions=(CHAIN,), initial=initial,
                   outputs=(*CHAIN.outputs, 'qpos', 'qvel', 'time'),
                   segments=('raster', 'texture_valid', 'texture_material_index', 'render_texture_step'),
                   models={'raster': 'boxstack'}, reference=partial(_texture_reference, source))


@pytest.fixture(scope='module')
def trajectory():
    case = next(texture_cases('texture', 19))
    sim = Sim(case['source'], case['nenv'], device='trn')
    step_texture.enable(sim, **case['initial'])
    sim.write(**case['inputs'])
    fields = gate._entry_fields(case)
    start = sim.read(*fields)
    sim.write(**case['frames'][0])
    sim.step()
    sim.reset()
    sim.write(**case['inputs'])
    for name, value in sim.read(*fields).items():
        np.testing.assert_array_equal(value, start[name])
    records = []
    for frame in case['frames']:
        sim.write(**frame)
        entry = sim.read(*fields)
        reference, rules = case['reference'](entry)
        sample = gate.measure(sim, case['nenv'], case['segments'])
        actual = sim.read(*case['outputs'])
        gate.compare(actual, reference, rules, case['nenv'])
        records.append((actual, reference, rules, sample))
    return sim, case, records


@pytest.mark.parametrize('index', range(6))
def test_current_surface(trajectory, index):
    _, case, records = trajectory
    actual, _, _, sample = records[index]
    gate.check_step(sample, case['nenv'], case['segments'])
    hit = actual['raster_geomid'] >= 0
    assert hit.any(axis=(-1, -2)).all() and (~hit).any(axis=(-1, -2)).all()
    np.testing.assert_array_equal(actual['raster_rgb'][~hit], 0)
    assert np.all(actual['raster_rgb'][hit] > 0)
    pixels = np.nonzero(hit)
    env = pixels[0]
    frame = case['frames'][index]
    table = frame['geom_matid']
    materials = table[env, actual['raster_geomid'][pixels]]
    assert set(materials) == {0, 1}
    surfaces = _surfaces(case['source'], frame)
    np.testing.assert_array_equal(materials, np.concatenate([view.material for view in surfaces])[pixels])
    np.testing.assert_array_equal(hit, np.concatenate([view.texture >= 0 for view in surfaces]))
    if index == 3:
        previous = records[index - 1][0]
        prior = case['frames'][index - 1]
        np.testing.assert_array_equal(prior['mocap_pos'], frame['mocap_pos'])
        np.testing.assert_array_equal(prior['raster_uv'], frame['raster_uv'])
        np.testing.assert_array_equal(prior['geom_matid'][:, ::-1], table)
        np.testing.assert_array_equal(previous['raster_geomid'], actual['raster_geomid'])
        assert np.any(previous['raster_rgb'] != actual['raster_rgb'], axis=(-3, -2, -1)).all()


def test_physics_without_render(trajectory):
    _, case, records = trajectory
    plain = Sim(case['source'], case['nenv'], device='trn')
    plain.write(**case['inputs'])
    for frame, (actual, _, _, _) in zip(case['frames'], records, strict=True):
        plain.write(mocap_pos=frame['mocap_pos'])
        plain.step()
        for name, value in plain.read('qpos', 'qvel', 'time').items():
            np.testing.assert_array_equal(value, actual[name])
        assert not plain.read('raster_rgb')['raster_rgb'].any()


@pytest.mark.parametrize('fault', ['swap', 'stale_uv', 'missing_commit'])
def test_reject_wrong_frame(trajectory, fault):
    sim, case, records = trajectory
    index = 1
    _, expected, rules, _ = records[index]
    frame = case['frames'][index].copy()
    if fault == 'swap':
        frame['geom_matid'] = frame['geom_matid'][:, ::-1].copy()
    if fault == 'stale_uv':
        frame['raster_uv'] = case['frames'][index - 1]['raster_uv']
    sim.reset()
    sim.write(**case['inputs'])
    sim.write(**case['frames'][index - 1])
    sim.step()
    previous = sim.read('raster_rgb')
    sim.write(**frame)
    sim.step()
    actual = sim.read(*case['outputs'])
    if fault == 'missing_commit':
        actual.update(previous)
    with pytest.raises(ValueError, match='raster_rgb: error/bound'):
        gate.compare(actual, expected, rules, case['nenv'])
