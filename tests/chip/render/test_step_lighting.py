"""Current-frame camera and light motion through the public resident step."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import plan
from neuron_sim.render.lighting import step_lighting
from neuron_sim.sim import Sim
from tests.support.cases import light_sequence
from tests.render.lighting.test_light_sequence import c_surface
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

SOURCE = light_sequence.SCENE.replace('<worldbody>', '''
<option gravity="0 0 0" timestep="0.125"><flag contact="disable"/></option>
<worldbody>''')
OUTPUTS = ('cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir', *step_lighting.LIGHTING.outputs)
SEGMENTS = ('raster_surfaces', 'render_light_step')


def reference(entry):
    _, _, current = next(light_sequence.frames(entry))
    values = {name: getattr(current, name) for name in OUTPUTS}
    rules = {name: {'kind': 'exact' if name == 'raster_geomid' else 'float'} for name in OUTPUTS}
    return values, rules


def c_depth(qpos):
    source = mujoco.MjModel.from_xml_string(SOURCE)
    state = mujoco.MjData(source)
    depths = []
    for row in qpos:
        state.qpos[:] = row
        mujoco.mj_forward(source, state)
        depths.append([c_surface(source, state, camera)[1] for camera in range(source.ncam)])
    return np.asarray(depths)


def compare_rules(values, rules):
    """Screen the two-rounding ceiling; check_depth enforces the full rule on hash-matched frames."""
    return rules | {'raster_depth': dict(kind='sum', terms=values['raster_depth'][None], rounds=2)}


def compare_reference(entry):
    values, rules = reference(entry)
    return values, compare_rules(values, rules)


def check_depth(actual, expected, baseline):
    gate.require(actual.shape == expected.shape == baseline.shape and actual.ndim == 4, 'raster_depth: shape')
    gate.require(actual.dtype == expected.dtype == np.float32, 'raster_depth: dtype')
    gate.require(np.isfinite(actual).all() and np.isfinite(expected).all(), 'raster_depth: nonfinite')
    target = expected.astype(float)
    bound = gate.EPS * (abs(target) + 1)
    ratios = abs(actual - target) / bound
    exceptions = []
    seen = set()
    for index in np.argwhere(ratios > 1):
        pixel = tuple(map(int, index))
        env, camera, row, col = pixel
        record = dict(env=env, camera=camera, row=row, col=col, chip=float(actual[pixel]),
                      reference=float(target[pixel]), c=float(baseline[pixel]), bound=float(bound[pixel]))
        gate.require(camera not in seen, f'raster_depth: multiple exceptions: {record}')
        gate.require(ratios[pixel] <= 2, f'raster_depth: exceeds twice bound: {record}')
        gate.require(abs(record['chip'] - record['c']) <= bound[pixel], f'raster_depth: C mismatch: {record}')
        seen.add(camera)
        exceptions.append(record)
    return dict(reference_sha256=gate.digest(expected), actual_sha256=gate.digest(actual),
                max_ratio=float(ratios.max()), exceptions=exceptions)


def check_depth_faults(depth, target, baseline, exceptions):
    for exception in exceptions:
        pixel = tuple(exception[key] for key in ('env', 'camera', 'row', 'col'))
        wrong = depth.copy()
        wrong[pixel] += 3 * exception['bound']
        with pytest.raises(ValueError, match='raster_depth'):
            check_depth(wrong, target, baseline)
        shifted = baseline.copy()
        shifted[pixel] += np.copysign(2 * exception['bound'], baseline[pixel] - depth[pixel])
        with pytest.raises(ValueError, match='C mismatch'):
            check_depth(depth, target, shifted)


def cases(capability, seed):
    if capability != 'light':
        raise ValueError(capability)
    for base in light_sequence.cases(capability, seed):
        initial = base['inputs']['qpos']
        for motion, camera, arm in (('camera', 1, 0), ('arm', 0, 1), ('combined', -1, -1)):
            drive = np.broadcast_to(np.array([camera, 0, arm, 0], np.float32), initial.shape)
            frames = tuple({'qfrc_applied': scale * drive} for scale in (4, -2, 1))
            yield dict(name=f'{motion}_{len(initial)}', capability=capability, source=SOURCE, nenv=len(initial),
                       inputs=dict(qpos=initial.copy(), qvel=drive.copy()), frames=frames, outputs=OUTPUTS,
                       segments=SEGMENTS, extensions=(step_lighting.LIGHTING,), reference=compare_reference)


def check_frames(case, frames):
    assert len(frames) == len(case['frames'])
    for name, moving in [('raster_rgb', True), ('cam_xpos', not case['name'].startswith('arm_')),
                         ('light_xpos', not case['name'].startswith('camera_'))]:
        hashes = {sample['checks'][name]['actual_sha256'] for sample in frames}
        assert len(hashes) == (len(frames) if moving else 1)
    for index, (sample, control) in enumerate(zip(frames, case['frames'], strict=True)):
        gate.check_step(sample, case['nenv'], SEGMENTS)
        render, = [step for step in sample['plan']['steps'] if step['segment'] == 'raster']
        surface, light, *commits = render['launches']
        assert (surface['kernel'], light['kernel']) == SEGMENTS
        assert (surface['path'], light['path']) == ('raster', 'render_light_step')
        assert {event['path'] for event in commits} == {f'commit/{name}/0' for name in step_lighting.LIGHTING.outputs}
        assert all(event['kernel'] == 'resident_splice' for event in commits)
        entry = sample['entry_sha256']
        assert entry['time'] == gate.digest(np.full(case['nenv'], index * .125, np.float32))
        assert entry['qfrc_applied'] == gate.digest(control['qfrc_applied'])
        if index == 0:
            for name, value in case['inputs'].items():
                assert entry[name] == gate.digest(value)
        assert set(sample['checks']) == set(OUTPUTS)
        for name, check in sample['checks'].items():
            if name == 'raster_geomid':
                assert check['mismatches'] == 0 and check['actual_sha256'] == check['reference_sha256']
            else:
                assert check['kind'] == ('sum' if name == 'raster_depth' else 'float')
                assert 0 <= check['max_ratio'] <= 1


def check_rejections(case, frames):
    with pytest.raises(AssertionError):
        check_frames(case, frames[:-1])
    with pytest.raises(AssertionError):
        check_frames(case, [frames[0], *frames[:-1]])
    sample = frames[0]
    with pytest.raises(ValueError, match='not a chip step'):
        gate.check_step(sample | {'plan': sample['plan'] | {'execution': 'simulator'}}, case['nenv'], SEGMENTS)


def transfers(sim):
    report = sim.accounting()
    return {**report['copies'], **{key: report['totals'][key] for key in ('bytes_in', 'bytes_out')}}


@pytest.fixture(scope='module', params=[(level, count) for level in (3, 4) for count in (1, 7)])
def resident(request):
    level, count = request.param
    case = next(item for item in cases('light', 0) if item['nenv'] == count)
    sim, warmup = gate.warm_up(case)
    chain = step_lighting.build_resident(sim._model)
    leaves = chain.steps
    surface, light = leaves
    assert light.inputs == {name: surface.outputs.get(name, name) for name in light.target.reads}
    assert chain.outputs == surface.outputs | light.outputs
    assert not chain.inputs.keys() & chain.outputs.keys()
    allocated = {leaf.target.segment: leaf.target.sbuf_allocated for leaf in leaves}
    assert tuple(allocated) == SEGMENTS and all(0 < size <= 212984 for size in allocated.values())
    return sim, count, str(level), warmup, allocated


def test_depth_exception_limits():
    expected = np.ones((1, 2, 1, 2), np.float32)
    bound = gate.EPS * 2
    actual = expected.copy()
    actual[:, :, :, 0] += 1.25 * bound
    baseline = expected.astype(float) + .5 * bound
    assert len(check_depth(actual, expected, baseline)['exceptions']) == 2
    pixel = (0, 1, 0, 0)
    wrong = actual.copy()
    wrong[pixel] += 3 * bound
    with pytest.raises(ValueError, match='twice bound'):
        check_depth(wrong, expected, baseline)
    shifted = baseline.copy()
    shifted[pixel] -= 2 * bound
    with pytest.raises(ValueError, match='C mismatch'):
        check_depth(actual, expected, shifted)
    actual[0, 1, 0, 1] = actual[pixel]
    with pytest.raises(ValueError, match='multiple exceptions'):
        check_depth(actual, expected, baseline)


@pytest.mark.parametrize('fault', ['lights', 'cameras', 'stale'])
def test_reject_wrong_rgb(fault):
    case = next(item for item in cases('light', 11) if item['name'] == 'combined_1')
    entry = case['inputs']
    model, surface, current = next(light_sequence.frames(entry))
    if fault == 'stale':
        entry = dict(qpos=entry['qpos'] + .125 * entry['qvel'])
        wrong = current.raster_rgb
    else:
        fields = ('light_xpos', 'light_xdir') if fault == 'lights' else ('cam_xpos', 'cam_xmat')
        swapped = surface.replace(**{name: getattr(surface, name)[:, ::-1] for name in fields})
        wrong = light_sequence.render_light_step.run(model, swapped).raster_rgb
    expected, rules = reference(entry)
    with pytest.raises(ValueError, match='raster_rgb'):
        gate.compare(expected | {'raster_rgb': wrong}, expected, rules, case['nenv'])


def test_opt_in_only():
    plain, lit = Sim(SOURCE), Sim(SOURCE)
    before = plan.build_plan(plain._model)
    step_lighting.enable(lit)
    assert plan.build_plan(plain._model) == before
    assert not any(step.render for step in before.steps)
    passes = tuple(step.render for step in plan.build_plan(lit._model).steps if step.render)
    assert passes == step_lighting.LIGHTING.bindings
