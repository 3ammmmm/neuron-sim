"""Two-frame drive histories on NKI and on a reused physical trn2 graph, and analytic trajectories and independent
scalar reconstruction of drive friction."""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.actuation.drives.drive_presliding import reference as numpy_ref
from neuron_sim.actuation.drives.drive_presliding import reference as drive_presliding
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

CASES = [('reverse', 1), ('reset', 7), ('freeze', 7), ('shared', 7), ('tail', 129),
         ('parameters', 7), ('rest', 1), ('zero_dt', 7), ('tiny', 7)]


def _inputs(nenv):
    rng = np.random.default_rng(166)
    return dict(actuator_moment=np.broadcast_to(np.array([[1, -0.5], [-1, 1], [0.5, 1]], np.float32),
                                               (nenv, 3, 2)).copy(),
                qvel=np.tile(np.array([0.75, 0.25], np.float32), (nenv, 1)),
                command=rng.uniform(-3, 3, (nenv, 3)).astype(np.float32),
                displacement=np.tile(np.array([0.04, -0.03, 0.02], np.float32), (nenv, 1)),
                timestep=np.float32(0.025), stiffness=np.array([23, 38, 17], np.float32),
                static_friction=np.array([2.5, 3, 1.5], np.float32),
                dynamic_friction=np.array([1, 1.5, 0.75], np.float32),
                stribeck_velocity=np.array([0.6, 0.4, 1.5], np.float32),
                viscous=np.array([0.125, 0.25, 0.0625], np.float32),
                enabled=np.ones((nenv, 3), bool), reset=np.zeros(nenv, bool))


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.actuation.drives.drive_presliding import kernel as drive

    folder = tmp_path_factory.mktemp('drive')
    model, data = drive.bind(**_inputs(7))
    program = drive.build(model)
    initial = next(program.batches(data))
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    compiler = Path(find_spec('neuronxcc').origin).parent
    driver = compiler / 'starfish/bin/walrus_driver'
    (folder / 'pwp_jsons').symlink_to(compiler / 'pwp/pwp_jsons', target_is_directory=True)
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={work / "act_info.json"}'], cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(initial), first, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)

    def launch(bound):
        batches = [replay(batch) for batch in program.batches(bound)]
        fields = zip(program.writes, zip(*batches, strict=True), strict=True)
        return drive.PreslidingResult(*(np.concatenate(parts)[:bound.nenv].reshape(getattr(bound, name).shape)
                                        for name, parts in fields))

    return launch


def _check(actual, inputs):
    from neuron_sim.actuation.drives.drive_presliding import kernel as drive

    expected = numpy_ref.run(**inputs)
    moment = np.where(inputs['enabled'][..., None], inputs['actuator_moment'], 0).astype(float)
    scales = [abs(expected.displacement.astype(float)), (abs(moment) * abs(inputs['qvel'][:, None])).sum(2),
              abs(inputs['stiffness'] * expected.displacement) + abs(inputs['viscous'] * expected.actuator_velocity),
              abs(inputs['command']) + abs(expected.friction_force),
              (abs(moment) * abs(expected.actuator_force[..., None])).sum(1)]
    for name, value, target, scale in zip(drive.BINDING.writes, actual, expected, scales, strict=True):
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        error = abs(value.astype(float) - target)
        ratio = error / (16 * np.finfo(np.float32).eps * (scale.astype(float) + 1))
        assert ratio.max() <= 1, (name, np.unravel_index(ratio.argmax(), ratio.shape))
    disabled = ~inputs['enabled']
    held = disabled | (expected.actuator_velocity == 0) | (inputs['timestep'] == 0)
    for value, target, mask in zip(actual[:4], expected[:4], (held, disabled, disabled, disabled), strict=True):
        np.testing.assert_array_equal(value[mask].view(np.uint32), target[mask].view(np.uint32))


def _sequence(launch, case, nenv):
    inputs = _inputs(nenv)
    if case == 'tail':
        rng = np.random.default_rng(129)
        inputs['actuator_moment'][:] = rng.uniform(-1, 1, (nenv, 3, 2))
        inputs['qvel'][:] = rng.uniform(-2, 2, (nenv, 2))
    if case == 'tiny':
        inputs['displacement'].fill(0)
        inputs['timestep'] = np.float32(1e-8)
        inputs['viscous'].fill(0)
    first = launch(inputs)
    _check(first, inputs)
    inputs['displacement'] = first.displacement
    inputs['qvel'] *= -1
    if case == 'reset':
        inputs['reset'][1::2] = True
    elif case == 'freeze':
        inputs['enabled'][::2, 1:] = False
        inputs['enabled'][1] = False
        inputs['reset'][2] = True
        inputs['actuator_moment'][~inputs['enabled']] = np.nan
    elif case == 'shared':
        inputs['actuator_moment'][:, :, 1] = 0
        inputs['command'][:] = [4, -3, 2]
    elif case == 'tail':
        inputs['enabled'][::3, 0] = False
        inputs['reset'][::5] = True
    elif case == 'parameters':
        inputs['stiffness'] *= 2
        inputs['static_friction'][:] = [0, 0, 4]
        inputs['dynamic_friction'][:] = [0, 0, 2]
        inputs['viscous'][:] = [0, 0.5, 0.75]
        inputs['stribeck_velocity'] *= 3
        inputs['timestep'] = np.float32(0.01)
    elif case == 'rest':
        inputs['qvel'].fill(0)
    elif case == 'zero_dt':
        inputs['timestep'] = np.float32(0)
    second = launch(inputs)
    _check(second, inputs)
    if case == 'reset':
        assert first.displacement[0, 0] == first.displacement[1, 0]
        assert second.displacement[0, 0] > 0 > second.displacement[1, 0]
    elif case == 'reverse':
        assert second.actuator_velocity[0, 0] < 0 < second.friction_force[0, 0]
    elif case == 'parameters':
        np.testing.assert_array_equal(second.displacement[:, :2], 0)
        np.testing.assert_array_equal(second.actuator_force[:, 0], inputs['command'][:, 0])
    elif case == 'tiny':
        assert np.all(first.displacement != 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    from neuron_sim.actuation.drives.drive_presliding import kernel as drive

    model = drive.DriveSpec(3, 2)
    program = drive.build(model)

    def launch(inputs):
        spec, data = drive.bind(**inputs)
        assert spec == model and drive.build(model) is program
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('unexpected reference execution')):
            result = launcher.run_segment(model, data, drive.BINDING.segment, device='sim')
        info = launcher.last_run()
        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('drive_presliding', 'kernel')
        assert info['instructions']['DMA'] == 17 * ((nenv + 127) // 128)
        return drive.PreslidingResult(*(getattr(result, name) for name in program.writes))

    _sequence(launch, case, nenv)


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(compiled, case, nenv):
    from neuron_sim.actuation.drives.drive_presliding import kernel as drive

    _sequence(lambda inputs: compiled(drive.bind(**inputs)[1]), case, nenv)


def _reference_inputs(dtype, nenv=1):
    return dict(
        actuator_moment=np.ones((nenv, 1, 1), dtype), qvel=np.ones((nenv, 1), dtype),
        command=np.full((nenv, 1), 0.75, dtype), displacement=np.full((nenv, 1), -0.125, dtype),
        timestep=0.0625, stiffness=np.array([4], dtype), static_friction=np.array([2], dtype),
        dynamic_friction=np.array([1], dtype), stribeck_velocity=np.array([0.5], dtype),
        viscous=np.array([0.25], dtype),
    )


def _reference_check(dtype, result, references):
    worst = 0.0
    for actual, reference in zip(result, references, strict=True):
        assert actual.dtype == dtype and actual.shape == reference.shape
        bound = 16 * np.finfo(dtype).eps * (np.abs(reference) + 1)
        ratio = np.abs(actual.astype(float) - reference) / bound
        assert np.all(ratio <= 1), (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, ratio.max())
    return worst


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed', [-2, -0.125, 0.25, 1])
def test_constant_speed(dtype, speed):
    inputs = _reference_inputs(dtype)
    inputs['qvel'][:] = speed
    limit = 1 + math.exp(-4 * speed**2)
    equilibrium = math.copysign(limit / 4, speed)
    worst = 0.0
    for step in range(1, 33):
        result = drive_presliding.run(**inputs)
        decay = math.exp(-abs(speed) * step / (4 * limit))
        state = equilibrium - (0.125 + equilibrium) * decay
        drag = 4 * state + 0.25 * speed
        expected = (state, speed, drag, 0.75 - drag, 0.75 - drag)
        worst = max(worst, _reference_check(dtype, result, (np.array([[float(value)]]) for value in expected)))
        inputs['displacement'] = result.displacement


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_same_speed_after_reversal(dtype):
    inputs = _reference_inputs(dtype, 2)
    inputs['displacement'].fill(0)
    inputs['qvel'][1] = -1
    first = drive_presliding.run(**inputs)
    inputs.update(displacement=first.displacement, timestep=1 / 128)
    inputs['qvel'].fill(-0.25)
    result = drive_presliding.run(**inputs)
    assert result.friction_force[0, 0] > 0 > result.friction_force[1, 0]
    assert result.actuator_force[0, 0] < 0.75 < result.actuator_force[1, 0]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_reciprocating(dtype, nenv):
    rng = np.random.default_rng(66)
    moment = rng.integers(-4, 5, size=(nenv, 4, 2)).astype(dtype) / 4
    moment[0] = [[1, -1], [-1, 0.5], [0.5, 1], [1, 1]]
    model = np.array([[4, 2, 1, 8], [2, 1, 1.5, 1], [1, 0.5, 1.5, 0.25],
                      [0.5, 1, 2, 0.75], [0.25, 0, 0.5, 0.125]], dtype)
    state = rng.uniform(-0.2, 0.2, (nenv, 4)).astype(dtype)
    history = state.astype(float)
    worst = 0.0
    for step, speed in enumerate([1, 2, 0, -0.25, -1, -2, 0, 0.5, 1, -1]):
        qvel = np.tile(np.array([speed, -speed / 2], dtype), (nenv, 1))
        command = rng.uniform(-2, 2, state.shape).astype(dtype)
        enabled = rng.random(state.shape) > 0.2
        reset = (np.arange(nenv) % 3 == 1) & (step == 4)
        previous = state.copy()
        result = drive_presliding.run(moment, qvel, command, state, 0.125, *model, enabled=enabled, reset=reset)
        np.testing.assert_array_equal(state, previous)
        assert not np.shares_memory(state, result.displacement)
        history[reset] = 0
        velocity, drag, force = (np.zeros_like(history) for _ in range(3))
        load = np.zeros((nenv, 2))
        for env, motor in np.ndindex(history.shape):
            if not enabled[env, motor]:
                continue
            gear = moment[env, motor].astype(float)
            speed_axle = sum(gear[axis] * qvel[env, axis] for axis in range(2))
            velocity[env, motor] = speed_axle
            stiffness, static, dynamic, scale, damping = model[:, motor].astype(float)
            if speed_axle:
                limit = dynamic + (static - dynamic) * math.exp(-(speed_axle / scale)**2)
                rate = abs(speed_axle) * stiffness / limit
                history[env, motor] += (speed_axle / rate - history[env, motor]) * (1 - math.exp(-rate / 8))
            drag[env, motor] = stiffness * history[env, motor] + damping * speed_axle
            force[env, motor] = command[env, motor] - drag[env, motor]
            for axis in range(2):
                load[env, axis] += gear[axis] * force[env, motor]
        worst = max(worst, _reference_check(dtype, result, (history, velocity, drag, force, load)))
        held = ~enabled | (velocity == 0)
        np.testing.assert_array_equal(result.displacement[held], np.where(reset[:, None], 0, state)[held])
        for field in result[1:4]:
            np.testing.assert_array_equal(field[~enabled], 0)
        state = result.displacement


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disabled_and_reset(dtype):
    inputs = _reference_inputs(dtype, 3)
    inputs['actuator_moment'][:2] = np.nan
    inputs['command'][:2] = np.nan
    result = drive_presliding.run(**inputs, enabled=[[False], [False], [True]], reset=[False, True, True])
    np.testing.assert_array_equal(result.displacement[:2, 0], [-0.125, 0])
    for field in result[1:]:
        np.testing.assert_array_equal(field[:2], 0)
    assert result.displacement[2, 0] > 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('viscous', [0, 0.25])
def test_no_dry_friction(dtype, viscous):
    inputs = _reference_inputs(dtype, 3)
    inputs['qvel'][:, 0] = [-1, 0, 2]
    inputs['static_friction'].fill(0)
    inputs['dynamic_friction'].fill(0)
    inputs['viscous'].fill(viscous)
    with np.errstate(all='raise'):
        result = drive_presliding.run(**inputs)
    drag = viscous * inputs['qvel']
    np.testing.assert_array_equal(result.displacement, 0)
    np.testing.assert_array_equal(result.friction_force, drag)
    np.testing.assert_array_equal(result.actuator_force, inputs['command'] - drag)
    np.testing.assert_array_equal(result.qfrc_actuator, inputs['command'] - drag)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('speed,dt', [(0, 1), (-1, 0)])
def test_preload(dtype, speed, dt):
    inputs = _reference_inputs(dtype)
    inputs['qvel'].fill(speed)
    inputs['timestep'] = dt
    result = drive_presliding.run(**inputs)
    np.testing.assert_array_equal(result.displacement, inputs['displacement'])
    np.testing.assert_array_equal(result.friction_force, -0.5 + 0.25 * speed)
    np.testing.assert_array_equal(result.actuator_force, 1.25 - 0.25 * speed)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dt', [2**-60, 1024])
def test_step_limits(dtype, dt):
    inputs = _reference_inputs(dtype)
    inputs['displacement'].fill(0)
    inputs['static_friction'].fill(1)
    inputs['timestep'] = dt
    result = drive_presliding.run(**inputs)
    np.testing.assert_array_equal(result.displacement, min(dt, 0.25))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field,value', [('static_friction', 0.5), ('dynamic_friction', -1), ('viscous', -1),
                                         ('stiffness', 0), ('stribeck_velocity', 0), ('viscous', np.nan)])
def test_invalid_model(dtype, field, value):
    inputs = _reference_inputs(dtype)
    inputs[field].fill(value)
    with pytest.raises(ValueError):
        drive_presliding.run(**inputs, enabled=False)
