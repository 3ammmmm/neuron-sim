"""Pin, release and repin a chain while carrying only the last distance snapshot."""

import subprocess
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.core.pbd_distance.reference import pbd_distance as pair_reference
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history as reference
from tests.support.chip_probe import resources
from tests.constraint.core.test_efc_jac import compile_program

PAIRS = np.int32([[0, 1], [1, 2], [2, 3], [3, 4]])
DT = np.float32(.25)
GRAVITY = np.float32([.125, -.25, .0625])


def _exact(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)
    if actual.dtype == np.float32:
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def _check(name, actual, expected, scale=None):
    assert actual.dtype == expected.dtype == np.float32 and actual.shape == expected.shape
    if scale is None:
        scale = abs(expected.astype(float)) + 1
    ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(np.float32).eps * scale)
    peak = ratio.max()
    assert peak <= 1, (name, peak, np.unravel_index(ratio.argmax(), ratio.shape))


def _compile(kernel, args, folder):
    from neuron_sim.runtime import conv as _conv
    from nki import _config

    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        outputs, seconds, _ = compile_program(kernel, args, folder)
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    root = find_spec('neuronxcc').submodule_search_locations[0]
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*ports):
        for name, port in zip(kernel.reads, ports, strict=True):
            path = work / f'{name}.npy'
            assert path.is_file(), path
            np.save(path, port)
        for path in paths:
            path.unlink()
        subprocess.run([f'{root}/starfish/bin/walrus_driver', '-i', program, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                        f'--program-dir={folder}', f'--act-root-json={root}/pwp/pwp_bin_trainium/act_info.json',
                        '--jobs=1'], cwd=work, check=True, capture_output=True, timeout=60)
        values = tuple(np.load(path) for path in paths)
        return values if len(values) > 1 else values[0]

    return outputs, replay


@pytest.fixture(scope='session', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                         pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.pbd.core.pbd_distance import kernel as pbd_distance

    programs = {}
    simulate = _conv.Kernel.simulate_batch

    def dispatch(kernel, args):
        assert kernel.sbuf_peak <= _conv.CAPACITY
        if request.param == 'nki':
            with _testing.simulator_only():
                return simulate(kernel, *args)
        key = kernel.segment, kernel.shapes
        if key not in programs:
            outputs, programs[key] = _compile(kernel, args, tmp_path_factory.mktemp(kernel.segment))
            return outputs
        return programs[key](*args)

    def run(module, **data):
        segments = []

        def launch(kernel, *args):
            start = len(segments) * 128
            segments.append(kernel.segment)
            inputs = dict(zip(kernel.reads, args, strict=True))
            if data.get('history') is not None:
                old = data['history']
                rows = slice(start, start + 128)
                size = len(old.valid[rows])
                _exact(inputs['old_valid'][:size, 0, :, 0], old.valid[rows].astype(np.int32))
                _exact(inputs['old_multiplier'][:size, 0, :, 0], old.multiplier[rows])
            outputs = dispatch(kernel, args)
            values = outputs if isinstance(outputs, tuple) else (outputs,)
            for name, value in zip(kernel.writes, values, strict=True):
                if name in ('dynamic', 'fixed', 'history_valid'):
                    assert value.dtype == np.int32 and ((value == 0) | (value == 1)).all()
                if name.startswith('history_') and name != 'history_valid':
                    _exact(value, inputs[name.removeprefix('history_')])
            return outputs

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_conv.Kernel, 'simulate_batch', launch)
            if module is pbd_distance:
                count = len(data['xpos'])
                kernel = module.build(PAIRS, data['xpos'].shape[1])
                inputs = SimpleNamespace(nenv=count, **data)
                batches = [kernel.simulate_batch(*args) for args in kernel.batches(inputs)]
                result = tuple(np.concatenate(parts)[:count, 0] for parts in zip(*batches, strict=True))
            else:
                count = len(data['valid'])
                result = getattr(module, module.BINDING.segment)(**data)
        assert segments == [module.BINDING.segment] * ((count + 127) // 128)
        return result

    return run


def _inputs(count, frame, previous):
    rows = np.arange(count)
    mass = np.tile(np.float32([0, 0, 1, .5, 0]), (count, 1))
    mass[rows % 3 == 1, 0] = .5
    mass[rows % 3 == 2, 3] = 0
    enabled = np.ones((count, len(PAIRS)), bool)
    if frame == 1:
        mass[:, 1] = 2
        mass[:, 4] = 1
        enabled[rows % 3 != 1, 2] = False
        enabled[rows % 3 == 1, 3] = False
    if previous is None:
        position = np.tile(np.float32([[0, 0, 0], [1, .25, .125], [1.75, .75, .25],
                                       [2.5, .5, .625], [3.25, 1, .375]]), (count, 1, 1))
        position[:, 2, 1] += rows / 1024
        velocity = np.tile(np.float32([.125, .25, -.125]), (count, 5, 1))
    else:
        position, velocity = previous.position, previous.velocity
    return dict(timestep=DT, position=position, velocity=velocity, inv_mass=mass,
                acceleration=np.broadcast_to(GRAVITY, position.shape).copy(), valid=np.ones_like(mass, bool),
                endpoints=PAIRS, constraint_id=np.int64([37, 41, 53, 67]), constraint_valid=enabled,
                rest_length=np.tile(np.float32([.875, .75, 1, .8125]), (count, 1)),
                compliance=np.tile(np.float32([.03125, .0625, .015625, .125]), (count, 1)), iterations=1,
                warm_start=previous is not None, history=None if previous is None else previous.history)


def _recover(execute, data, final):
    from neuron_sim.pbd.core.pbd_velocity_recovery import kernel as pbd_velocity_recovery

    return execute(pbd_velocity_recovery, timestep=DT, original_position=data['position'],
                   projected_position=final, inv_mass=data['inv_mass'], valid=data['valid'])


@pytest.fixture(scope='module', params=[1, 7, 129])
def chain(request, execute):
    from neuron_sim.pbd.core.pbd_distance import kernel as pbd_distance
    from neuron_sim.pbd.scheduling.pbd_frame_history import kernel as pbd_frame_history
    from neuron_sim.pbd.core.pbd_predict import kernel as pbd_predict

    actual = expected = None
    frames = []
    for frame in range(3):
        data = _inputs(request.param, frame, actual)
        control = _inputs(request.param, frame, expected)
        prediction = execute(pbd_predict, timestep=DT, position=data['position'], velocity=data['velocity'],
                             inv_mass=data['inv_mass'], force=np.zeros_like(data['position']), gravity=GRAVITY,
                             valid=data['valid'])
        moves = execute(pbd_distance, xpos=prediction.predicted_position, invmass=data['inv_mass'],
                        rest_length=data['rest_length'], valid=data['constraint_valid'])
        step = execute(pbd_frame_history, **data)
        recovered = _recover(execute, data, step.position)
        actual = step._replace(velocity=recovered)
        expected = reference(**control)
        frames.append(SimpleNamespace(data=data, control=control, prediction=prediction, moves=moves,
                                      step=step, recovered=recovered, expected=expected))
    return frames


@pytest.mark.parametrize('frame', range(3), ids=['pin', 'release', 'repin'])
def test_prediction_and_shares(chain, frame):
    sample = chain[frame]
    data, prediction = sample.data, sample.prediction
    mass = data['inv_mass']
    fixed = mass == 0
    _exact(prediction.original_position, data['position'])
    _exact(prediction.fixed, fixed)
    _exact(prediction.dynamic, ~fixed)
    speed = data['velocity'] + DT * GRAVITY
    speed[fixed] = 0
    _exact(prediction.predicted_velocity[fixed], speed[fixed])
    _exact(prediction.predicted_position[fixed], data['position'][fixed])
    _check('speed', prediction.predicted_velocity, speed)
    _check('prediction', prediction.predicted_position, data['position'] + DT * speed)
    first, second, solved = pair_reference(PAIRS, prediction.predicted_position, mass, data['rest_length'],
                                           data['constraint_valid'])
    _exact(sample.moves[2][..., 0], solved.astype(np.int32))
    for side, expected in enumerate((first, second)):
        protected = ~solved | fixed[:, PAIRS[:, side]]
        _exact(sample.moves[side][protected], expected[protected])
        _check(f'move_{side}', sample.moves[side], expected)


def _check_velocity(velocity, sample, frame):
    terms = abs(sample.expected.position.astype(float)) + abs(sample.control['position'].astype(float))
    _check('velocity', velocity, sample.expected.velocity, (frame + 1) * (terms / DT + 1))


@pytest.mark.parametrize('frame', range(3), ids=['pin', 'release', 'repin'])
def test_commit(chain, frame):
    sample = chain[frame]
    data, step, expected = sample.data, sample.step, sample.expected
    fixed = data['inv_mass'] == 0
    for position in (step.predicted_position, step.position):
        _exact(position[fixed], data['position'][fixed])
    isolated = ~data['constraint_valid'][:, -1]
    _exact(step.position[isolated, -1], step.predicted_position[isolated, -1])
    for velocity in (step.velocity, sample.recovered):
        _exact(velocity[fixed], np.zeros_like(velocity[fixed]))
        _check_velocity(velocity, sample, frame)
        _check('local_velocity', velocity, (step.position - data['position']) / DT)
    _check('predicted_position', step.predicted_position, expected.predicted_position)
    _check('position', step.position, expected.position)
    for got, want in zip(step.history[:-1], expected.history[:-1], strict=True):
        _exact(got, want)
    solved = data['constraint_valid'] & (~fixed[:, PAIRS]).any(axis=-1)
    warm = solved & chain[frame - 1].step.history.valid if frame else np.zeros_like(solved)
    _exact(step.history.valid, solved)
    _exact(step.claimed_slot, np.where(warm, np.arange(len(PAIRS)), -1))
    _exact(step.initial_multiplier[~warm], np.zeros_like(step.initial_multiplier[~warm]))
    _exact(step.history.multiplier[~solved], np.zeros_like(step.history.multiplier[~solved]))
    _check('seed', step.initial_multiplier, expected.initial_multiplier)
    _check('multiplier', step.history.multiplier, expected.history.multiplier)


@pytest.mark.simulator
@pytest.mark.parametrize('frame', [1, 2], ids=['release', 'repin'])
def test_stale_pins(chain, execute, frame):
    from neuron_sim.pbd.scheduling.pbd_frame_history import kernel as pbd_frame_history

    sample = chain[frame]
    stale = dict(sample.data, inv_mass=chain[frame - 1].data['inv_mass'])
    wrong = execute(pbd_frame_history, **stale)
    with pytest.raises(AssertionError, match='position'):
        _check('position', wrong.position, sample.expected.position)
    with pytest.raises(AssertionError, match='velocity'):
        _check_velocity(wrong.velocity, sample, frame)


def test_unprojected_velocity(chain, execute):
    sample = chain[1]
    wrong = _recover(execute, sample.data, sample.prediction.predicted_position)
    with pytest.raises(AssertionError, match='velocity'):
        _check_velocity(wrong, sample, 1)
