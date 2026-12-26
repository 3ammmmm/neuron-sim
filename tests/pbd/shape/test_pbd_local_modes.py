"""Closed material strains and an independent enumeration of least-squares faces, then fieldwise local-mode tests
with dynamic material and membership ports.
"""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.pbd.shape.pbd_local_modes.reference import pbd_local_modes
from tests.support import compiled


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _check(actual, expected):
    reference = np.asarray(expected, float)
    ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + abs(reference)))
    assert ratio.max(initial=0) <= 1


def _reference_case(dtype, environments=1, clusters=1):
    axes = np.eye(3, dtype=dtype)
    rest = np.broadcast_to(np.vstack((axes, -axes)), (environments, 6, 3)).copy()
    modes = np.zeros((clusters, 2, 6, 3), dtype)
    modes[:, 0, :, 0] = rest[0, :, 0]
    modes[:, 1, :, :2] = rest[0, :, :2]
    mass = np.ones(rest.shape[:2], dtype)
    return dict(timestep=0.5, position=rest.copy(), velocity=np.zeros_like(rest), acceleration=np.zeros_like(rest),
                mass=mass, rest_position=rest, membership=np.ones((clusters, 6), bool), modes=modes,
                limits=np.tile(np.array([-1, 1], dtype), (clusters, 2, 1)), member_weight=np.ones((clusters, 6), dtype),
                compliance=np.zeros_like(mass), fixed=np.zeros_like(mass, bool), valid=np.ones_like(mass, bool))


@pytest.mark.parametrize('environments', [1, 7, 129])
@pytest.mark.parametrize('rigid', [False, True])
def test_material_frame(dtype, environments, rigid):
    data = _reference_case(dtype, environments)
    rng = np.random.default_rng(94)
    rotation, _ = np.linalg.qr(rng.normal(size=(environments, 3, 3)))
    shift = rng.uniform(-0.25, 0.25, (environments, 1, 3))
    amplitude = rng.uniform(-0.2, 0.2, (environments, 2)) * (not rigid)
    local = data['rest_position'] + np.einsum('em,mpd->epd', amplitude, data['modes'][0])
    data['position'] = (local @ rotation.transpose(0, 2, 1) + shift).astype(dtype)
    data['modes'] += dtype(0.25)
    for array in data.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    result = pbd_local_modes(**data)
    for field in result[:-1]:
        assert field.dtype == dtype
    assert result.active.dtype == bool
    np.testing.assert_array_equal(result.active, True)
    _check(result.rotation[:, 0], rotation)
    _check(result.coefficient[:, 0], amplitude)
    _check(result.target[:, 0], data['position'])
    _check(result.position, data['position'])
    _check(result.velocity, 0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_correlated_refit(dtype, sign):
    data = _reference_case(dtype)
    data['mass'][:, [0, 3]] = 3
    data['limits'][0, 0] = [-0.125, 0.125]
    data['position'][..., 0] *= 1 + sign * 0.625
    result = pbd_local_modes(**data)
    _check(result.coefficient, np.array([0.125, 0.375]) * sign)
    expected = data['rest_position'] * (1 + sign * np.array([0.5, 0.375, 0]))
    _check(result.position, expected)
    _check(result.velocity, 2 * (expected - data['position']))


def test_release_first_blocking_bound(dtype):
    data = _reference_case(dtype)
    data['position'][..., :2] *= [0.75, 0.25]
    data['limits'][0] = [[-1, 0.125], [-0.25, 1]]
    result = pbd_local_modes(**data)
    _check(result.coefficient, [0, -0.25])
    _check(result.position, data['rest_position'] * [0.75, 0.75, 1])


def _enumerate(design, observed, limits):
    best = np.inf
    for face in product((-1, 0, 1), repeat=len(limits)):
        free = np.array(face) == 0
        candidate = np.where(np.array(face) < 0, limits[:, 0], limits[:, 1])
        residual = observed - design[:, ~free] @ candidate[~free]
        candidate[free] = np.linalg.lstsq(design[:, free], residual, rcond=None)[0]
        if np.any((candidate < limits[:, 0]) | (candidate > limits[:, 1])):
            continue
        error = np.linalg.norm(design @ candidate - observed)
        if error < best:
            best, answer = error, candidate
    return answer


def test_independent_weighted_least_squares(dtype):
    rng = np.random.default_rng(112)
    data = _reference_case(dtype, 7)
    data['modes'] = rng.normal(size=(1, 3, 6, 3)).astype(dtype)
    data['limits'] = np.array([[[-0.025, 0.04], [-0.1, 0.02], [0.01, 0.08]]], dtype)
    data['position'] += rng.uniform(-0.25, 0.25, data['position'].shape).astype(dtype)
    data['mass'][:] = rng.uniform(0.5, 2, (7, 6))
    data['fixed'][:, 1] = True
    data['compliance'][:] = 0.25
    result = pbd_local_modes(**data)
    for env in range(7):
        mass = data['mass'][env].astype(float)
        rest = data['rest_position'][env].astype(float)
        rest -= np.average(rest, axis=0, weights=mass)
        world = data['position'][env].astype(float)
        center = np.average(world, axis=0, weights=mass)
        left, _, right = np.linalg.svd((world - center).T @ (mass[:, None] * rest))
        rotation = left @ right
        modes = data['modes'][0].astype(float)
        modes -= np.average(modes, axis=1, weights=mass)[:, None]
        scale = np.sqrt(mass[:, None])
        observed = ((world - center) @ rotation - rest) * scale
        coefficient = _enumerate((modes * scale).reshape(3, -1).T, observed.ravel(), data['limits'][0].astype(float))
        target = center + (rest + np.einsum('m,mpd->pd', coefficient, modes)) @ rotation.T
        change = (target - world) / (1 + mass[:, None])
        change[1] = 0
        _check(result.coefficient[env, 0], coefficient)
        _check(result.rotation[env, 0], rotation)
        _check(result.target[env, 0], target)
        _check(result.position[env], world + change)
        _check(result.velocity[env], 2 * change)
        _check(result.multiplier[env], mass[:, None] * change)
        np.testing.assert_array_equal(result.position[env, 1], world[1])
        np.testing.assert_array_equal(result.velocity[env, 1], 0)


@pytest.mark.parametrize('iterations', [1, 4])
@pytest.mark.parametrize('soft', [False, True])
def test_overlap_single_commit(dtype, iterations, soft):
    data = _reference_case(dtype, 129, 3)
    rest = data['rest_position']
    data['rest_position'] = np.repeat(rest[:, None], 3, axis=1)
    data['rest_position'][:, 1, :, 0] *= 1.25
    data['membership'][1, [2, 5]] = False
    data['modes'][2, 1] = data['modes'][2, 0]
    data['member_weight'][1] = 3
    data['limits'][:] = 0
    data['mass'][:] = 2
    data['compliance'][:] = 0.125 * soft
    data['velocity'][:] = rest * 0.5
    data['acceleration'][:] = rest
    data['member_weight'][0, 1] = 0
    data['member_weight'][1, 1] = 0
    result = pbd_local_modes(**data, iterations=iterations)
    predicted = rest * 1.5
    expected = predicted.astype(float)
    for _ in range(iterations):
        full = expected.mean(axis=1, keepdims=True) + rest
        planar = expected[:, [0, 1, 3, 4]].mean(axis=1, keepdims=True) + rest * [1.25, 1, 1]
        goal = (full + 3 * planar) / 4
        goal[:, [2, 5]] = full[:, [2, 5]]
        goal[:, 1] = predicted[:, 1]
        expected = (goal + soft * predicted) / (1 + soft)
    change = expected - predicted
    np.testing.assert_array_equal(result.active, np.tile([True, True, False], (129, 1)))
    np.testing.assert_array_equal(result.predicted_position, predicted)
    _check(result.position, predicted + change)
    _check(result.velocity, 2 * (predicted + change - rest))
    _check(result.multiplier, 2 * change)
    np.testing.assert_array_equal(result.multiplier[:, 1], 0)


@pytest.mark.parametrize('fault', ['duplicate', 'translation', 'empty', 'line', 'bad_rest', 'bad_mode', 'interval',
                                   'no_modes', 'no_clusters', 'no_rounds'])
def test_no_response(dtype, fault):
    data = _reference_case(dtype)
    data['velocity'][:] = data['position'] * 0.5
    if fault == 'duplicate':
        data['modes'][0, 1] = 2 * data['modes'][0, 0]
    elif fault == 'translation':
        data['modes'][0, 1] = 1
    elif fault == 'empty':
        data['membership'][:] = False
    elif fault == 'line':
        data['position'][..., 1:] = 0
        data['velocity'][..., 1:] = 0
    elif fault == 'bad_rest':
        data['rest_position'][0, 0] = np.nan
    elif fault == 'bad_mode':
        data['modes'][0, 0, 1] = np.inf
    elif fault == 'interval':
        data['limits'][0, 0] = [1, -1]
    elif fault == 'no_modes':
        for key in ('modes', 'limits'):
            data[key] = data[key][:, :0]
    elif fault == 'no_clusters':
        for key in ('membership', 'modes', 'limits', 'member_weight'):
            data[key] = data[key][:0]
    else:
        data['iterations'] = 0
    result = pbd_local_modes(**data)
    np.testing.assert_array_equal(result.active, False)
    np.testing.assert_array_equal(result.position, data['position'] * 1.25)
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    for field in (result.multiplier, result.coefficient, result.target):
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(result.rotation, np.broadcast_to(np.eye(3), result.rotation.shape))


def test_padding_and_fixed(dtype):
    data = _reference_case(dtype, 2)
    data['position'] *= 1.25
    data['fixed'][0] = True
    data['valid'][:, [2, 5]] = False
    data['valid'][1, 0] = False
    for key in ('position', 'rest_position', 'velocity', 'acceleration', 'mass', 'compliance'):
        data[key][~data['valid']] = np.nan
    data['modes'][:, :, [2, 5]] = np.nan
    result = pbd_local_modes(**data)
    np.testing.assert_array_equal(result.active, True)
    _check(result.coefficient, [0, 0.25])
    np.testing.assert_array_equal(result.position[0], np.nan_to_num(data['position'][0]))
    np.testing.assert_array_equal(result.position[~data['valid']], 0)
    np.testing.assert_array_equal(result.velocity[~data['valid'] | data['fixed']], 0)
    np.testing.assert_array_equal(result.multiplier[~data['valid'] | data['fixed']], 0)


@pytest.mark.parametrize('key,value', [('timestep', 0), ('iterations', True), ('mass', 0), ('compliance', -1)])
def test_invalid_inputs(key, value):
    data = _reference_case(np.float64)
    if key in ('mass', 'compliance'):
        data[key][0, 0] = value
    else:
        data[key] = value
    with pytest.raises(ValueError):
        pbd_local_modes(**data)


MIXED = ('strain', 'upper', 'lower', 'release', 'locked', 'overlap', 'fixed', 'padding', 'rank', 'collinear',
         'few', 'weights', 'invalid', 'reversed', 'no_vote', 'history', 'reset')
CASES = ('rigid', *MIXED, 'rounds', 'tail', 'empty', 'zero', 'three')


def _kernel_case(case, size=None):
    environments = size or (129 if case == 'tail' else 1 if case == 'rigid' else 7)
    rng = np.random.default_rng(194)
    axes = np.eye(3, dtype=np.float32)
    rest = np.tile(np.vstack((axes, -axes)), (environments, 1, 1))
    count = 3 if case == 'three' else 2
    modes = np.zeros((2, count, 6, 3), np.float32)
    modes[:, 0, :, 0] = rest[0, :, 0]
    modes[:, 1, :, :2] = rest[0, :, :2]
    modes += np.float32(.125)
    mass = np.ones(rest.shape[:2], np.float32)
    membership = np.ones((2, 6), bool)
    limits = np.tile(np.array([-.75, .75], np.float32), (2, count, 1))
    blend = np.ones((2, 6), np.float32)
    fixed = np.zeros_like(mass, bool)
    valid = ~fixed
    velocity = np.zeros_like(rest)
    acceleration = np.zeros_like(rest)
    compliance = np.zeros_like(mass)
    position = rest * np.array([1.375, .875, 1.125], np.float32)
    if case in ('rigid', 'strain', 'tail'):
        rotation, _ = np.linalg.qr(rng.normal(size=(environments, 3, 3)))
        if case == 'rigid':
            position = rest
        position = (position @ rotation + rng.uniform(-.2, .2, (environments, 1, 3))).astype(np.float32)
    elif case in ('upper', 'lower'):
        mass[:, [0, 3]] = 3
        limits[:, 0] = [-.125, .125]
        position = rest.copy()
        position[..., 0] *= 1.625 if case == 'upper' else .375
    elif case == 'release':
        position[..., :2] = rest[..., :2] * [.75, .25]
        limits[:] = [[-1, .125], [-.25, 1]]
    elif case == 'locked':
        limits[:, 1] = [.0625, .0625]
    elif case in ('overlap', 'rounds', 'history', 'reset'):
        rest = np.repeat(rest[:, None], 2, axis=1)
        rest[:, 1, :, 2] *= .625
        membership[1, 3] = False
        blend[1] = [2, 0, 3, 1, 4, 5]
        compliance[:, ::2] = .125
        velocity[..., 0] = .125
        acceleration[:, 1, 1] = -.25
    elif case == 'fixed':
        fixed[:, ::2] = True
        velocity[:] = .125
        acceleration[:] = -.0625
    elif case == 'padding':
        valid[::2, 4:] = False
        position[~valid] = np.nan
        rest[~valid] = np.nan
        mass[~valid] = np.nan
    elif case == 'rank':
        modes[0, 1] = 2 * modes[0, 0]
        modes[1, 0] = 3
    elif case == 'collinear':
        position[..., 1:] = 0
    elif case == 'few':
        membership[1, 2:] = False
        valid[::2, 2:] = False
    elif case == 'weights':
        blend[0, 2] = -1
        blend[1, 4] = np.inf
        membership[1, 4] = False
    elif case == 'invalid':
        modes[0, 1, 2, 1] = np.nan
        limits[1, 0, 0] = -np.inf
        valid[::2, 2] = False
    elif case == 'reversed':
        limits[1, 1] = [.375, -.125]
    elif case == 'no_vote':
        blend[:] = 0
        velocity[..., 1] = .25
    elif case == 'empty':
        modes, limits = modes[:, :0], limits[:, :0]
    elif case == 'three':
        modes[:] = rng.normal(size=modes.shape)
        mass[:] = rng.uniform(.5, 2, mass.shape)
        limits[:] = [[-.025, .04], [-.1, .02], [.01, .08]]
        position += rng.uniform(-.125, .125, position.shape).astype(np.float32)
    return dict(timestep=.5, position=position, velocity=velocity, acceleration=acceleration, mass=mass,
                rest_position=rest, membership=membership, modes=modes, limits=limits, member_weight=blend,
                compliance=compliance, fixed=fixed, valid=valid)


def _compare(case, frame, rounds, actual):
    expected = pbd_local_modes(**frame, iterations=rounds)
    if case == 'history':
        frame = dict(frame, position=expected.position)
        second = pbd_local_modes(**_kernel_case(case), iterations=2)
        expected = second._replace(predicted_position=expected.position,
                                   velocity=(second.position - expected.position) / frame['timestep'])
    np.testing.assert_array_equal(actual.active, expected.active)
    immobile = frame['fixed'] | ~frame['valid']
    for name in expected._fields[:-1]:
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.shape == reference.shape and result.dtype == reference.dtype == np.float32
        assert np.isfinite(result).all()
        if name in expected._fields[:4]:
            exact = immobile | ~np.any(expected.active[..., None] & frame['membership']
                                      & (frame['member_weight'] > 0), axis=1)
        else:
            exact = ~expected.active
        assert result[exact].tobytes() == reference[exact].tobytes(), name
        scale = 1 + abs(reference.astype(float))
        if name == 'velocity':
            original = np.where(frame['valid'][..., None], frame['position'], 0)
            scale = max(rounds, 1) * (1 + (abs(expected.position.astype(float)) + abs(original)) / frame['timestep'])
        ratio = abs(result.astype(float) - reference) / (16 * np.finfo(np.float32).eps * scale)
        if ratio.size:
            where = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio.max() <= 1, (case, name, where, result[where], reference[where], ratio.max())


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.pbd.shape.pbd_local_modes import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    cache = {}
    root = tmp_path_factory.mktemp('local_modes')
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        patch.setenv('NKI_LNC1_SHARED_HBM', '0')
        if request.param == 'trn2':
            compiler = compiled.namespace()

        def execute(case):
            if case in cache:
                return cache[case]
            rounds = {'rounds': 2, 'zero': 0}.get(case, 1)
            group = MIXED if case in MIXED else (case,)
            inputs = []
            for key in group:
                frame = _kernel_case(key)
                if key == 'history':
                    prior = pbd_local_modes(**frame)
                    votes = prior.active[..., None] & frame['membership'] & (frame['member_weight'] > 0)
                    frame.update(position=prior.position, velocity=np.zeros_like(prior.velocity),
                                 acceleration=np.zeros_like(prior.velocity), initial_multiplier=prior.multiplier,
                                 previous_votes=votes)
                elif key == 'reset':
                    frame.update(initial_multiplier=np.ones_like(frame['position']),
                                 previous_votes=np.zeros((7, 2, 6), bool))
                inputs.append(device.pack(**frame))
            data = SimpleNamespace(nenv=sum(item.nenv for item in inputs), model=inputs[0].model)
            for field in device.BINDING.reads:
                setattr(data, field, np.concatenate([getattr(item, field) for item in inputs]))
            kernel = device.build(data.model, iterations=rounds)
            assert 0 < kernel.sbuf_peak <= CAPACITY
            batches = []
            for index, args in enumerate(kernel.batches(data)):
                if request.param == 'nki':
                    outputs = kernel.simulate_batch(*args)
                else:
                    folder = root / f'{case}-{index}'
                    folder.mkdir()
                    neff, outputs = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                             simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                    counts = {}
                    for line in (folder / 'sg00' / 'instruction_stats.txt').read_text().splitlines():
                        cells = line.split('│')
                        if len(cells) >= 3 and cells[2].strip().isdigit():
                            opcode = cells[1].strip()
                            counts[opcode] = counts.get(opcode, 0) + int(cells[2])
                    assert sum(counts.values()) > 0
                assert len(outputs) == 8 and np.isin(outputs[-1], [0, 1]).all()
                batches.append(outputs)
            assert len(batches) == (data.nenv + 127) // 128
            result = device.unpack(data, batches)
            start = 0
            for key, item in zip(group, inputs, strict=True):
                end = start + item.nenv
                cache[key] = rounds, device.LocalModesStep(*(field[start:end] for field in result))
                start = end
            return cache[case]

        yield execute


@pytest.mark.parametrize('case', CASES)
def test_local_modes(run, case):
    rounds, actual = run(case)
    _compare(case, _kernel_case(case), rounds, actual)
