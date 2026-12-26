"""Scalar Philox and independent rotation-matrix checks for free resets.

Run the same runtime frames through NKI and a single lowered trn2 program.
"""

import math
import subprocess
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.io.randomization.env_random_stream.reference import env_random_stream
from neuron_sim.io.randomization.free_body_randomization.reference import free_body_randomization
from neuron_sim.io.randomization.free_body_randomization.reference import free_body_randomization as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

CASES = ('one', 'all', 'sparse', 'empty', 'tail', 'full_tail', 'restore', 'disabled', 'mixed', 'noncommuting',
         'fixed', 'wrap', 'tiny', 'scaled', 'bad_old', 'bad_sample', 'bad_base', 'reordered', 'new_frame')


def _case(dtype, nenv=7):
    rng = np.random.default_rng(953)
    qpos0 = np.full(17, np.nan, dtype)
    qvel0 = np.full(15, np.nan, dtype)
    qpos0[1:8] = [1, -2, 3, 2, -1, 3, 1]
    qpos0[9:16] = [-1, .25, 0, -.5, 2, 1, -.75]
    qvel0[2:8] = [-1, 0, .5, .2, -.4, .6]
    qvel0[9:15] = [.1, .2, .3, -.5, .7, -.1]
    ranges = np.sort(rng.uniform(-.8, .9, (2, 4, 3, 2)), axis=-1).astype(dtype)
    ranges[1, 0, 2] = .25
    return dict(qpos=rng.normal(size=(nenv, 17)).astype(dtype), qvel=rng.normal(size=(nenv, 15)).astype(dtype),
                qpos0=qpos0, qvel0=qvel0, jnt_qposadr=np.array([9, 1]), jnt_dofadr=np.array([9, 2]),
                joint_ids=np.array([992, 13]), seed=0xFC9732A1, env_ids=77 + np.arange(nenv) * 37,
                episodes=np.arange(nenv) % 5, counts=np.arange(nenv * 2, dtype=np.uint64).reshape(nenv, 2) + 2**33,
                ranges=ranges, enabled=np.ones((2, 4, 3), bool))


def _sample(data, row, joint, component):
    group, axis = divmod(component, 3)
    if not data['enabled'][joint, group, axis]:
        return 0.
    base = 1 << 32
    upper, lower = divmod((int(data['counts'][row, joint]) + component) % (base**2), base)
    identity, episode = int(data['env_ids'][row]), int(data['episodes'][row])
    for step in range(10):
        key = (data['seed'] + step * 0x9E3779B9) % base
        channel = (int(data['joint_ids'][joint]) + step * 0xBB67AE85) % base
        left, left_tail = divmod(lower * 0xD2511F53, base)
        right, right_tail = divmod(identity * 0xCD9E8D57, base)
        lower, upper = right ^ upper ^ key, right_tail
        identity, episode = left ^ episode ^ channel, left_tail
    unit = (lower // 256) / 2**24 if data['qpos'].dtype == np.float32 else lower / base
    low, high = map(float, data['ranges'][joint, group, axis])
    return low + (high - low) * unit


def _matrix(quat):
    real, first, second, third = map(float, quat)
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    return np.eye(3) + 2 * (real * skew + skew @ skew) / math.hypot(*quat)**2


def _rodrigues(vector):
    angle = math.hypot(*vector)
    if not angle:
        return np.eye(3)
    first, second, third = axis = vector / angle
    skew = np.array([[0, -third, second], [third, 0, -first], [-second, first, 0]])
    return math.cos(angle) * np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * np.outer(axis, axis)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,rows', [(1, None), (7, [6, 2, 6, 0]), (129, None), (129, [128, 3, 35])])
@pytest.mark.parametrize('masked', [False, True])
def test_scalar_reference(dtype, nenv, rows, masked):
    data = _case(dtype, nenv)
    data['counts'][0, 0] = 2**64 - 5
    if masked:
        data['enabled'][0, :, 1] = False
        data['enabled'][1, 1] = False
        data['enabled'][1, 2, 0] = False
    expected = np.ones(nenv, bool) if rows is None else np.isin(np.arange(nenv), rows)
    data['qpos'][~expected, 2] = np.nan
    data['qvel'][~expected, 4] = -0.
    before = {name: value.copy() for name, value in data.items() if isinstance(value, np.ndarray)}
    pos, vel, counts, selected = free_body_randomization(**data, reset_ids=rows)
    assert pos.dtype == vel.dtype == dtype and selected.dtype == bool and counts.dtype == np.uint64
    np.testing.assert_array_equal(selected, expected)
    np.testing.assert_array_equal(counts, data['counts'] + expected[:, None].astype(np.uint64) * 12)
    for name, value in before.items():
        assert value.tobytes() == data[name].tobytes()
    for result, name, gaps in [(pos, 'qpos', [0, 8, 16]), (vel, 'qvel', [0, 1, 8])]:
        assert result[~expected].tobytes() == data[name][~expected].tobytes()
        assert result[:, gaps].tobytes() == data[name][:, gaps].tobytes()
    ratios = []
    for row in np.flatnonzero(expected):
        for joint, (start, dof) in enumerate(zip(data['jnt_qposadr'], data['jnt_dofadr'], strict=True)):
            base = data['qpos0'][start:start + 7].astype(float)
            speed = data['qvel0'][dof:dof + 6].astype(float)
            frame = _matrix(base[3:])
            offsets = np.array([_sample(data, row, joint, index) for index in range(12)]).reshape(4, 3)
            final = frame @ _rodrigues(offsets[1])
            quat = pos[row, start + 3:start + 7]
            actual = np.r_[pos[row, start:start + 3], _matrix(quat).ravel(), math.hypot(*quat), vel[row, dof:dof + 6]]
            reference = np.r_[base[:3] + frame @ offsets[0], final.ravel(), 1., speed[:3] + frame @ offsets[2],
                              final.T @ (frame @ (speed[3:] + offsets[3]))]
            ratios.append(np.abs(actual - reference) / ((np.abs(reference) + 1) * 16 * np.finfo(dtype).eps))
    maximum = np.max(ratios)
    assert maximum <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_reorder_and_repeat(dtype):
    data = _case(dtype)
    first = free_body_randomization(**data, reset_ids=[1, 5])
    order = np.array([5, 2, 0, 6, 1, 3, 4])
    shuffled = data.copy()
    for name in ('qpos', 'qvel', 'env_ids', 'episodes', 'counts'):
        shuffled[name] = data[name][order]
    for name in ('joint_ids', 'jnt_qposadr', 'jnt_dofadr', 'enabled', 'ranges'):
        shuffled[name] = data[name][::-1]
    shuffled['counts'] = shuffled['counts'][:, ::-1]
    result = free_body_randomization(**shuffled, reset_ids=[0, 4, 0])
    for index in (0, 1, 3):
        np.testing.assert_array_equal(result[index], first[index][order])
    np.testing.assert_array_equal(result[2], first[2][order, ::-1])
    second = free_body_randomization(**dict(data, qpos=first[0], qvel=first[1], counts=first[2]), reset_ids=[5])
    replay = free_body_randomization(**dict(data, counts=first[2]))
    for index in (0, 1, 2):
        np.testing.assert_array_equal(second[index][5], replay[index][5])
        np.testing.assert_array_equal(second[index][1], first[index][1])
        assert not np.array_equal(first[index][5], second[index][5])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('restore', [True, False])
def test_empty_and_baseline(dtype, restore):
    data = _case(dtype)
    data['enabled'][:] = False
    if restore:
        del data['ranges'], data['enabled']
    empty = free_body_randomization(**data, restore=restore, reset_ids=[])
    assert not empty[3].any()
    for index, name in enumerate(('qpos', 'qvel', 'counts')):
        assert empty[index].tobytes() == data[name].tobytes()
    pos, vel, counts, mask = free_body_randomization(**data, restore=restore, reset_ids=[3])
    np.testing.assert_array_equal(mask, np.arange(7) == 3)
    expected = data['counts'].copy()
    if not restore:
        expected[3] += 12
    np.testing.assert_array_equal(counts, expected)
    for start, dof in zip(data['jnt_qposadr'], data['jnt_dofadr'], strict=True):
        np.testing.assert_array_equal(pos[3, start:start + 3], data['qpos0'][start:start + 3])
        np.testing.assert_array_equal(vel[3, dof:dof + 6], data['qvel0'][dof:dof + 6])
        quat = data['qpos0'][start + 3:start + 7].astype(float)
        np.testing.assert_allclose(pos[3, start + 3:start + 7], quat / math.hypot(*quat), rtol=16*np.finfo(dtype).eps)
    for actual, name in [(pos, 'qpos'), (vel, 'qvel')]:
        np.testing.assert_array_equal(actual[~mask], data[name][~mask])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_endpoints_single_joint(dtype):
    data = _case(dtype, 129)
    for name in ('jnt_qposadr', 'jnt_dofadr', 'joint_ids', 'ranges', 'enabled'):
        data[name] = data[name][:1]
    data['counts'] = data['counts'][:, :1]
    data['qpos0'][9:16] = [0, 0, 0, 3, 0, 0, 0]
    data['qvel0'][9:] = 0
    fixed = np.array([[.3, -.7, .1], [0, 0, 0], [.6, -.9, 1], [.4, .15, -.2]], dtype)
    data['ranges'][:] = fixed[..., None]
    pos, vel, _, _ = free_body_randomization(**data)
    np.testing.assert_array_equal(pos[:, 9:16], np.tile(np.r_[fixed[0], 1, 0, 0, 0], (129, 1)))
    np.testing.assert_array_equal(vel[:, 9:], np.tile(fixed[2:].ravel(), (129, 1)))
    np.testing.assert_array_equal(pos[:, :9], data['qpos'][:, :9])
    np.testing.assert_array_equal(vel[:, :9], data['qvel'][:, :9])


@pytest.mark.parametrize('name,value', [
    ('reset_ids', [-1]), ('reset_ids', [2, 7]), ('reset_ids', [1.2]), ('reset_ids', [[1]]),
    ('seed', -1), ('episodes', [3]), ('env_ids', [7]*7), ('joint_ids', [1, 1]), ('joint_ids', [4, 2**32]),
    ('jnt_qposadr', [2, 5]), ('jnt_dofadr', [0, 10]), ('jnt_qposadr', [-1, 8]), ('counts', np.zeros((7, 2))),
    ('qpos', np.zeros((7, 17), int)), ('qvel', np.zeros((6, 15))), ('qpos0', np.zeros(17)),
    ('qvel0', np.full(15, np.inf)), ('enabled', np.ones((2, 4, 3))), ('restore', 1),
    ('ranges', np.zeros((2, 4, 3, 2), np.float32)), ('ranges', np.full((2, 4, 3, 2), np.nan)),
    ('ranges', np.tile([1., -1.], (2, 4, 3, 1))), ('ranges', np.zeros((4, 3, 2))),
])
def test_invalid(name, value):
    data = _case(np.float64)
    data[name] = value
    before = [data[key].tobytes() for key in ('qpos', 'qvel', 'counts')]
    with pytest.raises((ValueError, IndexError)):
        free_body_randomization(**data)
    assert before == [data[key].tobytes() for key in ('qpos', 'qvel', 'counts')]


def frame(name, previous=None):
    from neuron_sim.io.randomization.free_body_randomization import kernel as device

    nenv = {'one': 1, 'tail': 129, 'full_tail': 129, 'restore': 129, 'wrap': 128, 'bad_sample': 129}.get(name, 7)
    case = _case(np.float32, nenv)
    if previous is not None:
        case['qpos'], case['qvel'], case['counts'] = previous[:3]
    reset = np.ones((nenv, 2), bool)
    restore = np.zeros_like(reset)
    bad = np.zeros(nenv, bool)
    if name in ('sparse', 'tail', 'restore', 'bad_old'):
        reset[:] = False
        reset[[0, 3, -1, 3]] = True
    if name == 'empty':
        reset[:] = False
    if name == 'restore':
        restore[:] = True
    if name == 'disabled':
        case['enabled'][0, :, 1] = False
        case['enabled'][1] = False
    if name == 'mixed':
        reset[::2, 1] = False
        restore[1::2, 0] = True
    if name == 'noncommuting':
        case['qpos0'][12:16] = [2, 2, 0, 0]
        case['ranges'][0, 1] = [[0, 0], [1.4, 1.4], [0, 0]]
    if name == 'fixed':
        case['qpos0'][4:8] = [1, 0, 0, 0]
        case['ranges'][1] = 0
        case['ranges'][1, 0] = [[.5, .5], [-.25, -.25], [1, 1]]
    if name == 'wrap':
        case['counts'][:4, 0] = [2**bits - 5 for bits in (16, 32, 48, 64)]
        case['counts'][:, 1] += 2**63
    if name == 'tiny':
        case['ranges'][:, 1] *= 1.e-17
    if name == 'scaled':
        case['qpos0'][4:8] *= 1.e-25
        case['qpos0'][12:16] *= 1.e25
    if name == 'bad_old':
        case['qpos'][:2, 2] = np.nan
        case['qvel'][:2, 9] = np.inf
        case['qvel'][1, 3] = -0.
    if name == 'reordered':
        for key in ('env_ids', 'episodes', 'counts', 'qpos', 'qvel'):
            case[key] = case[key][::-1]
    if name == 'new_frame':
        case['seed'] += 17
        case['qpos0'][4:8] = [-.3, 2, -.7, 1]
        case['qvel0'][9:15] *= -1
        reset[::2, 0] = False
        reset[1::2, 1] = False
    samples = np.stack([env_random_stream(case['seed'], case['env_ids'], case['episodes'], channel,
                                          case['counts'][:, index], size=12, dtype=np.float32)[1]
                        for index, channel in enumerate(case['joint_ids'])], axis=1).reshape(nenv, 2, 4, 3)
    args = {key: value for key, value in case.items() if key not in ('seed', 'episodes', 'joint_ids', 'env_ids')}
    if name == 'bad_sample':
        samples[[1, 127], 0, 0, 1] = np.nan
        samples[2, 1, 1, 0] = np.inf
        bad[[1, 2, 127]] = True
    if name == 'restore':
        samples[:] = np.nan
    if name == 'bad_base':
        args['qpos0'] = np.broadcast_to(case['qpos0'], case['qpos'].shape).copy()
        args['qpos0'][2, 4:8] = 0
        args['qpos0'][4, 12] = np.inf
        bad[[2, 4]] = True
    model, data = device.bind(**args, samples=samples, reset=reset, restore=restore)
    return model, data, expected(case, reset, restore, bad)


def expected(case, reset, restore, bad):
    if np.array_equal(reset[:, 0], reset[:, 1]) and np.all(restore == restore[0, 0]):
        rows = np.flatnonzero(reset[:, 0] & ~bad)
        pos, vel, counts, selected = reference(**case, reset_ids=rows, restore=restore[0, 0])
        return pos, vel, counts, np.broadcast_to(selected[:, None], reset.shape), bad
    pos, vel, counts = (case[key].copy() for key in ('qpos', 'qvel', 'counts'))
    committed = np.zeros_like(reset)
    for joint in range(reset.shape[1]):
        part = slice(joint, joint + 1)
        single = case.copy()
        for key in ('joint_ids', 'jnt_qposadr', 'jnt_dofadr', 'ranges', 'enabled'):
            single[key] = case[key][part]
        for restoring in (False, True):
            rows = np.flatnonzero(reset[:, joint] & ~bad & (restore[:, joint] == restoring))
            if rows.size:
                single.update(qpos=pos, qvel=vel, counts=counts[:, part])
                pos, vel, counts[:, part], selected = reference(**single, reset_ids=rows, restore=restoring)
                committed[:, joint] |= selected
    return pos, vel, counts, committed, bad


def check(name, data, actual, wanted):
    for result, target in zip(actual[2:], wanted[2:], strict=True):
        np.testing.assert_array_equal(result, target, strict=True)
    for key, result, target, starts, width in (('qpos', actual[0], wanted[0], (9, 1), 7),
                                              ('qvel', actual[1], wanted[1], (9, 2), 6)):
        assert result.dtype == target.dtype == np.float32 and result.shape == target.shape
        touched = np.zeros(target.shape, bool)
        for joint, start in enumerate(starts):
            touched[:, start:start + width] = wanted[3][:, joint, None]
        np.testing.assert_array_equal(result[~touched].view('u4'), getattr(data, key)[~touched].view('u4'))
        error = np.abs(result[touched].astype(np.float64) - target[touched])
        ratio = error / ((np.abs(target[touched].astype(np.float64)) + 1) * 16 * np.finfo(np.float32).eps)
        assert ratio.max(initial=0) <= 1
        if name == 'fixed':
            np.testing.assert_array_equal(result[:, 1:4], target[:, 1:4])


@pytest.fixture(scope='module')
def model():
    return frame('one')[0]


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_nki(model, name):
    import nki

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.randomization.free_body_randomization import kernel as device

    _, data, wanted = frame(name)
    kernel = device.build(model)
    with patch.object(nki, 'simulate', wraps=nki.simulate) as launch:
        result, info = _conv.run_segment(model, data, device.BINDING.segment)
    assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('free_body_randomization', 'kernel')
    assert launch.call_count == (data.nenv + 127) // 128
    assert all(call.args[0] is kernel.function for call in launch.call_args_list)
    check(name, data, device.unpack(result), wanted)


@pytest.fixture(scope='module')
def compiled(model, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.randomization.free_body_randomization import kernel as device

    folder = tmp_path_factory.mktemp('free_body')
    compiler = compiled_support.namespace()
    kernel = device.build(model)
    _, data, wanted = frame('one')
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['Vector'] > 0 and report['instructions']['Scalar'] > 0
    check('one', data, unpack_batches(data, [first]), wanted)
    work = folder / 'sg00'
    program, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(inputs):
        for key, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{key}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return replay


def unpack_batches(data, batches):
    from neuron_sim.io.randomization.free_body_randomization import kernel as device

    fields = {}
    for name, parts in zip(device.BINDING.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        array = np.concatenate(parts)[:data.nenv].reshape(host.shape)
        if host.dtype == bool:
            assert np.isin(array, [0, 1]).all()
        fields[name] = array.astype(host.dtype, copy=False)
    return device.unpack(data.replace(**fields))


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_compiler(model, compiled, name):
    from neuron_sim.io.randomization.free_body_randomization import kernel as device

    _, data, wanted = frame(name)
    batches = [compiled(args) for args in device.build(model).batches(data)]
    check(name, data, unpack_batches(data, batches), wanted)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiler', marks=pytest.mark.compiled)])
def test_successive_frames(model, backend, request):
    from neuron_sim.io.randomization.free_body_randomization import kernel as device

    kernel = device.build(model)
    previous = None
    for name in ('sparse', 'new_frame', 'mixed'):
        _, data, wanted = frame(name, previous)
        if backend == 'nki':
            previous = device.unpack(kernel.simulate(data))
        else:
            replay = request.getfixturevalue('compiled')
            previous = unpack_batches(data, [replay(args) for args in kernel.batches(data)])
        check(name, data, previous, wanted)
