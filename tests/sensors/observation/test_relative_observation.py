"""Check moving frames by differentiating homogeneous transforms.

Replay changing moving-frame snapshots through one NKI build and one scheduled trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.sensors.observation.relative_observation.reference import relative_observation
from neuron_sim.sensors.observation.relative_observation.reference import relative_observation as reference
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def snapshot(dtype, nenv, nbody=5):
    rng = np.random.default_rng(3401)
    pos, linear, angular = rng.uniform(-1, 1, (3, nenv, nbody, 3)).astype(dtype)
    quat = rng.normal(size=(nenv, nbody, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return pos, quat.astype(dtype), linear, angular


def rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
    return matrix.reshape(3, 3)


def transform(frame, row, index):
    pose = np.eye(4)
    rate = np.zeros((4, 4))
    if index == -1:
        return pose, rate, np.array([1.0, 0.0, 0.0, 0.0])
    pos, quat, linear, angular = (field[row, index].astype(float) for field in frame)
    wx, wy, wz = angular
    skew = np.array([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])
    pose[:3, :3] = rotation(quat)
    pose[:3, 3] = pos
    rate[:3, :3] = skew @ pose[:3, :3]
    rate[:3, 3] = linear
    return pose, rate, quat


def check_close(actual, expected, dtype):
    bound = (16 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-12) * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual - expected) / bound, initial=0)
    assert ratio <= 1, (ratio, actual, expected)
    return ratio


def check_frame(frame, refs, bodies, result, valid):
    dtype = frame[0].dtype
    np.testing.assert_array_equal(result.valid, np.asarray(valid, dtype=bool), strict=True)
    assert result.obs.shape == (len(refs), 13)
    assert all(field.dtype == dtype for field in (*result[:4], result.obs))
    for field, start, stop in zip(result[:4], (0, 3, 7, 10), (3, 7, 10, 13), strict=True):
        np.testing.assert_array_equal(field, result.obs[:, start:stop], strict=True)
    np.testing.assert_array_equal(result.obs[~result.valid], 0)
    peak = 0
    for row in np.flatnonzero(valid):
        base, base_rate, base_quat = transform(frame, row, refs[row])
        target, target_rate, target_quat = transform(frame, row, bodies[row])
        relative = np.linalg.solve(base, target)
        rate = np.linalg.solve(base, target_rate - base_rate @ relative)
        spin = rate[:3, :3] @ relative[:3, :3].T
        angular = spin[[2, 0, 1], [1, 2, 0]]
        quat = np.empty(4)
        mujoco.mju_mulQuat(quat, base_quat * [1, -1, -1, -1], target_quat)
        expected = np.concatenate((relative[:3, 3], quat, rate[:3, 3], angular))
        peak = max(
            peak,
            check_close(result.obs[row], expected, dtype),
            check_close(rotation(result.quat[row].astype(float)), relative[:3, :3], dtype),
        )


@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_heterogeneous_frames(dtype, nenv):
    frame = snapshot(dtype, nenv)
    rows = np.arange(nenv)
    refs = (rows * 5 + 2) % 6 - 1
    bodies = (rows * 3 + 4).astype(np.uint16) % 5
    for field in (*frame, refs, bodies):
        field.flags.writeable = False
    result = relative_observation(*frame, refs, bodies)
    check_frame(frame, refs, bodies, result, np.ones(nenv, bool))


@pytest.mark.parametrize(
    ("speed", "spin", "expected"),
    [
        (6, 3, [0, 0, 0, 0, 0, 0]),
        (-6, -3, [0, -12, 0, 0, 0, -6]),
        (0, 0, [0, -6, 0, 0, 0, -3]),
    ],
)
def test_reference_transport(dtype, speed, spin, expected):
    pos = np.array([[[1, 2, 0], [3, 2, 0]]], dtype)
    quat = np.array([[[1, 0, 0, 0], [0, 1, 0, 0]]], dtype)
    linear = np.array([[[4, 1, 0], [4, 1 + speed, 0]]], dtype)
    angular = np.array([[[0, 0, 3], [0, 0, spin]]], dtype)
    frame = pos, quat, linear, angular
    result = relative_observation(*frame, [0], [1])
    np.testing.assert_array_equal(result.obs[0, 7:], expected)
    check_frame(frame, [0], [1], result, [True])


def test_shared_translation_and_self(dtype):
    frame = snapshot(dtype, 2)
    frame[2][:] = [1, 2, 3]
    frame[3][0] = 0
    result = relative_observation(*frame, [2, 4], [1, 4])
    np.testing.assert_array_equal(result.obs[:, 7:], 0)
    np.testing.assert_array_equal(result.pos[1], 0)
    check_frame(frame, [2, 4], [1, 4], result, [True, True])


def test_world_ignores_missing_bodies(dtype):
    frame = snapshot(dtype, 1)
    for field in frame:
        field[:, 1:] = np.nan
    result = relative_observation(*frame, [-1], [0], body_valid=np.array([[True, False, False, False, False]]))
    np.testing.assert_array_equal(result.obs, np.concatenate(frame, axis=-1)[:, 0])
    check_frame(frame, [-1], [0], result, [True])


def test_missing_reset_and_next_frame(dtype):
    frame = snapshot(dtype, 8)
    refs, bodies = [0] * 8, [1] * 8
    present = np.ones((8, 5), bool)
    present[0, 0] = present[1, 1] = present[6, 2] = False
    present.flags.writeable = False
    frame[0][2, 0] = np.nan
    frame[1][3, 1] = 0
    frame[2][4, 1] = np.inf
    frame[3][5, 0] = -np.inf
    with np.errstate(all="raise"):
        result = relative_observation(*frame, refs, bodies, body_valid=present, reset_ids=[7])
    check_frame(frame, refs, bodies, result, [False] * 6 + [True, False])
    fresh = snapshot(dtype, 8)
    fresh[0][:, 1] += 1
    check_frame(fresh, refs, bodies, relative_observation(*fresh, refs, bodies), [True] * 8)


def test_all_reset(dtype):
    frame = snapshot(dtype, 1)
    result = relative_observation(*frame, [-1], [2], reset_ids=[0])
    check_frame(frame, [-1], [2], result, [False])


@pytest.mark.parametrize(
    ("field", "bad", "error"),
    [
        ("ref_id", [-2], IndexError),
        ("ref_id", [5], IndexError),
        ("body_id", [-1], IndexError),
        ("body_id", [5], IndexError),
        ("body_id", np.array([2**64 - 1], np.uint64), IndexError),
        ("reset_ids", [-1], IndexError),
        ("reset_ids", [1], IndexError),
        ("ref_id", [False], ValueError),
        ("body_id", [1.0], ValueError),
        ("reset_ids", [True], ValueError),
        ("ref_id", [[1]], ValueError),
        ("body_id", [0, 1], ValueError),
        ("body_valid", np.ones((1, 5), int), ValueError),
        ("body_valid", np.ones((1, 1), bool), ValueError),
    ],
)
def test_bad_identity_or_mask(field, bad, error):
    options = dict(ref_id=[0], body_id=[1], reset_ids=[0])
    options[field] = bad
    with pytest.raises(error, match=field):
        relative_observation(*snapshot(np.float64, 1), **options)


@pytest.mark.parametrize("index", range(4))
def test_mismatched_frame(index):
    frame = list(snapshot(np.float32, 2))
    frame[index] = frame[index].astype(np.float64)
    with pytest.raises(ValueError):
        relative_observation(*frame, [0, 1], [1, 2])
    frame[index] = frame[index][:1].astype(np.float32)
    with pytest.raises(ValueError):
        relative_observation(*frame, [0, 1], [1, 2])


def inputs(nenv):
    rows = np.arange(nenv)
    return (*snapshot(np.float32, nenv), rows % 5, (rows + 2) % 5)


def compile_once(program, folder):
    from nki import _config
    from neuron_sim.sensors.observation.relative_observation import kernel
    compiler = compiled.namespace()
    initial = inputs(7)
    args = next(program.batches(kernel.bind(*initial)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= 212984
    compiler['instruction_counts'](folder)
    compare(initial, {}, [first])
    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(2)]

    def replay(*batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in outputs)

    return replay


def compare(args, kwargs, batches):
    from neuron_sim.sensors.observation.relative_observation import kernel
    expected = reference(*args, **kwargs)
    nenv = len(expected.valid)
    assert len(batches) == (nenv + 127) // 128
    for obs, valid in batches:
        assert obs.shape == (128, 1, 1, 13) and obs.dtype == np.float32
        assert valid.shape == (128, 1, 1, 1) and valid.dtype == np.int32
    obs, valid = (np.concatenate(parts)[:nenv, 0, 0] for parts in zip(*batches, strict=True))
    np.testing.assert_array_equal(valid[:, 0], expected.valid.astype(np.int32), strict=True)
    actual = kernel.unpack(obs, valid[:, 0].astype(bool))
    check_frame(args[:4], *args[4:], actual, expected.valid)
    for name in ('pos', 'quat', 'linvel', 'angvel', 'obs'):
        value, target = getattr(actual, name), getattr(expected, name)
        check_close(value.astype(float), target.astype(float), np.float32)
    return actual


@pytest.fixture(scope='module', params=['nki', 'compiler'])
def execute(request, tmp_path_factory):
    from neuron_sim.sensors.observation.relative_observation import kernel
    program = kernel.build(5)
    launch = program.simulate_batch if request.param == 'nki' else compile_once(program, tmp_path_factory.mktemp('obs'))

    def batches(data):
        return [launch(*batch) for batch in program.batches(data)]

    return batches


@pytest.fixture
def run(execute):
    from neuron_sim.sensors.observation.relative_observation import kernel

    def observe(*args, **kwargs):
        data = kernel.bind(*args, **kwargs)
        return compare(args, kwargs, execute(data))

    return observe


@pytest.fixture(params=[1, 7, 129])
def nenv(request):
    return request.param


@pytest.mark.simulator
@pytest.mark.compiled
def test_rebind(run, nenv):
    *frame, refs, bodies = inputs(nenv)
    original = run(*frame, refs, bodies)
    refs = (refs + 1) % 5
    moved = run(*frame, refs, bodies)
    assert not np.array_equal(original.pos, moved.pos)
    bodies = (bodies + 1) % 5
    selected = run(*frame, refs, bodies)
    assert not np.array_equal(moved.pos, selected.pos)
    frame[3][np.arange(nenv), refs, 2] += 1
    spun = run(*frame, refs, bodies)
    np.testing.assert_array_equal(selected.pos, spun.pos)
    assert not np.array_equal(selected.linvel, spun.linvel)


@pytest.mark.simulator
@pytest.mark.compiled
def test_world_and_self(run, nenv):
    *frame, refs, bodies = inputs(nenv)
    same = run(*frame, refs, refs)
    np.testing.assert_array_equal(same.linvel, 0)
    mask = np.zeros((nenv, 5), bool)
    mask[np.arange(nenv), bodies] = True
    for field in frame:
        field[~mask] = np.nan
    world = run(*frame, np.full(nenv, -1), bodies, body_valid=mask)
    assert world.valid.all()
    for actual, field in zip(world[:4], frame, strict=True):
        np.testing.assert_array_equal(actual, field[np.arange(nenv), bodies])


@pytest.mark.simulator
@pytest.mark.compiled
def test_kernel_transport(run, nenv):
    pos, quat, linear, angular, refs, bodies = inputs(nenv)
    rows = np.arange(nenv)
    pos[rows, refs], pos[rows, bodies] = [1, 0, 0], [3, 0, 0]
    linear[rows, refs], linear[rows, bodies] = [3, 1, 0], [3, 5, 0]
    angular[:] = [0, 0, 2]
    moving = run(pos, quat, linear, angular, refs, bodies)
    np.testing.assert_array_equal(moving.obs[:, 7:], 0)
    angular[rows, refs, 2] = -2
    reverse = run(pos, quat, linear, angular, refs, bodies)
    check_close(np.linalg.norm(reverse.linvel, axis=1), 8., np.float32)


@pytest.mark.simulator
@pytest.mark.compiled
def test_mask_and_reset(run, nenv):
    *frame, refs, bodies = inputs(nenv)
    mask = np.ones((nenv, 5), bool)
    baseline = run(*frame, refs, bodies, body_valid=mask)
    for selected in (refs, bodies):
        mask[-1, selected[-1]] = False
        missing = run(*frame, refs, bodies, body_valid=mask)
        assert not missing.valid[-1]
        mask[:] = True
    cleared = run(*frame, refs, bodies, reset_ids=np.arange(nenv))
    np.testing.assert_array_equal(cleared.obs, 0)
    restored = run(*frame, refs, bodies, body_valid=mask)
    np.testing.assert_array_equal(restored.obs, baseline.obs)


@pytest.mark.simulator
@pytest.mark.compiled
def test_reorder(run, nenv):
    args = inputs(nenv)
    before = run(*args, reset_ids=[0])
    order = np.arange(nenv)[::-1]
    after = run(*(field[order] for field in args), reset_ids=[nenv - 1])
    np.testing.assert_array_equal(after.obs, before.obs[order])
    np.testing.assert_array_equal(after.valid, before.valid[order])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('field,bad', [(0, np.nan), (1, 0.), (1, np.inf), (2, -np.inf), (3, np.nan)])
def test_bad_selected_only(run, field, bad):
    *frame, refs, bodies = inputs(129)
    frame[field][0, refs[0]] = bad
    frame[field][-1, bodies[-1]] = bad
    frame[field][1, 0] = bad
    result = run(*frame, refs, bodies)
    np.testing.assert_array_equal(np.flatnonzero(~result.valid), [0, 128])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('index,bad', [(4, -2), (4, 5), (5, -1), (5, 5), (5, 2**32)])
def test_invalid_identity(run, index, bad):
    args = inputs(7)
    args[index][3] = bad
    for observe in (reference, run):
        with pytest.raises(IndexError):
            observe(*args)


@pytest.mark.simulator
@pytest.mark.compiled
def test_device_rejects_out_of_range(execute):
    from neuron_sim.sensors.observation.relative_observation import kernel
    args = inputs(7)
    data = kernel.bind(*args)
    data.ref_id[:2] = [-2, 5]
    data.body_id[2:4] = [-1, 5]
    (obs, valid), = execute(data)
    np.testing.assert_array_equal(valid[:7, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(obs[:4], 0)
    check_close(obs[4:7, 0, 0], reference(*args).obs[4:], np.float32)


@pytest.mark.simulator
def test_nki_launcher():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.sensors.observation.relative_observation import kernel
    model = loader.put_model(testing.model('pendula'))
    rows = np.arange(129)
    args = (*snapshot(np.float32, 129, model.nbody), rows % model.nbody, (rows + 1) % model.nbody)
    data = kernel.bind(*args)
    for reset in (False, True):
        data.reset[-1] = reset
        with _testing.simulator_only():
            data = launcher.run_segment(model, data, kernel.BINDING.segment, device='sim')
        expected = reference(*args, reset_ids=[128] if reset else ())
        np.testing.assert_array_equal(data.valid, expected.valid, strict=True)
        check_close(data.obs, expected.obs, np.float32)
        np.testing.assert_array_equal(data.obs[~data.valid], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,nbody', [(0, 0), (1, 1), (7, 3), (129, 9)])
def test_nki_public_entry(nenv, nbody):
    from neuron_sim.sensors.observation.relative_observation import kernel
    frame = snapshot(np.float32, nenv, nbody)
    rows = np.arange(nenv)
    args = (*frame, rows % (nbody + 1) - 1, rows % max(1, nbody))
    actual = kernel.relative_observation(*args)
    check_frame(frame, *args[4:], actual, np.ones(nenv, bool))
    check_close(actual.obs, reference(*args).obs, np.float32)
