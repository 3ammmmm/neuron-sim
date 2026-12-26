"""Shared float32 reset checks for NKI and replayed trn2 programs."""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.io.reset.joint_reset_sample.reference import joint_reset_sample as reference
from neuron_sim.io.reset.joint_reset_sample.reference import joint_reset_sample
from tests.support import compiled
from tests.support.chip_probe import resources


def inputs(nenv):
    values = _inputs(np.float32, nenv)
    values['pos_unit'][0] = 0
    values['vel_unit'][0] = 1
    if nenv > 1:
        values['pos_unit'][-1] = 1
        values['vel_unit'][-1] = 0
    return values


def check(run, values, ids, valid=None):
    selected = ids if valid is None else np.asarray(ids)[valid]
    expected = reference(**values, env_ids=selected)
    before = {key: array.tobytes() for key, array in values.items()}
    result = run(values, ids, valid)
    assert before == {key: array.tobytes() for key, array in values.items()}
    mask = expected[2]
    np.testing.assert_array_equal(result[2], mask, strict=True)
    for field, actual, target, fixed in zip(('qpos', 'qvel'), result[:2], expected[:2], ([3, 4], [1, 4]), strict=True):
        assert actual.shape == target.shape and actual.dtype == np.float32
        assert not np.shares_memory(actual, values[field])
        assert actual[~mask].tobytes() == values[field][~mask].tobytes()
        assert actual[mask][:, fixed].tobytes() == target[mask][:, fixed].tobytes()
        selected_target = target[mask].astype(np.float64)
        error = np.abs(actual[mask] - selected_target) / (np.abs(selected_target) + 1)
        ratio = error.max(initial=0.) / (16 * np.finfo(np.float32).eps)
        assert ratio <= 1
    return result


@pytest.fixture(scope='module')
def run():
    from neuron_sim.io.reset.joint_reset_sample import kernel as reset
    SPEC = reset.ResetSpec(5, 132)
    kernel = reset.build(SPEC)

    def simulate(values, ids, valid=None):
        spec, data = reset.bind(**values, env_ids=ids, valid=valid, capacity=SPEC.capacity)
        assert spec == SPEC
        return reset.unpack(kernel.simulate(data))

    return simulate


class ResetCases:
    @pytest.mark.parametrize(('nenv', 'ids'), [
        (1, None), (7, [6, 2, 4, 2]), (7, []), (129, None), (129, [128]), (129, [0]),
        (129, [128, 127, 4, 128, 2]), (259, [258, 128, 255, 1, 129, 256]),
    ])
    def test_selection(self, run, nenv, ids):
        check(run, inputs(nenv), ids)

    def test_slots(self, run):
        values = inputs(129)
        ids = [128, -1, 3, 3, 129, 0]
        for valid in ([True, False, False, True, False, False], [False] * 6,
                      [False, False, False, False, False, True]):
            check(run, values, ids, valid)

    @pytest.mark.simulator
    def test_full_capacity(self, run):
        from neuron_sim.io.reset.joint_reset_sample import kernel as reset
        SPEC = reset.ResetSpec(5, 132)
        ids = np.full(SPEC.capacity, 4, np.int32)
        ids[-1] = 128
        check(run, inputs(129), ids)

    def test_rebind(self, run):
        values = inputs(7)
        ids = [6, 0, 3]
        previous = check(run, values, ids)
        for field, index, replacement, changed in (
            ('jnt_range', 0, [.125, .875], 0), ('jnt_limited', 0, False, 0),
            ('pos_unit', (3, 0), .375, 0), ('vel_unit', (6, 2), .625, 1),
            ('pos_range', 2, [-1.2, 2.4], 0), ('qvel0', 3, -2.8, 1),
        ):
            values[field][index] = replacement
            current = check(run, values, ids)
            assert not np.array_equal(previous[changed], current[changed])
            np.testing.assert_array_equal(previous[1 - changed], current[1 - changed])
            previous = current

    def test_interval_overflow(self, run):
        values = inputs(7)
        values['qpos0'][0] = np.finfo(np.float32).max
        values['pos_range'][0] = np.finfo(np.float32).max
        with pytest.raises(ValueError):
            reference(**values)
        with pytest.raises(ValueError):
            run(values, None)

    def test_second_reset(self, run):
        values = inputs(129)
        first = check(run, values, [128, 7, 0, 3])
        values.update(qpos=first[0], qvel=first[1])
        values['pos_unit'][:] = 1 - values['pos_unit']
        values['vel_unit'][:] = 1 - values['vel_unit']
        values['jnt_range'][0] = 0.3
        values['jnt_range'][2] = [4, 5]
        values['jnt_limited'][2] = True
        values['vel_range'][2] = -0.7
        second = check(run, values, [127, 3, 128, 3])
        for old, new in zip(first[:2], second[:2], strict=True):
            assert not np.array_equal(old[128], new[128])
            np.testing.assert_array_equal(old[[0, 7]], new[[0, 7]])
        np.testing.assert_array_equal(second[0][second[2], 0], np.float32(.3))
        np.testing.assert_array_equal(second[1][second[2], 2], np.float32(-.7))

    def test_ignored(self, run):
        values = inputs(129)
        values['pos_unit'][128] = np.nan
        values['vel_unit'][128] = np.inf
        values['qvel'][128] = [-0., np.inf, np.nan, -np.inf, 2.5]
        check(run, values, [0, 127])

    @pytest.mark.parametrize('bad', [-1, 129, 2**32, np.uint64(2**64 - 1)])
    def test_bad_index(self, run, bad):
        values = inputs(129)
        ids = np.array([2, bad], dtype=np.uint64 if bad >= 0 else np.int64)
        with pytest.raises(IndexError):
            reference(**values, env_ids=ids)
        with pytest.raises(IndexError):
            run(values, ids)

    @pytest.mark.parametrize(('field', 'index', 'bad'), [
        ('jnt_range', 4, [5, 6]), ('jnt_range', 0, [1, -1]), ('jnt_range', 0, [0, np.inf]),
        ('pos_range', 2, [2, 1]), ('vel_range', 3, [1, -1]), ('qpos0', 0, np.nan), ('qvel0', 3, np.inf),
        ('pos_unit', (128, 3), np.nan), ('pos_unit', (128, 0), -.01), ('vel_unit', (128, 4), 1.01),
        ('vel_unit', (128, 2), np.inf),
    ])
    def test_atomic_rejection(self, run, field, index, bad):
        values = inputs(129)
        values[field][index] = bad
        ids = [0, 3, 128] if field.endswith('_unit') else []
        before = {key: array.tobytes() for key, array in values.items()}
        with pytest.raises(ValueError):
            reference(**values, env_ids=ids)
        with pytest.raises(ValueError):
            run(values, ids)
        assert before == {key: array.tobytes() for key, array in values.items()}


@pytest.mark.simulator
class TestSimulation(ResetCases):
    def test_many_batches(self, run):
        from neuron_sim.io.reset.joint_reset_sample import kernel as reset
        SPEC = reset.ResetSpec(5, 132)
        ids = np.random.default_rng(114).choice(2049, size=SPEC.capacity, replace=False)
        check(run, inputs(2049), ids)

    @pytest.mark.parametrize('field', ['qvel', 'jnt_range', 'jnt_limited', 'qvel0', 'pos_unit'])
    def test_shape(self, field):
        from neuron_sim.io.reset.joint_reset_sample import kernel as reset
        values = inputs(7)
        values[field] = values[field][:1]
        with pytest.raises(ValueError):
            reset.bind(**values)

    @pytest.mark.parametrize('ids', [[1.0], [True], [[3]], 1])
    def test_id_type(self, ids):
        from neuron_sim.io.reset.joint_reset_sample import kernel as reset
        with pytest.raises(TypeError):
            reset.joint_reset_sample(**inputs(7), env_ids=ids)

    @pytest.mark.parametrize('field', ['qpos', 'qvel', 'jnt_limited', 'vel_range', 'pos_unit'])
    def test_no_cast(self, field):
        from neuron_sim.io.reset.joint_reset_sample import kernel as reset
        values = inputs(7)
        values[field] = values[field].astype(np.float64)
        with pytest.raises(ValueError):
            reset.joint_reset_sample(**values)

    @pytest.mark.parametrize('ids', [None, [], [0], [4, 3, 4]])
    def test_default_capacity(self, ids):
        from neuron_sim.io.reset.joint_reset_sample import kernel as reset
        values = inputs(7)
        for actual, target in zip(reset.joint_reset_sample(**values, env_ids=ids),
                                  reference(**values, env_ids=ids), strict=True):
            np.testing.assert_array_equal(actual, target, strict=True)


def readback(data, batches):
    from neuron_sim.io.reset.joint_reset_sample import kernel as reset
    assert len(batches) == (data.nenv + 127) // 128
    updates = {}
    for name, parts in zip(reset.BINDING.writes, zip(*batches, strict=True), strict=True):
        field = getattr(data, name)
        for tile in parts:
            assert tile.shape == (128, 1, 1, field.shape[1] if field.ndim == 2 else 1)
            if field.dtype == bool:
                assert tile.dtype == np.int32 and np.all((tile == 0) | (tile == 1))
            else:
                assert tile.dtype == np.float32
        updates[name] = np.concatenate(parts)[:data.nenv].reshape(field.shape).astype(field.dtype, copy=False)
    return reset.unpack(data.replace(**updates))


@pytest.mark.compiled
class TestCompiled(ResetCases):
    """Run the same selection, numeric and rejection checks without calling nki.simulate."""

    @pytest.fixture(scope='module')
    def run(self, tmp_path_factory):
        from nki import _config

        from neuron_sim.io.reset.joint_reset_sample import kernel as reset
        SPEC = reset.ResetSpec(5, 132)
        folder = tmp_path_factory.mktemp('joint_reset')
        compiler = compiled.namespace()
        kernel = reset.build(SPEC)
        initial = inputs(7)
        ids = [3, 5, 1]
        spec, data = reset.bind(**initial, env_ids=ids, capacity=SPEC.capacity)
        assert spec == SPEC
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                                   artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        resources(folder)
        compiler['instruction_counts'](folder)
        check(lambda *_: readback(data, [first]), initial, ids)

        work = folder / 'sg00'
        program, = work.glob('bir_debug.*after-hbm_usage*.json')
        driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
        outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

        def replay(args):
            for name, value in zip(kernel.reads, args, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in outputs:
                path.unlink()
            subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}',
                            f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
            return tuple(np.load(path) for path in outputs)

        def execute(values, ids, valid=None):
            spec, bound = reset.bind(**values, env_ids=ids, valid=valid, capacity=SPEC.capacity)
            assert spec == SPEC
            return readback(bound, [replay(args) for args in kernel.batches(bound)])

        return execute


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _inputs(dtype, nenv=7):
    rng = np.random.default_rng(1401)
    shape = (nenv, 5)
    return dict(
        qpos=-np.arange(nenv * 5, dtype=dtype).reshape(shape),
        qvel=rng.normal(size=shape).astype(dtype),
        qpos0=np.array([1, -2, 5, 0, 3], dtype=dtype),
        qvel0=np.array([-1, 2, 0, 3, -4], dtype=dtype),
        pos_range=np.array([[-3, 5], [-1, 2], [-2, 3], [1, 1], [-2, 1]], dtype=dtype),
        vel_range=np.array([[-2, 3], [1, 1], [-5, -1], [0, 2], [0, 0]], dtype=dtype),
        jnt_limited=np.array([True, True, False, False, True]),
        jnt_range=np.array([[0, 2], [-4, -1], [0, 0], [np.nan, np.inf], [4, 6]], dtype=dtype),
        pos_unit=(rng.integers(2**48, size=shape) / 2**48).astype(dtype),
        vel_unit=(rng.integers(2**48, size=shape) / 2**48).astype(dtype),
    )


def _reference(data, ids):
    pos, vel = (data[key].astype(np.float64) for key in ('qpos', 'qvel'))
    committed = np.zeros(len(pos), dtype=bool)
    for row in range(len(pos)):
        if ids is not None and row not in ids:
            continue
        committed[row] = True
        for joint, limited in enumerate(data['jnt_limited']):
            start = float(data['qpos0'][joint])
            low, high = (start + float(offset) for offset in data['pos_range'][joint])
            if limited:
                left, right = map(float, data['jnt_range'][joint])
                low, high = max(left, low), min(right, high)
            assert low <= high
            pos[row, joint] = low + (high - low) * float(data['pos_unit'][row, joint])
            slow, fast = map(float, data['vel_range'][joint])
            delta = slow + (fast - slow) * float(data['vel_unit'][row, joint])
            vel[row, joint] = float(data['qvel0'][joint]) + delta
    return pos, vel, committed


@pytest.mark.parametrize(('nenv', 'ids'), [
    (1, None), (7, []), (7, [5, 0, 3]), (7, [6, 2, 6, 2]), (7, np.arange(6, -1, -1)),
    (129, None), (129, np.array([128, 7, 127, 0, 64], dtype=np.uint32)),
])
def test_scalar_reference(dtype, nenv, ids):
    data = _inputs(dtype, nenv)
    expected_pos, expected_vel, selected = _reference(data, ids)
    for value in data.values():
        value.flags.writeable = False
    pos, vel, committed = joint_reset_sample(**data, env_ids=ids)
    np.testing.assert_array_equal(committed, selected, strict=True)
    for name, actual, expected, fixed in [('qpos', pos, expected_pos, [3, 4]), ('qvel', vel, expected_vel, [1, 4])]:
        assert actual.dtype == dtype and actual.shape == expected.shape
        assert actual[~selected].tobytes() == data[name][~selected].tobytes()
        assert actual[selected][:, fixed].tobytes() == expected[selected][:, fixed].astype(dtype).tobytes()
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, expected)
        else:
            error = np.abs(actual - expected) / (np.abs(expected) + 1)
            ratio = error.max() / (16 * np.finfo(np.float32).eps)
            assert ratio <= 1


def test_intersection_quantiles(dtype):
    data = _inputs(dtype, 9)
    grid = np.arange(9, dtype=dtype) / 8
    data['pos_unit'][:] = grid[:, None]
    data['vel_unit'][:] = grid[::-1, None]
    pos, vel, _ = joint_reset_sample(**data)
    np.testing.assert_array_equal(pos[:, 0], 2 * grid)
    np.testing.assert_array_equal(pos[:, 1], -3 + 2 * grid)
    np.testing.assert_array_equal(pos[:, 2], 3 + 5 * grid)
    np.testing.assert_array_equal(vel[:, 0], 2 - 5 * grid)


def test_fixed_limit_and_velocity(dtype):
    data = _inputs(dtype)
    data['jnt_range'][0] = 0.3
    data['vel_range'][2] = -0.7
    pos, vel, _ = joint_reset_sample(**data)
    np.testing.assert_array_equal(pos[:, 0], np.full(7, 0.3, dtype=dtype), strict=True)
    np.testing.assert_array_equal(vel[:, 2], np.full(7, -0.7, dtype=dtype), strict=True)


def test_unselected_samples_ignored(dtype):
    data = _inputs(dtype)
    data['pos_unit'][1] = np.nan
    data['vel_unit'][1] = np.inf
    data['qvel'][1, 0] = -0.0
    pos, vel, _ = joint_reset_sample(**data, env_ids=[4, 2])
    assert pos[1].tobytes() == data['qpos'][1].tobytes()
    assert vel[1].tobytes() == data['qvel'][1].tobytes()


@pytest.mark.parametrize(('ids', 'error'), [
    ([2, -1], IndexError), ([0, 7], IndexError), (np.array([1, 2**64 - 1], np.uint64), IndexError),
    ([1.0], TypeError), ([True], TypeError), ([[3]], TypeError), (2, TypeError),
])
def test_invalid_ids(dtype, ids, error):
    data = _inputs(dtype)
    before = {key: value.tobytes() for key, value in data.items()}
    with pytest.raises(error):
        joint_reset_sample(**data, env_ids=ids)
    assert before == {key: value.tobytes() for key, value in data.items()}


@pytest.mark.parametrize(('field', 'index', 'bad'), [
    ('jnt_range', 4, [5, 6]), ('jnt_range', 1, [-6, -4]), ('jnt_range', 0, [1, -1]),
    ('jnt_range', 0, [0, np.inf]), ('pos_range', 2, [2, 1]), ('vel_range', 3, [1, -1]),
    ('qpos0', 0, np.nan), ('qvel0', 3, np.inf), ('pos_range', 1, [0, np.inf]),
    ('pos_unit', (6, 0), -0.01), ('pos_unit', (6, 3), np.nan), ('vel_unit', (6, 4), 1.01),
    ('vel_unit', (6, 2), np.inf),
])
def test_atomic_rejection(dtype, field, index, bad):
    data = _inputs(dtype)
    data[field][index] = bad
    before = {key: value.tobytes() for key, value in data.items()}
    with pytest.raises(ValueError):
        joint_reset_sample(**data, env_ids=[0, 3, 6])
    assert before == {key: value.tobytes() for key, value in data.items()}


@pytest.mark.parametrize('field', ['qvel', 'qpos0', 'pos_range', 'jnt_limited', 'vel_unit'])
def test_no_broadcast_or_cast(dtype, field):
    data = _inputs(dtype)
    original = data[field]
    for invalid in (original[:1], original.astype(np.int32)):
        data[field] = invalid
        with pytest.raises(ValueError):
            joint_reset_sample(**data)
