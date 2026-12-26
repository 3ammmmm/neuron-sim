"""Independent homogeneous transforms and world twists for indexed resets.

Run the same transactional checks on NKI and the allocated trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from neuron_sim.io.reset.rigid_scene_reset.reference import rigid_scene_reset
from neuron_sim.io.reset.rigid_scene_reset.reference import rigid_scene_reset as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(scope='module')
def model():
    scene = mujoco.MjModel.from_xml_string('''<mujoco><compiler angle="radian"/><worldbody>
      <body><geom size=".1"/></body>
      <body><freejoint/><geom size=".1"/>
        <body><joint range="-1 1"/><geom size=".1"/></body>
      </body>
      <body><freejoint/><geom size=".1"/>
        <body><joint type="ball"/><geom size=".1"/></body>
      </body>
      <body><freejoint/><geom size=".1"/></body>
    </worldbody></mujoco>''')
    return loader.put_model(scene)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _sample(dtype, count=7):
    rng = np.random.default_rng(1919 + count)

    def vectors(width=3):
        return rng.uniform(-.5, .5, (count, width)).astype(dtype)

    def uniform_quat():
        gaussian = rng.standard_normal((count, 4))
        return (gaussian / np.linalg.norm(gaussian, axis=1, keepdims=True)).astype(dtype)

    qpos = vectors(26)
    qpos[:, 7] = 1
    for start in (3, 11, 15, 22):
        qpos[:, start:start + 4] = uniform_quat()
    return dict(qpos=qpos, qvel=vectors(22), rotation=uniform_quat(), translation=vectors(),
                pivot=vectors(), linear=vectors(), angular=vectors())


def _matrix(quat):
    result = np.empty(9)
    value = quat.astype(np.float64)
    mujoco.mju_quat2Mat(result, value / np.linalg.norm(value))
    return result.reshape(3, 3)


def _frame(pose):
    frame = np.eye(4)
    frame[:3, :3] = _matrix(pose[3:])
    frame[:3, 3] = pose[:3]
    return frame


def _check(actual, expected, dtype):
    ratio = np.abs(np.asarray(actual, np.float64) - expected) / ((1 + np.abs(expected)) * 16 * np.finfo(dtype).eps)
    assert np.all(ratio <= 1), ratio
    return ratio.max(initial=0)


@pytest.mark.parametrize(('count', 'ids', 'bodies'), [
    (1, None, None), (7, [], None), (7, None, []), (7, [6, 0, 6, 3], [6, 2, 6]),
    (7, [2, 5], [4]), (129, None, None), (129, [128, 0, 7, 127], [4, 2]),
])
def test_homogeneous_reference(model, dtype, count, ids, bodies):
    data = _sample(dtype, count)
    for value in data.values():
        value.flags.writeable = False
    pos, vel, committed = rigid_scene_reset(model, **data, env_ids=ids, body_ids=bodies)
    selected = np.ones(count, bool) if ids is None else np.isin(np.arange(count), ids)
    roots = [(2, 0, 0), (4, 8, 7), (6, 19, 16)]
    if bodies is not None:
        roots = [root for root in roots if root[0] in bodies]
    np.testing.assert_array_equal(committed, selected & bool(roots), strict=True)
    for result, source, index, width in [(pos, data['qpos'], 1, 7), (vel, data['qvel'], 2, 6)]:
        assert result.dtype == dtype and result.shape == source.shape and not np.shares_memory(result, source)
        protected = np.ones_like(source, bool)
        for root in roots:
            protected[selected, root[index]:root[index] + width] = False
        assert result[protected].tobytes() == source[protected].tobytes()
    maximum = 0
    for row in np.flatnonzero(committed):
        fields = ('pivot', 'translation', 'linear', 'angular')
        center, shift, drift, spin = (data[key][row].astype(float) for key in fields)
        rotation = _matrix(data['rotation'][row])
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = center + shift - rotation @ center
        before, after = [], []
        for _, address, dof in roots:
            old = _frame(data['qpos'][row, address:address + 7])
            new = _frame(pos[row, address:address + 7])
            expected = transform @ old
            before.append(old)
            after.append(new)
            speed = data['qvel'][row, dof:dof + 6].astype(float)
            linear = rotation @ speed[:3] + drift + np.cross(spin, expected[:3, 3] - center - shift)
            world_spin = rotation @ old[:3, :3] @ speed[3:] + spin
            local = expected[:3, :3].T @ world_spin
            length = np.linalg.norm(pos[row, address + 3:address + 7].astype(float))
            maximum = max(maximum, _check(new, expected, dtype), _check(length, 1., dtype),
                          _check(vel[row, dof:dof + 6], np.r_[linear, local], dtype))
        for index in range(1, len(roots)):
            maximum = max(maximum, _check(np.linalg.inv(after[0]) @ after[index],
                                          np.linalg.inv(before[0]) @ before[index], dtype))


def test_inverse_with_twist(model, dtype):
    data = _sample(dtype)
    pos, vel, _ = rigid_scene_reset(model, **data)
    inverse = data['rotation'].copy()
    inverse[:, 1:] *= -1
    matrices = np.stack([_matrix(quat) for quat in inverse])
    drift, spin = (np.einsum('eij,ej->ei', -matrices, data[key]).astype(dtype) for key in ('linear', 'angular'))
    restored, speeds, _ = rigid_scene_reset(model, pos, vel, rotation=inverse, translation=-data['translation'],
                                            pivot=data['pivot'] + data['translation'], linear=drift, angular=spin)
    max(_check(restored, data['qpos'], dtype), _check(speeds, data['qvel'], dtype))


def test_spin_about_translated_pivot(model, dtype):
    data = _sample(dtype, 1)
    data['qvel'].fill(0)
    data['qpos'][0, :7] = [3, 1, 0, 2, 0, 0, 0]
    pos, vel, _ = rigid_scene_reset(model, data['qpos'], data['qvel'], body_ids=[2],
                                    rotation=np.array([0, 0, 0, -3], dtype), translation=np.array([5, 0, 1], dtype),
                                    pivot=np.array([1, 1, 0], dtype), angular=np.array([1, 0, 2], dtype))
    np.testing.assert_array_equal(pos[0, :7], [4, 1, 1, 0, 0, 0, -1])
    np.testing.assert_array_equal(vel[0, :6], [0, -4, 0, -1, 0, 2])


def test_inactive_invalid_values(model, dtype):
    data = _sample(dtype)
    data['qpos'][:, 11:15] = 0
    data['qvel'][:, 7] = np.nan
    data['qpos'][0] = np.nan
    pos, vel, mask = rigid_scene_reset(model, data['qpos'], data['qvel'], rotation=np.array([1, 0, 0, 0], dtype),
                                       translation=np.ones(3, dtype), env_ids=[1], body_ids=[2, 6])
    np.testing.assert_array_equal(mask, np.arange(7) == 1)
    assert pos[0].tobytes() == data['qpos'][0].tobytes()
    assert pos[:, 8:15].tobytes() == data['qpos'][:, 8:15].tobytes()
    assert vel.tobytes() == data['qvel'].tobytes()


@pytest.mark.parametrize(('key', 'bad', 'error'), [
    ('env_ids', [0, 7], IndexError), ('env_ids', [1, -1], IndexError), ('env_ids', [1.5], ValueError),
    ('env_ids', [True], ValueError), ('env_ids', [[2]], ValueError), ('body_ids', [2, 7], IndexError),
    ('body_ids', [2, 0], ValueError), ('body_ids', [2, 1], ValueError), ('body_ids', [4, 3], ValueError),
    ('body_ids', [6, 5], ValueError), ('body_ids', [2, -1], IndexError),
    ('env_ids', [2, False], ValueError),
])
def test_bad_selection(model, dtype, key, bad, error):
    data = _sample(dtype)
    snapshot = [value.tobytes() for value in data.values()]
    with pytest.raises(error):
        rigid_scene_reset(model, **data, **{key: bad})
    assert [value.tobytes() for value in data.values()] == snapshot


@pytest.mark.parametrize(('key', 'column', 'bad'), [
    ('qpos', slice(22, 26), 0), ('qpos', 19, np.inf), ('qpos', 12, np.nan), ('qvel', 21, np.nan),
    ('rotation', slice(None), 0), ('rotation', 2, np.inf), ('translation', 1, np.nan),
    ('linear', 0, np.inf), ('angular', 2, np.nan), ('pivot', 1, -np.inf),
])
def test_atomic_rejection(model, dtype, key, column, bad):
    data = _sample(dtype)
    data[key][-1, column] = bad
    snapshot = [value.tobytes() for value in data.values()]
    with pytest.raises(ValueError):
        rigid_scene_reset(model, **data, env_ids=[1, 6])
    assert [value.tobytes() for value in data.values()] == snapshot
    _, _, mask = rigid_scene_reset(model, **data, env_ids=[1])
    np.testing.assert_array_equal(mask, np.arange(7) == 1)


@pytest.mark.parametrize('key', ['qpos', 'qvel', 'rotation', 'translation', 'pivot', 'linear', 'angular'])
def test_bad_layout(model, dtype, key):
    data = _sample(dtype)
    original = data[key]
    data[key] = original[:, :-1]
    with pytest.raises(ValueError):
        rigid_scene_reset(model, **data)
    data[key] = original.astype(np.float32 if dtype == np.float64 else np.float64)
    with pytest.raises(ValueError):
        rigid_scene_reset(model, **data)


def test_transport_overflow(model, dtype):
    data = _sample(dtype)
    data['rotation'][:] = [1, 0, 0, 0]
    data['qpos'][-1, 19] = data['translation'][-1, 0] = np.finfo(dtype).max
    snapshot = [value.tobytes() for value in data.values()]
    with pytest.raises(ValueError, match='nonfinite transformed state'):
        rigid_scene_reset(model, **data)
    assert [value.tobytes() for value in data.values()] == snapshot


kernel_model = model
LEVELS = ('nki', 'trn2')


def _compile(kernel, data, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    tools = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = tools['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                           artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == kernel.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.output_names))]

    def replay(batch):
        for name, value in zip(kernel.input_names, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={tables}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return first, replay


def _readback(data, batches):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    updates = {}
    assert len(batches) == (data.nenv + 127) // 128
    for name, parts in zip(reset.BINDING.writes, zip(*batches, strict=True), strict=True):
        field = getattr(data, name)
        for tile in parts:
            assert tile.shape == (128, 1, 1, field.shape[1] if field.ndim == 2 else 1)
            if field.dtype == bool:
                assert tile.dtype == np.int32 and np.all((tile == 0) | (tile == 1))
            else:
                assert tile.dtype == np.float32
        updates[name] = np.concatenate(parts)[:data.nenv].reshape(field.shape).astype(field.dtype, copy=False)
    return data.replace(**updates)


@pytest.fixture(scope='module', params=LEVELS)
def run(request, model, tmp_path_factory):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    kernel = reset.build(model)
    assert kernel is reset.build(model)
    if request.param == 'nki':
        def simulate(data):
            result = launcher.run_segment(model, data, reset.BINDING.segment, device='sim')
            info = launcher.last_run()
            assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('rigid_scene_reset', 'kernel')
            return result
        return simulate

    initial = _sample(np.float32)
    data = reset.bind(model, **initial)
    first, replay = _compile(kernel, data, tmp_path_factory.mktemp('scene'))
    _compare(model, initial, _readback(data, [first]))

    def compiled(bound):
        return _readback(bound, [replay(batch) for batch in kernel.batches(bound)])

    return compiled


def _compare(model, args, result):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    expected = reference(model, **args)
    actual = reset.unpack(result)
    np.testing.assert_array_equal(actual[2], expected[2], strict=True)
    assert not result.bad_value.any()
    for name, value, target, addresses, width in (
        ('qpos', actual[0], expected[0], model.jnt_qposadr, 7),
        ('qvel', actual[1], expected[1], model.jnt_dofadr, 6),
    ):
        assert value.dtype == target.dtype and value.shape == target.shape
        assert not np.shares_memory(value, args[name])
        changed = np.zeros(value.shape, bool)
        for joint in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
            if args.get('body_ids') is None or model.jnt_bodyid[joint] in args['body_ids']:
                start = addresses[joint]
                changed[expected[2], start:start + width] = True
        assert value[~changed].tobytes() == args[name][~changed].tobytes()
        diff = np.abs(value[changed].astype(float) - target[changed])
        ratio = diff / ((1 + np.abs(target[changed].astype(float))) * 16 * np.finfo(np.float32).eps)
        assert np.all(ratio <= 1)
    return actual


def _kernel_check(model, run, args):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    for value in args.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return _compare(model, args, run(reset.bind(model, **args)))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('count', 'rows', 'bodies'), [
    (1, None, None), (7, [], None), (7, None, []), (7, [6, 0, 6, 3], [6, 2, 6]),
    (7, [2, 5], [4]), (129, None, None), (129, [128, 0, 7, 127], [4, 2]),
])
def test_selection(model, run, count, rows, bodies):
    _kernel_check(model, run, dict(_sample(np.float32, count), env_ids=rows, body_ids=bodies))


@pytest.mark.simulator
@pytest.mark.compiled
def test_runtime_switch(model, run):
    args = _sample(np.float32)
    for rows, bodies in [([0, 2], [2, 6]), ([6, 1], [4]), ([2, 0], [6])]:
        args.update(env_ids=rows, body_ids=bodies, pivot=-args['pivot'], angular=args['linear'])
        pos, vel, _ = _kernel_check(model, run, args)
        args.update(qpos=pos, qvel=vel)


@pytest.mark.simulator
@pytest.mark.compiled
def test_inverse(model, run):
    args = _sample(np.float32)
    pos, vel, _ = _kernel_check(model, run, args)
    rotation = args['rotation'].copy()
    rotation[:, 1:] *= -1
    matrices = np.stack([_matrix(quat) for quat in rotation])
    inverse = {key: np.einsum('eij,ej->ei', -matrices, args[key]).astype(np.float32) for key in ('linear', 'angular')}
    inverse.update(qpos=pos, qvel=vel, rotation=rotation, translation=-args['translation'],
                   pivot=args['pivot'] + args['translation'])
    restored, speeds, _ = _kernel_check(model, run, inverse)
    _check(restored, args['qpos'], np.float32)
    _check(speeds, args['qvel'], np.float32)


@pytest.mark.simulator
@pytest.mark.compiled
def test_pivot_transport(model, run):
    args = _sample(np.float32, 1)
    args['qvel'].fill(0)
    args['qpos'][0, :7] = [3, 1, 0, 2, 0, 0, 0]
    args.update(rotation=np.array([0, 0, 0, -3], np.float32), translation=np.array([5, 0, 1], np.float32),
                pivot=np.array([1, 1, 0], np.float32), angular=np.array([1, 0, 2], np.float32), body_ids=[2])
    del args['linear']
    pos, vel, _ = _kernel_check(model, run, args)
    _check(pos[0, :7], np.array([4, 1, 1, 0, 0, 0, -1]), np.float32)
    _check(vel[0, :6], np.array([0, -4, 0, -1, 0, 2]), np.float32)


@pytest.mark.simulator
@pytest.mark.compiled
def test_ignored_invalid(model, run):
    args = _sample(np.float32)
    args['qpos'][0] = np.nan
    args['qpos'][:, 11:15] = 0
    args['qvel'][:, 7] = np.inf
    args['rotation'][0] = 0
    args['pivot'][0] = np.nan
    args['qvel'][:, 6] = -0.
    _kernel_check(model, run, dict(args, env_ids=[1, 4], body_ids=[2, 6]))


@pytest.mark.simulator
@pytest.mark.compiled
def test_shared_defaults(model, run):
    args = _sample(np.float32)
    _kernel_check(model, run, dict(qpos=args['qpos'], qvel=args['qvel'], rotation=args['rotation'][0],
                                   translation=args['translation'][0]))


@pytest.mark.simulator
@pytest.mark.compiled
def test_empty_ignores_bad_transform(model, run):
    args = _sample(np.float32)
    args['rotation'].fill(0)
    args['translation'].fill(np.nan)
    _kernel_check(model, run, dict(args, body_ids=[]))


@pytest.mark.simulator
@pytest.mark.compiled
def test_scale(model, run):
    args = _sample(np.float32)
    args['rotation'][:2] = [[2.**-140, 0, 0, 0], [0, 2.**126, 0, -2.**126]]
    args['qpos'][:, 3:7] *= 2.**110
    args['qpos'][:, 11:15] *= 2.**-115
    _kernel_check(model, run, args)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('key', 'column', 'bad'), [
    ('qpos', slice(22, 26), 0), ('qpos', 19, np.inf), ('qpos', 12, np.nan), ('qvel', 21, np.nan),
    ('rotation', slice(None), 0), ('rotation', 2, np.inf), ('translation', 1, np.nan),
    ('linear', 0, np.inf), ('angular', 2, np.nan), ('pivot', 1, -np.inf), ('overflow', 0, 0),
])
def test_atomic_failure(model, run, key, column, bad):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    count = 129 if key == 'overflow' or isinstance(column, slice) else 7
    args = _sample(np.float32, count)
    if key == 'overflow':
        args['rotation'][-1] = [1, 0, 0, 0]
        args['qpos'][-1, 19] = args['translation'][-1, 0] = np.finfo(np.float32).max
    else:
        args[key][-1, column] = bad
    snapshot = {name: value.tobytes() for name, value in args.items()}
    with pytest.raises(ValueError):
        reference(model, **args)
    result = run(reset.bind(model, **args))
    np.testing.assert_array_equal(result.bad_value, np.arange(count) == count - 1, strict=True)
    np.testing.assert_array_equal(result.committed, ~result.bad_value, strict=True)
    for name in ('qpos', 'qvel'):
        assert getattr(result, name)[-1].tobytes() == args[name][-1].tobytes()
    with pytest.raises(ValueError):
        reset.unpack(result)
    assert {name: value.tobytes() for name, value in args.items()} == snapshot


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('bodies', [[1], [0, 2], [4, 3], [6, 5]])
def test_non_free_root(model, run, bodies):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    args = dict(_sample(np.float32), body_ids=bodies, env_ids=[3, 1])
    with pytest.raises(ValueError):
        reference(model, **args)
    result = run(reset.bind(model, **args))
    assert result.bad_value.all() and not result.committed.any()
    assert result.qpos.tobytes() == args['qpos'].tobytes()
    assert result.qvel.tobytes() == args['qvel'].tobytes()
    with pytest.raises(ValueError):
        reset.unpack(result)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', LEVELS)
def test_fixed_only(level, tmp_path):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    fixed = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><worldbody><body/></worldbody></mujoco>'))
    args = dict(qpos=np.empty((7, 0), np.float32), qvel=np.empty((7, 0), np.float32),
                rotation=np.zeros(4, np.float32), translation=np.zeros(3, np.float32))
    data = reset.bind(fixed, **args)
    kernel = reset.build(fixed)
    if level == 'nki':
        result = kernel.simulate(data)
    else:
        first, _ = _compile(kernel, data, tmp_path)
        assert len(first) == 2 and all(not flag.any() for flag in first)
        result = data.replace(qpos=data.qpos.copy(), qvel=data.qvel.copy(),
                              committed=first[0].ravel()[:7].astype(bool), bad_value=first[1].ravel()[:7].astype(bool))
    _compare(fixed, args, result)


@pytest.mark.simulator
@pytest.mark.parametrize(('name', 'value', 'error'), [
    ('env_ids', [-1], IndexError), ('env_ids', [7], IndexError), ('body_ids', [7], IndexError),
    ('env_ids', [False, 1], ValueError), ('body_ids', [[2]], ValueError), ('env_ids', [1.5], ValueError),
])
def test_nki_id_validation(model, name, value, error):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    for function in (reference, reset.rigid_scene_reset):
        with pytest.raises(error):
            function(model, **_sample(np.float32), **{name: value})


@pytest.mark.simulator
def test_nki_many_batches(model):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    args = _sample(np.float32, 4096)
    _compare(model, args, reset.build(model, G=4).simulate(reset.bind(model, **args)))


@pytest.mark.simulator
@pytest.mark.parametrize('key', ['qpos', 'qvel', 'rotation', 'translation', 'linear', 'angular', 'pivot'])
def test_nki_layout(model, key):
    from neuron_sim.io.reset.rigid_scene_reset import kernel as reset

    args = _sample(np.float32)
    for invalid in (args[key][:, :-1], args[key].astype(np.float64)):
        with pytest.raises(ValueError):
            reset.rigid_scene_reset(model, **{**args, key: invalid})
