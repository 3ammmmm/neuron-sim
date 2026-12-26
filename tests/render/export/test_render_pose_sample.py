"""Replay the same pose sampler with new commits, clocks and slot assignments.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.render.export.render_pose_sample.reference import PoseFrame, render_pose_sample
from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def frame(dtype, time, ids, seed=0):
    ids = np.atleast_2d(np.asarray(ids, np.int32))
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (*ids.shape, 3)).astype(dtype)
    quat = rng.normal(size=(*ids.shape, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    pos[ids < 0] = np.nan
    quat[ids < 0] = np.nan
    return PoseFrame(time, ids, pos, quat.astype(dtype))


def unit(quat):
    result = quat.astype(np.float64)
    mujoco.mju_normalize4(result)
    return result


def rebuild(first, last, fraction):
    base = np.empty(9)
    mujoco.mju_quat2Mat(base, unit(first))
    delta = np.empty(3)
    mujoco.mju_subQuat(delta, unit(last), unit(first))
    angle = np.linalg.norm(delta)
    if not angle:
        return base.reshape(3, 3)
    axis = delta / angle
    skew = np.cross(np.eye(3), axis)
    turn = fraction * angle
    relative = np.eye(3) + np.sin(turn) * skew + (1 - np.cos(turn)) * (skew @ skew)
    return base.reshape(3, 3) @ relative


def compare(name, actual, reference, dtype):
    assert actual.dtype == dtype and actual.shape == reference.shape and actual.flags.c_contiguous
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(reference))
    ratio = np.max(np.abs(actual.astype(float) - reference) / bound, initial=0.)
    assert ratio <= 1


def check(current, previous, clock, reset=False, scale=(-1.5, .75, 2.)):
    shape = current.instance_id.shape
    dtype = current.xpos.dtype.type
    offset = np.arange(shape[1] * 3, dtype=dtype).reshape(-1, 3) / 16 - .25
    local = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype)
    sizes = np.broadcast_to(np.asarray(scale, dtype), (*shape, 3))
    world = np.zeros((*shape, 4, 4))
    normal = np.zeros((*shape, 3, 3))
    history = np.zeros(shape, bool)
    valid = np.zeros(shape, bool)
    begin, end, query, cleared = [np.broadcast_to(value, shape[:1])
                                  for value in (previous.time, current.time, clock, reset)]
    for env, slot in np.ndindex(shape):
        index = env, slot
        identity = current.instance_id[index]
        if identity == -1:
            continue
        last = current.xquat[index]
        first = last
        fraction = 1.
        position = current.xpos[index].astype(float)
        if not cleared[env] and end[env] > begin[env]:
            for source, old_id in enumerate(previous.instance_id[env]):
                if old_id == identity:
                    history[index] = True
                    fraction = min(1., max(0., (query[env] - begin[env]) / (end[env] - begin[env])))
                    first = previous.xquat[env, source]
                    origin = previous.xpos[env, source].astype(float)
                    position = origin + fraction * (position - origin)
                    break
        body = np.eye(4)
        body[:3, :3] = rebuild(first, last, fraction)
        body[:3, 3] = position
        mesh = np.eye(4)
        mesh[:3, :3] = local
        mesh[:3, 3] = offset[slot]
        world[index] = body @ mesh @ np.diag([*sizes[index], 1.])
        if all(sizes[index]):
            valid[index] = True
            normal[index] = np.linalg.inv(world[index][:3, :3]).T

    result = render_pose_sample(current, previous, clock, offset, local, sizes, reset)
    for actual, expected in ((result.valid, valid), (result.history_valid, history),
                             (result.instance_id, current.instance_id)):
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(result.world[current.instance_id < 0], 0)
    np.testing.assert_array_equal(result.normal[~valid], 0)
    compare('world', result.world, world, dtype)
    compare('normal', result.normal, normal, dtype)
    return result


@pytest.mark.parametrize('clock', [1., 2.125, 2.19, 2.5, 2.875, 9.])
def test_display_clock(dtype, clock):
    previous = frame(dtype, 2.125, [5, 9])
    current = frame(dtype, 2.875, [5, 9], 1)
    previous.xquat[:] = [1, 0, 0, 0]
    current.xquat[:] = [0, 0, 1, 0]
    result = check(current, previous, clock)
    if clock <= previous.time or clock >= current.time:
        endpoint = previous if clock <= previous.time else current
        expected = check(endpoint, endpoint, clock)
        np.testing.assert_array_equal(result.world, expected.world)
        np.testing.assert_array_equal(result.normal, expected.normal)


@pytest.mark.parametrize('angle', [0., 1e-6, 2.7, 3.8])
def test_short_arc(dtype, angle):
    previous = frame(dtype, 0., [7])
    current = frame(dtype, 5., [7], 1)
    previous.xquat[:] = [1, 0, 0, 0]
    current.xquat[:] = [-np.cos(angle / 2), 0, 0, -np.sin(angle / 2)]
    result = check(current, previous, 1.25)
    flipped = check(current._replace(xquat=-current.xquat), previous, 1.25)
    np.testing.assert_array_equal(result.world, flipped.world)
    np.testing.assert_array_equal(result.normal, flipped.normal)


def test_half_turn_sign(dtype):
    previous = frame(dtype, 0., [1, 2, 3, 4])
    current = frame(dtype, 2., [1, 2, 3, 4])
    previous.xquat[:] = np.array([1, 1, -1, -1])[:, None] * [1, 0, 0, 0]
    current.xquat[:] = np.array([1, -1, 1, -1])[:, None] * [0, 0, 0, 1]
    result = render_pose_sample(current, previous, 1., np.zeros(3), np.eye(3), np.ones(3))
    turns = np.tile([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], (1, 4, 1, 1))
    compare('normal', result.normal, turns, dtype)


def test_reorder_birth_removal(dtype):
    previous = frame(dtype, 1., [0, 11, -1, 38, 9])
    current = frame(dtype, 4., [38, -1, 0, 6], 2)
    result = check(current, previous, 1.75)
    held = check(current, previous, 1.75, reset=True)
    np.testing.assert_array_equal(result.world[:, 3], held.world[:, 3])
    np.testing.assert_array_equal(result.normal[:, 3], held.normal[:, 3])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_commits(dtype, nenv):
    rng = np.random.default_rng(65)
    start = 1e9 + rng.uniform(0, 10, nenv)
    stop = start + rng.uniform(.001, .1, nenv)
    clock = start + (stop - start) * rng.uniform(-.2, 1.2, nenv)
    previous = frame(dtype, start, [rng.permutation([100, 8, 1, 0]) for _ in start])
    current = frame(dtype, stop, [rng.permutation([0, 8, 2, 100]) for _ in start], 3)
    check(current, previous, clock, np.arange(nenv) % 5 == 3)


@pytest.mark.parametrize(('time', 'reset'), [(1., True), (0., False), (-1., False)])
def test_discontinuity(dtype, time, reset):
    previous = frame(dtype, 0., [4, 9])
    current = frame(dtype, time, [4, 9], 7)
    result = check(current, previous, .25, reset)
    expected = check(current, frame(dtype, -3., []), .25)
    for actual, fixed in zip(result, expected, strict=True):
        np.testing.assert_array_equal(actual, fixed)


def test_empty_current(dtype):
    check(frame(dtype, 1., []), frame(dtype, 0., [8, 9]), .7)


def test_collapsed_scale(dtype):
    check(frame(dtype, 1., [9, 8]), frame(dtype, 0., [8, 9]), .25, scale=[[0, 1, 2], [2, -1, .5]])


def test_camera_reuse(dtype):
    previous = frame(dtype, 0., [2, 1])
    current = frame(dtype, 2., [1, 2], 3)
    previous.xpos[:] = [[1, 0, 0], [-1, 0, 0]]
    current.xpos[:] = 0
    result = render_pose_sample(current, previous, .5, np.zeros(3), np.eye(3), np.ones(3))
    cameras = np.tile(np.eye(4, dtype=dtype), (1, 3, 1, 1))
    cameras[0, :, 0, 3] = [0, 1, -1]
    packed = render_visibility(result.world, np.zeros(6), cameras, result.instance_id, 1, 1, result.valid)
    np.testing.assert_array_equal(packed.instance_id, [[[1, 2], [1, -1], [2, -1]]])
    np.testing.assert_array_equal(packed.transform[0, :, 0, :3, 3], [[-.75, 0, 0], [-.75, 0, 0], [.75, 0, 0]])
    np.testing.assert_array_equal(packed.transform[0, 1:, 0], result.world[0])


@pytest.mark.parametrize('duplicate_current', [False, True])
def test_ambiguous_identity(dtype, duplicate_current):
    frames = [frame(dtype, 1., [3, 3]), frame(dtype, 0., [3, 1])]
    if not duplicate_current:
        frames.reverse()
    with pytest.raises(ValueError, match='duplicate'):
        render_pose_sample(*frames, .5, np.zeros(3), np.eye(3), np.ones(3))


def scene(nenv, seed=165):
    rng = np.random.default_rng(seed)
    start = 1e9 + rng.uniform(0, 8, nenv)
    stop = start + rng.uniform(.001, .1, nenv)
    clock = start + (stop - start) * rng.uniform(-.2, 1.2, nenv)

    def frame(time, ids):
        rows = np.stack([rng.permutation(ids) for _ in range(nenv)])
        pos = rng.uniform(-2., 2., (*rows.shape, 3)).astype(np.float32)
        quat = rng.normal(size=(*rows.shape, 4)).astype(np.float32)
        return PoseFrame(time, rows, pos, quat)

    current = frame(stop, [0, 17, 2**24 + 1, 2**40 + 17])
    previous = frame(start, [17, 0, 2**24, 2**40 + 17, 91])
    offset = rng.uniform(-.5, .5, (nenv, 4, 3)).astype(np.float32)
    local = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], np.float32)
    scale = rng.uniform(.75, 2., (nenv, 4, 3)).astype(np.float32)
    scale[..., 1] *= -1
    return dict(current=current, previous=previous, display_time=clock, local_pos=offset, local_mat=local,
                scale=scale, reset=np.arange(nenv) % 5 == 3)


def kernel_compare(actual, reference):
    for name, got, expected in zip(reference._fields, actual, reference, strict=True):
        assert got.shape == expected.shape and got.dtype == expected.dtype, name
        if expected.dtype != np.float32:
            np.testing.assert_array_equal(got, expected, err_msg=name)
            continue
        target = expected.astype(np.float64)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(target))
        ratio = np.max(np.abs(got - target) / bound, initial=0.)
        assert ratio <= 1, name
    np.testing.assert_array_equal(actual.world[reference.instance_id == -1], 0)
    np.testing.assert_array_equal(actual.normal[~reference.valid], 0)
    np.testing.assert_array_equal(actual.world[..., 3, :], reference.world[..., 3, :])


def unpack(args, batches):
    from neuron_sim.render.export.render_pose_sample import kernel as sampler
    ids = args['current'].instance_id
    values = []
    for parts, tail, dtype in zip(zip(*batches, strict=True), ((4, 4), (3, 3), (2,), (), ()),
                                 (np.float32, np.float32, np.int32, np.int32, np.int32), strict=True):
        for part in parts:
            assert part.shape == (128, 1, 4, int(np.prod(tail))) and part.dtype == dtype
        value = np.concatenate(parts)
        np.testing.assert_array_equal(value[len(ids):], np.broadcast_to(value[0], value[len(ids):].shape))
        values.append(value[:len(ids)].reshape(*ids.shape, *tail))
    world, normal, words, valid, history = values
    for mask in (valid, history):
        assert ((mask == 0) | (mask == 1)).all()
    return sampler.PoseSample(world, normal, words.view(np.int64)[..., 0], valid.astype(bool), history.astype(bool))


def compiled(kernel, initial, folder):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_pose_sample import kernel as sampler
    compiler = compiled_support.namespace()
    _, data = sampler.bind(**initial)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                               artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= kernel.sbuf_peak <= _conv.CAPACITY
    assert report['instructions']['DMA'] == kernel.instructions['DMA']
    kernel_compare(unpack(initial, [first]), render_pose_sample(**initial))
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(kernel.writes))]

    def replay(*inputs):
        for name, value in zip(kernel.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for output in outputs:
            output.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(output) for output in outputs)

    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.render.export.render_pose_sample import kernel as sampler
    from tests.support import kernel_contract_checks as _testing
    initial = scene(7, 65)
    spec, _ = sampler.bind(**initial)
    kernel = sampler.build(spec)
    simulate = request.param == 'nki'
    launch = kernel.simulate_batch if simulate else compiled(kernel, initial, tmp_path_factory.mktemp('pose'))

    def check(args):
        reference = render_pose_sample(**args)
        layout, data = sampler.bind(**args)
        assert layout == spec
        if simulate:
            with _testing.simulator_only():
                batches = [launch(*batch) for batch in kernel.batches(data)]
        else:
            batches = [launch(*batch) for batch in kernel.batches(data)]
        actual = unpack(args, batches)
        kernel_compare(actual, reference)
        return actual

    return check


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_mixed_commits(run, nenv):
    run(scene(nenv))


def test_display_clamp(run):
    args = scene(1)
    args['current'].instance_id[:] = [17, 0, 91, 2**24]
    previous, current = args['previous'].time, args['current'].time
    before, start, inside, stop, after = [run(dict(args, display_time=time)) for time in
                                          (previous - 1, previous, previous + .23 * (current - previous),
                                           current, current + 1)]
    assert start.history_valid.all() and stop.history_valid.all()
    assert not np.array_equal(start.world, inside.world) and not np.array_equal(inside.world, stop.world)
    for clamped, endpoint in ((before, start), (after, stop)):
        for got, expected in zip(clamped, endpoint, strict=True):
            np.testing.assert_array_equal(got, expected)


def test_kernel_short_arc(run):
    args = scene(1)
    old, new = args['previous'], args['current']
    new.instance_id[:] = old.instance_id[:, :4]
    old.xquat[:] = [1, 0, 0, 0]
    angle = np.array([0., 1e-6, 2.7, 3.8]) / 2
    new.xquat[:] = np.stack((np.cos(angle), np.sin(angle), np.zeros(4), np.zeros(4)), axis=-1)
    args.update(previous=old._replace(time=0.), current=new._replace(time=4.), display_time=1.)
    result = run(args)
    new.xquat[:] *= -1
    flipped = run(args)
    np.testing.assert_array_equal(result.world, flipped.world)
    np.testing.assert_array_equal(result.normal, flipped.normal)


def test_half_turn(run):
    args = scene(1)
    old, new = args['previous'], args['current']
    new.instance_id[:] = old.instance_id[:, :4]
    old.xquat[:, :4] = np.array([1, -1, 1, -1])[:, None] * [1, 0, 0, 0]
    new.xquat[:] = np.array([1, 1, -1, -1])[:, None] * [0, -1, 1, 0]
    args.update(previous=old._replace(time=0.), current=new._replace(time=2.), display_time=1.,
                scale=1., local_mat=np.eye(3))
    result = run(args)
    np.testing.assert_array_equal(result.normal, np.broadcast_to(result.normal[:, :1], result.normal.shape))


def test_reset_and_nonincreasing(run):
    args = scene(7)
    new, old = args['current'], args['previous']
    args.update(current=new._replace(time=[0, 1, 2, 3, 4, 5, 6]), previous=old._replace(time=1.),
                display_time=1.5, reset=[False, False, True, False, True, False, False])
    mixed = run(args)
    held = run(dict(args, reset=True))
    assert not held.history_valid.any()
    for name in ('world', 'normal'):
        fixed = ~mixed.history_valid
        np.testing.assert_array_equal(getattr(mixed, name)[fixed], getattr(held, name)[fixed])


def test_lifecycle_and_scale(run):
    args = scene(7)
    old, new = args['previous'], args['current']
    old.instance_id[:] = [17, 0, -1, 2**24, 2**40 + 17]
    new.instance_id[:] = [2**40 + 17, -1, 17, 2**24 + 1]
    old.xpos[:, 2] = old.xquat[:, 2] = np.nan
    new.xpos[:, 1] = new.xquat[:, 1] = np.nan
    args['scale'][:, 0, 2] = 0
    args.update(display_time=old.time, reset=False)
    result = run(args)
    assert result.history_valid[:, 0].all() and not result.valid[:, 0].any()
    assert result.valid[:, 3].all() and not result.history_valid[:, 3].any()
    np.testing.assert_array_equal(result.world[:, 0, :3, 2], 0)


def test_rebind_history(run):
    args = scene(7)
    old, new = args['previous'], args['current']
    args.update(display_time=old.time + .35 * (new.time - old.time), reset=False)
    initial = run(args)
    old.instance_id[:] = np.roll(old.instance_id, 1, axis=1)
    changed = run(args)
    matched = initial.history_valid
    np.testing.assert_array_equal(changed.history_valid, matched)
    np.testing.assert_array_equal(initial.world[~matched], changed.world[~matched])
    assert np.all(np.any(initial.world[matched] != changed.world[matched], axis=(1, 2)))


@pytest.mark.simulator
def test_nki_empty_history():
    from neuron_sim.render.export.render_pose_sample import kernel as sampler
    from tests.support import kernel_contract_checks as _testing
    args = scene(7)
    old = args['previous']
    args['previous'] = PoseFrame(old.time, old.instance_id[:, :0], old.xpos[:, :0], old.xquat[:, :0])
    with _testing.simulator_only():
        actual = sampler.render_pose_sample(**args)
    kernel_compare(actual, render_pose_sample(**args))
