"""Independent point-mass reconstruction of randomized inertias, then the same batches through NKI and the
scheduled trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.io.randomization.randomize_inertia.reference import randomize_inertia
from neuron_sim.io.randomization.randomize_inertia.reference import randomize_inertia as numpy_ref
from tests.support.chip_probe import resources
from tests.support.fixtures import assert_fields


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def _tensor(points, weights, origin):
    displacement = points - origin
    axes = np.eye(3)
    speeds = np.cross(axes[:, None], displacement)
    return np.einsum('api,bpi,p->ab', speeds, speeds, weights)


def _case(dtype, count=7):
    rng = np.random.default_rng(771 + count)
    points = rng.integers(-8, 9, (4, 5, 3)) / 8
    weights = np.array([1, 1, 2, 3, 1]) / 8
    mass = np.array([0, 2, 0.5, 1], dtype=dtype)
    centers = weights @ points
    tensors = [_tensor(cloud, total * weights, center)
               for cloud, total, center in zip(points, mass, centers, strict=True)]
    frames, _ = np.linalg.qr(rng.normal(size=(count, 4, 3, 3)))
    frames[..., 2] *= np.linalg.det(frames)[..., None]
    args = dict(body_mass=mass, body_ipos=centers.astype(dtype), body_inertia=np.array(tensors, dtype=dtype),
                reference=rng.uniform(-1, 1, (4, 3)).astype(dtype), selected=rng.permutation(np.arange(count)) % 3 != 1,
                fixed=np.array([False, False, False, True]), rotation=frames.astype(dtype),
                mass_scale=rng.uniform(0.25, 3, (count, 4)).astype(dtype),
                shape_scale=rng.uniform(0.25, 2, (count, 4, 3)).astype(dtype),
                com_offset=rng.uniform(-1, 1, (count, 4, 3)).astype(dtype))
    return args, points, weights


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('mode', ['combined', 'mass', 'stretch', 'translate', 'rotate'])
def test_point_cloud(dtype, count, mode):
    args, points, weights = _case(dtype, count)
    for key, operation, identity in [('mass_scale', 'mass', 1), ('shape_scale', 'stretch', 1),
                                     ('rotation', 'rotate', np.eye(3)), ('com_offset', 'translate', 0)]:
        if mode not in ('combined', operation):
            args[key][:] = identity
    for array in args.values():
        array.flags.writeable = False
    result, bad = randomize_inertia(**args)
    assert bad.shape == (count,) and bad.dtype == bool and not bad.any()
    expected = {name: np.empty((count, *args[source].shape)) for name, source in
                [('body_mass', 'body_mass'), ('body_ipos', 'body_ipos'), ('body_inertia', 'body_inertia'),
                 ('reference_inertia', 'body_inertia')]}
    for row in range(count):
        for body, cloud in enumerate(points):
            total = float(args['body_mass'][body])
            if args['selected'][row] and total and not args['fixed'][body]:
                total *= float(args['mass_scale'][row, body])
                center = weights @ cloud
                local = (cloud - center) * args['shape_scale'][row, body]
                cloud = local @ args['rotation'][row, body].T + center + args['com_offset'][row, body]
            center = weights @ cloud
            expected['body_mass'][row, body] = total
            expected['body_ipos'][row, body] = center
            expected['body_inertia'][row, body] = _tensor(cloud, weights * total, center)
            expected['reference_inertia'][row, body] = _tensor(cloud, weights * total, args['reference'][body])
    np.testing.assert_array_equal(result['body_mass'], expected['body_mass'].astype(dtype))
    assert result['body_mass'].dtype == dtype
    assert_fields({'subtree_com': result['body_ipos']}, {'subtree_com': expected['body_ipos']}, 'com_pos', dtype=dtype)
    for name in ('body_inertia', 'reference_inertia'):
        tensor = result[name]
        assert_fields({'cinert': tensor}, {'cinert': expected[name]}, 'com_pos', dtype=dtype)
        np.testing.assert_array_equal(tensor, tensor.swapaxes(-1, -2))
        moments = np.linalg.eigvalsh(tensor)
        assert np.all(moments >= 0)
        assert np.all(moments[..., 2] <= moments[..., 0] + moments[..., 1])
    frozen = ~args['selected'][:, None] | args['fixed'] | (args['body_mass'] == 0)
    for name in ('body_mass', 'body_ipos', 'body_inertia'):
        np.testing.assert_array_equal(result[name][frozen], args[name][np.nonzero(frozen)[1]])


def test_replay_and_permutation(dtype):
    args, _, _ = _case(dtype)
    args['selected'][:] = True
    first, _ = randomize_inertia(**args)
    for field in first.values():
        field.flags.writeable = False
    args['selected'][[0, 3, 5]] = False
    args['mass_scale'] *= 2
    args['com_offset'] *= -1
    args['shape_scale'] *= 0.5
    second, bad = randomize_inertia(**args, current=first)
    assert not bad.any()
    order = [6, 3, 0, 5, 2, 1, 4]
    for name in ('selected', 'mass_scale', 'shape_scale', 'com_offset', 'rotation'):
        args[name] = args[name][order]
    repeated, bad = randomize_inertia(**args, current={key: value[order] for key, value in second.items()})
    assert not bad.any()
    for key, value in repeated.items():
        np.testing.assert_array_equal(value, second[key][order])
        np.testing.assert_array_equal(second[key][[0, 3, 5]], first[key][[0, 3, 5]])
    np.testing.assert_array_equal(second['body_mass'][[1, 2, 4, 6], 1:3], 2 * first['body_mass'][[1, 2, 4, 6], 1:3])


@pytest.mark.parametrize('field,invalid', [('mass_scale', -1), ('mass_scale', 0), ('mass_scale', np.inf),
                                           ('shape_scale', [1, 0, 2]), ('shape_scale', [1, -1, 1]),
                                           ('com_offset', np.nan), ('rotation', np.diag([1, 1, -1])),
                                           ('rotation', np.diag([1, 2, 1]))])
def test_atomic_rejection(dtype, field, invalid):
    args, _, _ = _case(dtype)
    args['selected'][:] = False
    args['selected'][[5, 2, 0]] = True
    current, _ = randomize_inertia(**args)
    args['mass_scale'] *= 3
    args['shape_scale'] *= 2
    args['com_offset'] *= -1
    args[field][[2, 3, 5], 2] = invalid
    args[field][:, [0, 3]] = np.nan
    args['shape_scale'][5, 1] = np.finfo(dtype).max
    with np.errstate(all='raise'):
        result, bad = randomize_inertia(**args, current=current)
    np.testing.assert_array_equal(bad, [False, False, True, False, False, True, False])
    for key, value in result.items():
        np.testing.assert_array_equal(value[1:], current[key][1:])
        np.testing.assert_array_equal(value[0, [0, 3]], current[key][0, [0, 3]])
        assert not np.shares_memory(value, current[key])
    assert result['body_mass'][0, 1] == args['mass_scale'][0, 1] * args['body_mass'][1]


def test_no_selection(dtype):
    args, _, _ = _case(dtype)
    args['selected'][:] = False
    args['rotation'][:] = np.nan
    result, bad = randomize_inertia(**args)
    assert not bad.any()
    for name in ('body_mass', 'body_ipos', 'body_inertia'):
        np.testing.assert_array_equal(result[name], np.broadcast_to(args[name], result[name].shape))


def test_point_and_line_mass(dtype):
    args, _, _ = _case(dtype, 1)
    args['body_inertia'][1] = 0
    args['body_inertia'][2] = np.diag([0, 0.5, 0.5])
    args['rotation'][0, 2] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    args['shape_scale'][0, 2] = [3, 2, 4]
    args['mass_scale'][0, 2] = 2
    result, bad = randomize_inertia(**args)
    assert not bad.any()
    np.testing.assert_array_equal(result['body_inertia'][0, 1], 0)
    np.testing.assert_array_equal(result['body_inertia'][0, 2], np.diag([9, 0, 9]))


def test_bad_first_reset(dtype):
    args, points, weights = _case(dtype, 1)
    args['rotation'][0, 1, 1, 0] = np.nan
    result, bad = randomize_inertia(**args)
    np.testing.assert_array_equal(bad, [True])
    for name in ('body_mass', 'body_ipos', 'body_inertia'):
        np.testing.assert_array_equal(result[name][0], args[name])
    expected = [_tensor(cloud, weights * mass, reference) for cloud, mass, reference in
                zip(points, args['body_mass'], args['reference'], strict=True)]
    assert_fields({'cinert': result['reference_inertia'][0]}, {'cinert': expected}, 'com_pos', dtype=dtype)


@pytest.mark.parametrize('tensor', [np.diag([1, 1, 3]), np.diag([-1, 1, 1]), np.triu(np.ones((3, 3)))])
def test_reference_invalid_baseline(dtype, tensor):
    args, _, _ = _case(dtype)
    args['body_inertia'][1] = tensor
    with pytest.raises(ValueError, match='unrealizable'):
        randomize_inertia(**args)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.randomization.randomize_inertia import kernel as randomize_inertia
    from tests.support.compiled import namespace

    program = randomize_inertia.build(nbody=4)
    assert program.reads[:3] == ('base_mass', 'base_ipos', 'base_inertia')
    assert program.reads[-4:] == tuple('current_' + name for name in program.writes[:-1])
    assert program.dtypes[8:11] == (np.int32,) * 3
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    program.compile()
    folder = tmp_path_factory.mktemp('inertia')
    work = folder / 'sg00'
    compiler = namespace()
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.output_names))]
    scheduled = None

    def launch(leaf, *ports):
        nonlocal scheduled
        assert (leaf.reads, leaf.shapes, leaf.dtypes) == (program.reads, program.shapes, program.dtypes)
        if scheduled is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, values = compiler['compile_trn2'](program.function, *ports, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert report['instructions']['DMA'] == program.instructions['DMA']
        else:
            for name, port in zip(program.reads, ports, strict=True):
                np.save(work / f'{name}.npy', port)
            for path in outputs:
                path.unlink()
            run = subprocess.run([driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true',
                                  '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                                  f'--act-root-json={tables}'], cwd=work, check=True, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert 'bir_sim_0 finished' in run.stdout, run.stdout
            values = tuple(np.load(path) for path in outputs)
        assert values[4].dtype == np.int32 and values[4].shape == (128, 1, 1, 1)
        assert np.isin(values[4], [0, 1]).all()
        return values

    return launch


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def check(request, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.io.randomization.randomize_inertia import kernel as randomize_inertia

    if request.param == 'level2':
        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', request.getfixturevalue('compiled'))

    def compare(args):
        for item in args.values():
            for array in item.values() if isinstance(item, dict) else (item,):
                array.flags.writeable = False
        with np.errstate(invalid='ignore', over='ignore', under='ignore'):
            actual, bad = randomize_inertia.randomize_inertia(**args)
            expected, rejected = numpy_ref(**args)
        np.testing.assert_array_equal(bad, rejected, strict=True)
        frozen = (~args['selected'] | bad)[:, None] | args['fixed'] | (args['body_mass'] == 0)
        assert actual.keys() == expected.keys()
        worst = (0., 0, 'none')
        for name, ref in expected.items():
            value = actual[name]
            assert value.dtype == ref.dtype == np.float32 and value.shape == ref.shape
            np.testing.assert_array_equal(value[frozen], ref[frozen], strict=True)
            finite = np.isfinite(ref)
            np.testing.assert_array_equal(np.isfinite(value), finite)
            np.testing.assert_array_equal(value[~finite], ref[~finite], strict=True)
            ratio = np.zeros(ref.shape, np.float64)
            target = ref[finite].astype(np.float64)
            ratio[finite] = np.abs(value[finite] - target) / (1 + np.abs(target))
            location = np.unravel_index(ratio.argmax(), ratio.shape)
            worst = max(worst, (float(ratio.max()), int(location[0]), name, tuple(map(int, location[1:]))))
            assert ratio.max() <= 16 * np.finfo(np.float32).eps, (name, location, ratio.max())
        return actual, bad

    return compare


@pytest.mark.simulator
def test_many_environments(check):
    args, _, _ = _case(np.float32, 2049)
    _, bad = check(args)
    assert not bad.any()


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('mode', ['full', 'fixed_noise', 'line'])
def test_transform(check, count, mode):
    args, _, _ = _case(np.float32, count)
    args['selected'][-1] = True
    if mode == 'fixed_noise':
        args['rotation'][:, 0] = np.inf
        args['mass_scale'][:, 3] = np.nan
        args['com_offset'][~args['selected']] = -np.inf
    if mode == 'line':
        args['body_inertia'][1] = 0
        args['body_inertia'][2] = np.diag([0, .5, .5])
        args['rotation'][:, 2] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        args['shape_scale'][:, 2] = [3, 2, 4]
        args['mass_scale'][:, 2] = 2
    result, bad = check(args)
    assert not bad.any()
    if mode == 'line':
        np.testing.assert_array_equal(result['body_inertia'][-1, 2], np.diag([9, 0, 9]))
        np.testing.assert_array_equal(result['body_inertia'][-1, 1], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('count', [7, 129])
def test_repeated_permuted_commit(check, count):
    args, _, _ = _case(np.float32, count)
    args['selected'][:] = True
    first, _ = check(args)
    order = np.random.default_rng(count).permutation(count)
    for name in ('rotation', 'shape_scale', 'mass_scale', 'com_offset'):
        args[name] = args[name][order]
    args['mass_scale'] *= .75
    args['com_offset'] *= -1
    args['selected'] = np.arange(count) % 3 != 0
    args['current'] = {name: value[order] for name, value in first.items()}
    args['current']['body_ipos'][0, 1] = [np.nan, np.inf, -np.inf]
    args['current']['reference_inertia'][:, 3] = -17
    args['current']['body_inertia'][1, 2] = np.nan
    args['shape_scale'][2, 2, 1] = 0
    second, bad = check(args)
    np.testing.assert_array_equal(np.flatnonzero(bad), [2])
    repeated, _ = check(dict(args, current=second))
    for name in second:
        np.testing.assert_array_equal(repeated[name], second[name], strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('field,invalid', [
    ('mass_scale', -1), ('mass_scale', 0), ('mass_scale', np.inf), ('mass_scale', np.nan),
    ('shape_scale', [1, -2, 1]), ('shape_scale', [1, 1, np.nan]), ('shape_scale', [1, 1e30, 1]),
    ('rotation', np.diag([-1, 1, 1])), ('rotation', np.diag([1, 1.001, 1])), ('rotation', np.nan),
    ('com_offset', [0, np.inf, 1]), ('com_offset', [0, 1, 1e30]),
])
def test_bad_row(check, field, invalid):
    args, _, _ = _case(np.float32, 129)
    args['selected'][[0, 127, 128]] = True
    args['selected'][1] = False
    args[field][[0, 1, 128], 2] = invalid
    _, bad = check(args)
    np.testing.assert_array_equal(np.flatnonzero(bad), [0, 128])


@pytest.mark.simulator
@pytest.mark.parametrize('tensor', [np.diag([1, 1, 3]), np.triu(np.ones((3, 3))),
                                    [[2, 1, 1], [1, 2, 1], [1, 1, 2]]])
def test_kernel_invalid_baseline(check, tensor):
    from neuron_sim.io.randomization.randomize_inertia import kernel as randomize_inertia

    args, _, _ = _case(np.float32)
    args['body_inertia'][1] = tensor
    with pytest.raises(ValueError, match='unrealizable'):
        numpy_ref(**args)
    with pytest.raises(ValueError, match='unrealizable'):
        randomize_inertia.randomize_inertia(**args)
