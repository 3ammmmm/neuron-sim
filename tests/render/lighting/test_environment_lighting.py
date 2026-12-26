"""Parity cases shared by the NKI and compiled simulators.

The compiled cases compile one trn2 program, then replay its scheduled BIR with fresh bindings.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import launcher
from neuron_sim.render.lighting.environment_light import environment_light
from tests.support import compiled
from tests.support.chip_probe import resources

LIMIT = 16 * np.finfo(np.float32).eps


def frame(nenv):
    rng = np.random.default_rng(141)
    shape = (nenv, 2, 8)
    row, col = np.indices((4, 8), dtype=np.float32)
    fine = np.stack((col / 7, row / 3, (col + 3 * row) / 16), axis=-1)
    medium = rng.integers(256, size=(2, 4, 3), dtype=np.uint8)
    coarse = np.array([[[.13, .81, .47]]], np.float32)
    rotation = np.tile(np.eye(3, dtype=np.float32), (nenv, 1, 1))
    rotation[1::3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    rotation[2::3] = [[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]]
    return dict(normal=rng.normal(size=(*shape, 3)).astype(np.float32),
                view=rng.normal(size=(*shape, 3)).astype(np.float32), valid=np.ones(shape, bool),
                base_rgb=rng.random((*shape, 3), dtype=np.float32),
                mat_specular=rng.random(shape, dtype=np.float32), roughness=rng.random(shape, dtype=np.float32),
                env_xmat=rotation, levels=[fine, medium, coarse])


def check(args, batches):
    from neuron_sim.render.lighting import environment_lighting as lighting

    expected = environment_light(**args)
    nenv = len(args['valid'])
    assert len(batches) == (nenv + 127) // 128
    values = []
    for name, parts, reference in zip(lighting.BINDING.writes, zip(*batches, strict=True), expected, strict=True):
        for part in parts:
            assert part.shape == (128, 1, 16, 1 if name == 'hit' else 3)
        result = np.concatenate(parts)[:nenv].reshape(reference.shape)
        values.append(result)
        if name == 'hit':
            np.testing.assert_array_equal(result, reference.astype(np.int32), strict=True)
            continue
        assert result.dtype == reference.dtype == np.float32
        np.testing.assert_array_equal(result[~expected[-1]].view(np.uint32), 0)
        np.testing.assert_array_equal(np.isfinite(result), np.isfinite(reference))
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite])
        error = np.zeros_like(reference, dtype=float)
        error[finite] = abs(result[finite].astype(float) - reference[finite])
        ratio = np.zeros_like(error)
        ratio[finite] = error[finite] / ((abs(reference[finite].astype(float)) + 1) * LIMIT)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[worst] <= 1, (name, worst, result[worst], reference[worst])
    return tuple(values)


def runner(spec, kernel, launch):
    from neuron_sim.render.lighting import environment_lighting as lighting

    def run(args):
        current, data = lighting.bind(**args)
        assert current == spec
        batches = [launch(*inputs) for inputs in kernel.batches(data)]
        return check(args, batches)

    return run


@pytest.fixture(scope='module')
def run():
    from neuron_sim.render.lighting import environment_lighting as lighting

    spec, _ = lighting.bind(**frame(1))
    kernel = lighting.build(spec)
    return runner(spec, kernel, kernel.simulate_batch)


class LightingCases:
    @pytest.mark.parametrize('nenv', [1, 7, 129])
    def test_multicamera(self, run, nenv):
        args = frame(nenv)
        args['valid'][::3, 0, 3] = False
        args['base_rgb'][:, 1, 2] = [2, -.25, .5]
        run(args)

    def test_axes_seam_and_poles(self, run):
        args = frame(1)
        args['env_xmat'] = args['env_xmat'][0]
        args['normal'][0, 0] = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0],
                                [-0., 0, 1], [0, 0, -1], [-1, .04, 0], [-1, -.04, 0]]
        args['normal'][0, 1, :4] = [[.003, .004, 1], [.003, -.004, -1], [2, 3, 4], [-4, 2, 1]]
        args['view'][:] = args['normal']
        diffuse, *_ = run(args)
        assert diffuse[0, 0, 6, 0] > .5 > diffuse[0, 0, 7, 0]
        np.testing.assert_array_equal(diffuse[0, 0, 4:6, 1], [0., 1.])

    def test_direction_scale(self, run):
        args = frame(7)
        exponents = np.array([-120, -80, -48, 0, 48, 80, 120])[:, None, None, None]
        args['normal'] = np.ldexp(args['normal'], exponents)
        args['view'] = np.ldexp(args['view'], -exponents)
        run(args)

    def test_invalid_and_black(self, run):
        args = frame(129)
        args['normal'][:, 0, 0] = 0
        args['view'][:, 0, 1] = 0
        args['normal'][:, 0, 2, 1] = np.nan
        args['view'][:, 0, 3, 2] = -np.inf
        args['base_rgb'][:, 0, 4, 0] = np.inf
        args['mat_specular'][:, 0, 5] = np.nan
        args['roughness'][:, 0, 6] = np.inf
        args['valid'][:, 0, 7] = False
        args['env_xmat'][[3, 127, 128], 1, 1] = np.nan
        *_, hit = run(args)
        np.testing.assert_array_equal(np.flatnonzero(~hit.any(axis=(1, 2))), [3, 127, 128])
        for image in args['levels']:
            image.fill(0)
        *colors, black_hit = run(args)
        np.testing.assert_array_equal(black_hit, hit)
        assert hit.any() and not np.any(colors)

    def test_lod(self, run):
        args = frame(129)
        args['roughness'][:, 0, :4] = [-2., .125, .875, 2.]
        args['roughness'][0, 1, :5] = [0., .5 - 2**-24, .5, .5 + 2**-24, 1.]
        lod = args['roughness'] * 2
        near = np.logical_or.reduce([abs(lod - edge) < LIMIT * (abs(edge) + 1) for edge in (0, 1, 2)])
        assert 0 < near.sum() <= .01 * near.size
        run(args)

    @pytest.mark.parametrize('field', ['normal', 'view', 'levels'])
    def test_rebind(self, run, field):
        args = frame(129)
        before_ref = environment_light(**args)
        before = run(args)
        if field == 'levels':
            args[field][0][:] = 1 - args[field][0]
        elif field == 'normal':
            args[field][128] = [3, -2, 1]
        else:
            args[field][128] *= -1
        after_ref = environment_light(**args)
        after = run(args)
        if field != 'levels':
            for old, new in zip(before, after, strict=True):
                np.testing.assert_array_equal(old[:128], new[:128])
        if field == 'view':
            np.testing.assert_array_equal(before[0], after[0])
        for index in ((1, 2) if field == 'view' else (0, 1, 2)):
            change = abs(after_ref[index][128] - before_ref[index][128])
            witness = np.unravel_index(change.argmax(), change.shape)
            assert change[witness] > .01
            assert abs(after[index][128][witness] - before[index][128][witness]) > .01


@pytest.mark.simulator
class TestNKI(LightingCases):
    pass


@pytest.mark.simulator
def test_single_level_public_interface():
    from neuron_sim.render.lighting import environment_lighting as lighting
    from tests.support import kernel_contract_checks as _testing

    args = frame(1)
    for name in ('normal', 'view', 'valid', 'base_rgb', 'mat_specular', 'roughness'):
        args[name] = args[name][:, 0, 0]
    args['levels'] = [args['levels'][1]]
    with _testing.simulator_only():
        actual = lighting.environment_light(**args)
    expected = environment_light(**args)
    np.testing.assert_array_equal(actual[-1], expected[-1], strict=True)
    for result, reference in zip(actual[:3], expected[:3], strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        assert np.all(abs(result.astype(float) - reference) <= LIMIT * (1 + abs(reference.astype(float))))


@pytest.mark.simulator
def test_launcher():
    from neuron_sim.render.lighting import environment_lighting as lighting
    from tests.support import kernel_contract_checks as _testing

    args = frame(129)
    spec, data = lighting.bind(**args)
    with _testing.simulator_only():
        result = launcher.run_segment(spec, data, lighting.BINDING.segment, device='sim')
    record = launcher.last_run()
    assert record['executed'] == 'simulator'
    assert record['instructions']['DMA'] == 24
    np.testing.assert_array_equal(result.hit, environment_light(**args)[-1], strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['longitude', 'reflection', 'tail'])
def test_detect_corruption(monkeypatch, fault):
    from neuron_sim.render.lighting import environment_lighting as lighting

    args = frame(129)
    spec, data = lighting.bind(**args)
    original = lighting._uv
    directions = []

    def faulty_uv(cx, direction, rotation, hit):
        directions.append(direction)
        if fault == 'reflection':
            direction = directions[0]
        across, down = original(cx, direction, rotation, hit)
        if fault == 'longitude':
            cx.issue('neg', across, across)
            cx.issue('offset', across, across, 1.)
        return across, down

    monkeypatch.setattr(lighting, '_uv', faulty_uv)
    kernel = lighting.build(spec)
    batches = [kernel.simulate_batch(*inputs) for inputs in kernel.batches(data)]
    if fault == 'tail':
        batches[1] = (*batches[0][:2], *batches[1][2:])
    with pytest.raises(AssertionError, match='specular' if fault == 'reflection' else 'diffuse'):
        check(args, batches)


@pytest.mark.compiled
class TestCompiled(LightingCases):
    @pytest.fixture(scope='module')
    def run(self, tmp_path_factory):
        from nki import _config

        from neuron_sim.runtime import conv as _conv
        from neuron_sim.render.lighting import environment_lighting as lighting

        folder = tmp_path_factory.mktemp('environment')
        compiler = compiled.namespace()
        initial = frame(7)
        spec, data = lighting.bind(**initial)
        kernel = lighting.build(spec)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
            neff, first = compiler['compile_trn2'](kernel.function, *next(kernel.batches(data)),
                                                   artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert compiler['instruction_counts'](folder)['GATHER'] >= 16
        check(initial, [first])
        work = folder / 'sg00'
        program, = work.glob('bir_debug.*after-hbm_usage*.json')
        package = Path(find_spec('neuronxcc').origin).parent
        driver = package / 'starfish/bin/walrus_driver'
        tables = package / 'pwp/pwp_bin_trainium/act_info.json'
        outputs = [work / f'value_output_{index}-birsim.npy' for index in range(4)]

        def replay(*inputs):
            for name, value in zip(kernel.reads, inputs, strict=True):
                np.save(work / f'{name}.npy', value)
            for path in outputs:
                path.unlink()
            subprocess.run([driver, '-i', program, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                           cwd=work, check=True)
            return tuple(np.load(path) for path in outputs)

        return runner(spec, kernel, replay)
