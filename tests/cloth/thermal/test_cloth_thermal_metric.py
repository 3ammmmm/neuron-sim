"""Closed forms and independent side-length energies for thermal membranes.

Full-write checks for the thermal cloth simulator and shared compiler fixtures.
Compile for trn2 and replay scheduled BIR with new physical batches.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.thermal.cloth_thermal_metric.reference import cloth_thermal_metric
from neuron_sim.cloth.thermal.cloth_thermal_metric.reference import cloth_thermal_metric as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

FACE = np.array([[0, 1, 2]])
UV = np.array([[0, 0], [2, 0], [0, 1]])
MATERIAL = (20, -1/64, 1/128, 3, 2, 1)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _close(actual, expected, *, difference=False, terms=None):
    expected = np.asarray(expected, dtype=np.float64)
    tolerance = 16 * np.finfo(np.float32).eps
    if actual.dtype == np.float64:
        tolerance = 32 * np.finfo(np.float64).eps ** (2/3 if difference else 1)
    scale = np.abs(expected) if terms is None else terms
    ratio = np.abs(actual.astype(np.float64) - expected) / (tolerance * (1 + scale))
    assert np.max(ratio) <= 1, ratio


@pytest.mark.parametrize('delta', [-8, 0, 8, 16])
def test_free_expansion(dtype, delta):
    warp, weft = 1 - delta/64, 1 + delta/128
    position = np.array([[[1, 2, 3], [1, 2, 3 - 2*warp], [1 + weft, 2, 3]]], dtype=dtype)
    result = cloth_thermal_metric(UV.astype(dtype), position, FACE, np.full((1, 3), 20 + delta, dtype), *MATERIAL)
    assert result.valid.all()
    np.testing.assert_array_equal(result.stretch, [[[warp, weft]]])
    np.testing.assert_array_equal(result.reference_metric, [[np.diag([(2*warp)**2, weft**2])]])
    for field in result[3:-1]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('angle', [0, np.pi/2, 0.61])
def test_fixed_edge_rotated_material(dtype, angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    reference = (UV @ rotation).astype(dtype)
    position = np.pad(UV, ((0, 0), (0, 1)))[None].astype(dtype)
    result = cloth_thermal_metric(reference, position, FACE, np.array([[22, 28, 34]], dtype), *MATERIAL,
                                  fixed=[True, True, False])
    stretch = np.array([7/8, 17/16])
    mapping = np.linalg.solve(reference[1:].astype(float), UV[1:])
    strain = (mapping @ mapping.T - np.diag(stretch**2)) / 2
    stress = strain * [[3, 2], [2, 2]]
    area = abs(np.linalg.det(reference[1:].astype(float))) / 2
    traction = area * mapping.T @ stress @ mapping
    forces = np.zeros((1, 3, 3))
    forces[0, 1:, :2] = -traction / [[2], [1]]
    forces[0, 0] = -forces[0, 1:].sum(axis=0)
    _close(result.strain, strain)
    _close(result.stress, stress)
    _close(result.node_force, forces)
    _close(result.reaction[:, :2], -forces[:, :2])
    np.testing.assert_array_equal(result.reaction[:, 2], 0)
    np.testing.assert_array_equal(result.reaction[:, :2], -result.node_force[:, :2])


def _side_energy(uv, points, stretch, stiffness):
    du, dv = (np.roll(uv, -1, axis=0) - uv).T
    system = np.column_stack((du**2, dv**2, du*dv))
    sides = np.roll(points, -1, axis=-2) - points
    rest_squared = stretch**2 @ system[:, :2].T
    change = np.sum(sides**2, axis=-1) - rest_squared
    modes = np.linalg.solve(system, change[..., None])[..., 0] / 2
    area = abs(du[0]*dv[1] - du[1]*dv[0]) / 2
    return area * np.sum(stiffness * modes**2, axis=-1) / 2, modes


@pytest.mark.parametrize('count', [1, 7, 129])
def test_gradient_shared_nodes(dtype, count):
    rng = np.random.default_rng(618)
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    uv = np.array([[0, 0], [1.1, .2], [-.1, .9], [1, 1.2], [2, 2]], dtype=dtype)
    position = (np.pad(uv, ((0, 0), (0, 1))) + rng.normal(0, .08, (count, 5, 3))).astype(dtype)
    temperature = rng.uniform(7, 39, (count, 5)).astype(dtype)
    fixed = rng.random((count, 5)) < .5
    fixed[:, 1] = True
    params = np.array([[20, 23], [-.006, .004], [.002, -.009], [1.3, .7], [.9, 1.5], [.6, .4]], dtype)
    result = cloth_thermal_metric(uv[faces], position, faces, temperature, *params, fixed=fixed)
    assert result.valid.dtype == np.bool_ and result.valid.all()
    assert result.valid.shape == (count, 2)
    assert all(field.dtype == dtype for field in result[:-1])
    expected = np.zeros(position.shape)
    terms = np.zeros_like(expected)
    step = np.cbrt(np.finfo(float).eps)
    offsets = step * np.eye(9).reshape(9, 1, 3, 3)
    for index, nodes in enumerate(faces):
        base = uv[nodes].astype(float)
        points = position[:, nodes].astype(float)
        material = params[:, index].astype(float)
        mean = temperature[:, nodes].astype(float).sum(axis=1) / 3
        stretch = 1 + np.outer(mean - material[0], material[1:3])
        hot = base * stretch[:, None, :]
        first, second = hot[:, 1] - hot[:, 0], hot[:, 2] - hot[:, 0]
        metric = np.array([[(left*right).sum(axis=1) for left in (first, second)]
                           for right in (first, second)]).transpose(2, 0, 1)
        energy, modes = _side_energy(base, points, stretch, material[3:])
        stress = modes * material[3:]
        _close(result.face_temperature[:, index], mean)
        _close(result.stretch[:, index], stretch)
        _close(result.reference_metric[:, index], metric)
        _close(result.energy[:, index], energy)
        _close(result.strain[:, index].reshape(count, 4), modes[:, [0, 2, 2, 1]] * [1, .5, .5, 1])
        _close(result.stress[:, index].reshape(count, 4), stress[:, [0, 2, 2, 1]])
        minus, _ = _side_energy(base, points - offsets, stretch, material[3:])
        plus, _ = _side_energy(base, points + offsets, stretch, material[3:])
        force = ((minus - plus) / (2*step)).T.reshape(points.shape)
        _close(result.face_force[:, index], force, difference=True)
        expected[:, nodes] += force
        terms[:, nodes] += np.abs(force)
    _close(result.node_force, expected, difference=True, terms=terms)
    _close(result.reaction[fixed], -expected[fixed], difference=True, terms=terms[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    np.testing.assert_array_equal(result.node_force[:, 4], 0)
    _close(result.node_force.sum(axis=1), 0)
    _close(np.cross(position, result.node_force).sum(axis=1), 0)


def test_cooling_restores_baseline(dtype):
    reference = UV.astype(dtype)
    position = np.pad(reference, ((0, 0), (0, 1)))[None]
    for temperature in (28, 28, 36, 20, 12, 20):
        result = cloth_thermal_metric(reference, position, FACE, np.full((1, 3), temperature, dtype), *MATERIAL)
        warp, weft = 1 - (temperature - 20)/64, 1 + (temperature - 20)/128
        np.testing.assert_array_equal(reference, UV)
        np.testing.assert_array_equal(result.reference_metric, [[np.diag([4*warp**2, weft**2])]])
        np.testing.assert_array_equal(result.node_force[0, 1], [3*(warp**2 - 1)/4, 0, 0])
        np.testing.assert_array_equal(result.node_force[0, 2], [0, weft**2 - 1, 0])


def test_degenerate_and_collapsed(dtype):
    reference = np.array([UV, [[0, 0], [1, 1], [2, 2]], UV[[0, 0, 2]]], dtype)
    with np.errstate(all='raise'):
        result = cloth_thermal_metric(reference, np.zeros((1, 3, 3), dtype), np.tile(FACE, (3, 1)),
                                      np.full((1, 3), 28, dtype), *MATERIAL, fixed=True)
    np.testing.assert_array_equal(result.valid, [[True, False, False]])
    for field in result[:7]:
        np.testing.assert_array_equal(field[:, 1:], 0)
    np.testing.assert_array_equal(result.strain[0, 0], np.diag([-(7/8)**2/2, -(17/16)**2/2]))
    np.testing.assert_array_equal(result.node_force, 0)
    np.testing.assert_array_equal(result.reaction, 0)


@pytest.mark.parametrize('temperature', [84, 100])
def test_nonpositive_stretch(dtype, temperature):
    with pytest.raises(ValueError, match='positive thermal stretches'):
        cloth_thermal_metric(UV.astype(dtype), np.zeros((1, 3, 3), dtype), FACE,
                             np.full((1, 3), temperature, dtype), *MATERIAL)


FACES = np.array([[0, 1, 2], [1, 2, 3]])
CASES = ('shared', 'rotated', 'collapsed', 'degenerate', 'fixed', 'free')


def scene(kind, count):
    rng = np.random.default_rng(618)
    uv = np.array([[0, 0], [1.1, .2], [-.1, .9], [1, 1.2], [2, 2]], np.float32)
    position = (np.pad(uv, ((0, 0), (0, 1))) + rng.normal(0, .08, (count, 5, 3))).astype('f')
    temperature = rng.uniform(7, 39, (count, 5)).astype('f')
    fixed = rng.random((count, 5)) < .5
    fixed[:, 1] = True
    params = np.array([[20, 23], [-.006, .004], [.002, -.009], [1.3, .7], [.9, 1.5], [.6, .4]], 'f')
    if kind == 'rotated':
        uv = uv[FACES]
        uv[1] = uv[1] @ np.array([[.8, -.6], [.6, .8]])
        params = list(params)
        params[3] = rng.uniform(.5, 1.5, (count, 1)).astype('f')
    elif kind == 'collapsed':
        position[:, :3] = position[:, :1]
    elif kind == 'degenerate':
        uv = uv[FACES]
        uv[0] = [[0, 0], [1, 1], [2, 2]]
        params[:, 0] = np.nan
    elif kind in ('fixed', 'free'):
        uv = np.array([[0, 0], [2, 0], [0, 1], [2, 1], [3, 2]], 'f')
        position[:, :, :2] = uv
        position[:, :, 2] = 0
        params = MATERIAL
        temperature.fill(28)
        fixed = np.array([True, True, False, False, False])
        if kind == 'free':
            position[:, :, :2] *= [7/8, 17/16]
            fixed = False
    return uv, position, FACES, temperature, *params, fixed


def check(actual, args):
    expected = numpy_ref(*args)
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    terms = np.zeros_like(expected.node_force, dtype=float)
    np.add.at(terms, (slice(None), args[2]), np.abs(expected.face_force))
    worst = (0., '', 0)
    for name, result, target in zip(expected._fields[:-1], actual[:-1], expected[:-1], strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        scale = terms if name in ('node_force', 'reaction') else np.abs(target.astype(float))
        ratio = np.abs(result.astype(float) - target) / (16 * np.finfo('f').eps * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, ratio[index], result[index], target[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        if name not in ('node_force', 'reaction'):
            np.testing.assert_array_equal(result[~expected.valid], 0)
    fixed = np.broadcast_to(args[-1], args[3].shape)
    np.testing.assert_array_equal(actual.reaction[~fixed], 0)
    np.testing.assert_array_equal(actual.reaction[fixed], -actual.node_force[fixed])
    unused = np.setdiff1d(np.arange(args[1].shape[1]), args[2])
    np.testing.assert_array_equal(actual.node_force[:, unused], 0)
    return worst


def verify_case(kind, result, args):
    check(result, args)
    if kind == 'free':
        for field in result[3:-1]:
            np.testing.assert_array_equal(field, 0)
    elif kind == 'fixed':
        np.testing.assert_array_equal(result.stretch[0, 0], [7/8, 17/16])
        np.testing.assert_array_equal(result.reference_metric[0, 0], np.diag([(7/4)**2, (17/16)**2]))
        assert np.any(result.reaction[:, :2])


@pytest.mark.simulator
@pytest.mark.parametrize('kind', CASES)
@pytest.mark.parametrize('count', [1, 7, 129])
def test_simulation(kind, count):
    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel
    from tests.support.kernel_contract_checks import simulator_only

    args = scene(kind, count)
    original = [np.copy(value) for value in args]
    with simulator_only():
        result = kernel.cloth_thermal_metric(*args)
    verify_case(kind, result, args)
    for before, after in zip(original, args, strict=True):
        np.testing.assert_array_equal(before, after)


def cycle(program, launch):
    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel

    args = scene('shared', 7)
    for field in args[0], *args[4:-1]:
        field.setflags(write=False)
    data = kernel.prepare(*args)
    data.material.setflags(write=False)
    initial = None
    for temp, height in ((20, 0), (35, 0), (35, .25), (20, 0)):
        args[3].fill(temp)
        args[1][:, 1, 2] = height
        result = kernel.unpack(launch(*next(program.batches(data))), data.nenv)
        check(result, args)
        if initial is None:
            initial = result
        elif temp == 20:
            for before, after in zip(initial, result, strict=True):
                np.testing.assert_array_equal(before, after)
        else:
            assert np.any(result.reference_metric != initial.reference_metric)


@pytest.mark.simulator
def test_cycle():
    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel

    program = kernel.build(faces=FACES, vertices=5)
    cycle(program, program.simulate_batch)


@pytest.mark.simulator
def test_reordered_faces_and_wide_batch():
    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel
    from tests.support.kernel_contract_checks import simulator_only

    uv, position, _, temperature, *_, fixed = scene('shared', 257)
    faces = np.array([[3, 2, 1], [2, 2, 0], [2, 1, 0], [1, 2, 3]])
    args = uv, position, faces, temperature, *MATERIAL, fixed
    with simulator_only():
        result = kernel.cloth_thermal_metric(*args, G=2)
    check(result, args)
    np.testing.assert_array_equal(result.valid[0], [True, False, True, True])


@pytest.mark.simulator
@pytest.mark.parametrize('delta', [-8, 0, 8, 16])
def test_one_face(delta):
    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel
    from tests.support.kernel_contract_checks import simulator_only

    position = np.pad(UV, ((0, 0), (0, 1)))[None].astype('f')
    args = UV.astype('f'), position, FACE, np.full((1, 3), 20 + delta, 'f'), *MATERIAL, True
    with simulator_only():
        actual = kernel.cloth_thermal_metric(*args)
    for field, target in zip(actual, numpy_ref(*args), strict=True):
        np.testing.assert_array_equal(field, target, strict=True)


@pytest.mark.simulator
def test_invalid_inputs():
    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel

    args = scene('shared', 1)
    with pytest.raises(TypeError, match='float32'):
        kernel.cloth_thermal_metric(args[0].astype(float), *args[1:])
    with pytest.raises(ValueError, match='nonnegative'):
        kernel.cloth_thermal_metric(*args[:7], -1, *args[8:])
    args[3].fill(300)
    with pytest.raises(ValueError, match='positive'):
        kernel.cloth_thermal_metric(*args)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel
    from neuron_sim.runtime.conv import CAPACITY

    program = kernel.build(faces=FACES, vertices=5)
    args = scene('shared', 7)
    inputs = next(program.batches(kernel.prepare(*args)))
    folder = tmp_path_factory.mktemp('thermal')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= program.sbuf_peak <= CAPACITY
    assert report['instructions']['DMA'] == len(program.reads) + len(program.writes)
    check(kernel.unpack(outputs, 7), args)
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([root / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim',
                        '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        '--act-root-json', root / 'pwp/pwp_bin_trainium/act_info.json',
                        '--dve-root-json', root / 'dve/dve_bin_gen3/dve_info.json'], cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in paths)

    for first, repeated in zip(outputs, replay(*inputs), strict=True):
        np.testing.assert_array_equal(first, repeated, strict=True)
    return program, replay


@pytest.mark.compiled
@pytest.mark.parametrize('kind', CASES)
@pytest.mark.parametrize('count', [1, 7, 129])
def test_compiled(compiled, kind, count):
    from neuron_sim.cloth.thermal.cloth_thermal_metric import kernel

    program, replay = compiled
    args = scene(kind, count)
    chunks = []
    for batch in program.batches(kernel.prepare(*args)):
        outputs = replay(*batch)
        assert np.isin(outputs[-1], [0, 1]).all()
        chunks.append(kernel.unpack(outputs, 128))
    assert len(chunks) == (count + 127) // 128
    result = kernel.ClothThermalMetric(*(np.concatenate(parts)[:count] for parts in zip(*chunks, strict=True)))
    verify_case(kind, result, args)


@pytest.mark.compiled
def test_compiled_cycle(compiled):
    cycle(*compiled)
