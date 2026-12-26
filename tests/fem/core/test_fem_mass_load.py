"""Independent degree-two quadrature and conservation checks for the mass and load reference.

Float32 tetrahedral integration, shared-node assembly and dynamic port checks.
Compile each static mesh once and replay its scheduled trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_mass_load.reference import fem_mass_load
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def reference_mesh(request):
    reference = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [7, 8, 9]], dtype=request.param)
    return reference, np.array([[0, 1, 2, 3], [0, 1, 2, 4]])


def check(actual, expected):
    tol = 32 * np.finfo(actual.dtype).eps
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def quadrature(reference, tets, density, acceleration, valid, fixed):
    small = (5 - np.sqrt(5)) / 20
    shapes = np.full((4, 4), small)
    np.fill_diagonal(shapes, 1 - 3 * small)
    volume = np.empty(len(tets))
    mass = np.zeros(valid.shape)
    nodal = np.zeros(fixed.shape)
    loads = np.zeros((*valid.shape, 4, 3))
    total = np.zeros(acceleration.shape)
    for elem, nodes in enumerate(tets):
        vertices = np.column_stack((np.ones(4), reference[nodes]))
        volume[elem] = abs(np.linalg.det(vertices)) / 6
        for env in np.flatnonzero(valid[:, elem]):
            weight = volume[elem] * density[env, elem] / 4
            for shape in shapes:
                field = shape @ acceleration[env, nodes]
                mass[env, elem] += weight
                for corner, node in enumerate(nodes):
                    share = weight * shape[corner]
                    nodal[env, node] += share
                    loads[env, elem, corner] += share * field
                    total[env, node] += share * field
    inverse = np.zeros_like(nodal)
    free = (nodal > 0) & ~fixed
    inverse[free] = 1 / nodal[free]
    return volume, mass, nodal, inverse, loads, total


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_quadrature_and_conservation(reference_mesh, nenv):
    reference, tets = reference_mesh
    dtype = reference.dtype
    rng = np.random.default_rng(8008)
    reference = reference @ np.array([[1, .2, .3], [.1, .9, 0], [.3, -.1, 1.2]], dtype=dtype) + 1
    density = rng.uniform(.2, 4, (nenv, 2)).astype(dtype)
    acceleration = rng.normal(size=(nenv, len(reference), 3)).astype(dtype)
    valid = rng.random((nenv, 2)) > .3
    valid[0] = True
    fixed = rng.random((nenv, len(reference))) > .7
    args = reference, tets, density, acceleration, valid, fixed
    expected = quadrature(*args)
    result = fem_mass_load(*args)
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        assert actual.shape == target.shape
        check(actual, target)
    check(result.nodal_mass.sum(axis=1), expected[1].sum(axis=1))
    centroid_field = acceleration[:, tets].astype(np.float64).mean(axis=2)
    check(result.nodal_load.sum(axis=1), (expected[1][..., None] * centroid_field).sum(axis=1))


def test_single_corner_acceleration(reference_mesh):
    reference, tets = reference_mesh
    acceleration = np.zeros_like(reference)[None]
    acceleration[0, 2] = [1, -3, 2]
    result = fem_mass_load(reference, tets[:1], 20, acceleration, True, False)
    expected = np.array([[1, -3, 2], [1, -3, 2], [2, -6, 4], [1, -3, 2]])
    np.testing.assert_array_equal(result.element_load[0, 0], expected)
    np.testing.assert_array_equal(result.nodal_load[0, :4], expected)
    assert not np.array_equal(result.nodal_load, result.nodal_mass[..., None] * acceleration)


def test_uniform_field_shared_face_and_supports(reference_mesh):
    reference, tets = reference_mesh
    acceleration = np.full_like(reference, -5)[None]
    fixed = [False, True, False, False, True, False]
    result = fem_mass_load(reference, tets, [4, 6], acceleration, True, fixed)
    np.testing.assert_array_equal(result.volume, [1, 2])
    np.testing.assert_array_equal(result.element_mass, [[4, 12]])
    np.testing.assert_array_equal(result.nodal_mass, [[4, 4, 4, 1, 3, 0]])
    np.testing.assert_array_equal(result.inv_mass, [[.25, 0, .25, 1, 0, 0]])
    np.testing.assert_array_equal(result.nodal_load, result.nodal_mass[..., None] * acceleration)


def test_local_permutation(reference_mesh):
    reference, tets = reference_mesh
    order = [3, 0, 1, 2]
    original = fem_mass_load(reference, tets, [2, 7], reference[None], True, False)
    flipped = fem_mass_load(reference, tets[:, order], [2, 7], reference[None], True, False)
    check(flipped.volume, original.volume)
    check(flipped.element_load, original.element_load[:, :, order])
    check(flipped.nodal_load, original.nodal_load)
    check(flipped.nodal_mass, original.nodal_mass)


def test_masked_data_does_not_leak(reference_mesh):
    reference, tets = reference_mesh
    acceleration = np.ones((2, len(reference), 3), dtype=reference.dtype)
    acceleration[0, 4] = np.nan
    acceleration[1] = np.nan
    result = fem_mass_load(reference, tets, [4, np.nan], acceleration, [[True, False], [False, False]], False)
    np.testing.assert_array_equal(result.volume, [1, 2])
    np.testing.assert_array_equal(result.element_mass, [[4, 0], [0, 0]])
    np.testing.assert_array_equal(result.nodal_mass, [[1, 1, 1, 1, 0, 0], [0] * 6])
    np.testing.assert_array_equal(result.element_load[:, 1], 0)
    np.testing.assert_array_equal(result.nodal_load[0, :4], 1)
    np.testing.assert_array_equal(result.nodal_load[1], 0)
    np.testing.assert_array_equal(result.inv_mass, result.nodal_mass)


@pytest.mark.parametrize('count', [0, 2])
def test_massless_nodes(reference_mesh, count):
    reference, tets = reference_mesh
    with np.errstate(all='raise'):
        result = fem_mass_load(reference, tets[:count], 0, reference[None], True, False)
    assert result.element_load.shape == (1, count, 4, 3)
    for values in result[1:]:
        np.testing.assert_array_equal(values, 0)


def test_coplanar_element(reference_mesh):
    reference, tets = reference_mesh
    reference[4] = [1, 1, 0]
    with pytest.raises(ValueError, match='volume'):
        fem_mass_load(reference, tets, 1, reference[None], True, False)
    result = fem_mass_load(reference, tets, 1, reference[None], [True, False], False)
    np.testing.assert_array_equal(result.volume, [1, 0])
    np.testing.assert_array_equal(result.element_mass, [[1, 0]])


@pytest.mark.parametrize('density', [-1, np.inf, np.nan])
def test_bad_active_density(reference_mesh, density):
    reference, tets = reference_mesh
    with pytest.raises(ValueError, match='density'):
        fem_mass_load(reference, tets, [1, density], reference[None], True, False)


@pytest.mark.parametrize('index', [-1, 6])
def test_bad_connectivity(reference_mesh, index):
    reference, tets = reference_mesh
    tets[1, 3] = index
    with pytest.raises(IndexError):
        fem_mass_load(reference, tets, 1, reference[None], True, False)


REST = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 1], [0, 0, -2], [7, 8, 9]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4]], np.int32)
CASES = ('mixed', 'corner', 'uniform', 'massless', 'disabled', 'nonfinite', 'fixed', 'tail', 'large')


def mesh(skew):
    if not skew:
        return REST, TETS, 1
    transform = np.array([[1, .2, .3], [.1, .9, 0], [.3, -.1, 1.2]], np.float32)
    reference = REST @ transform + 1
    tets = np.vstack((TETS[::-1, [3, 1, 2, 0]], [0, 1, 2, 2])).astype(np.int32)
    return reference, tets, 2


def frames(case, nenv, tets):
    rng = np.random.default_rng(108 + nenv)
    shape = (nenv, len(tets))
    density = rng.uniform(.2, 4, shape).astype(np.float32)
    acceleration = rng.normal(size=(nenv, len(REST), 3)).astype(np.float32)
    valid = rng.random(shape) > .3
    valid[0] = True
    fixed = rng.random(acceleration.shape[:2]) > .7
    if case == 'corner':
        valid[:] = False
        valid[:, 0] = True
        density[:] = 20
        acceleration[:] = 0
        acceleration[:, tets[0, 2]] = [1, -3, 2]
    elif case == 'uniform':
        valid[:] = True
        density[:, :2] = [4, 6]
        acceleration[:] = -5
        fixed[:] = [False, True, False, False, True, False]
    elif case == 'massless':
        density[:] = 0
    elif case == 'disabled':
        valid[:] = False
        acceleration[:] = np.nan
    elif case == 'nonfinite':
        valid[:, :2] = True
        valid[0, 1] = False
        acceleration[0, tets[1, ~np.isin(tets[1], tets[0])]] = np.nan
        acceleration[1, 0, 0] = np.nan
        acceleration[2, 2, 1] = np.inf
        acceleration[3, 1, 2] = -np.inf
        acceleration[:, 5] = np.nan
    elif case == 'fixed':
        fixed[:] = True
    elif case == 'tail':
        valid[-1] = True
        acceleration[-1, 1] = [-4, 6, 3]
    valid[:, 2:] = False
    density[~valid] = np.nan
    yield density, acceleration, valid, fixed
    if case in ('mixed', 'tail'):
        yield density, acceleration * -.5 + 1, valid, ~fixed
        yield density * 2, acceleration, valid, fixed
    if case == 'fixed':
        yield density, acceleration, valid, ~fixed
        yield density, acceleration, np.zeros_like(valid), fixed


def check_field(name, actual, target):
    assert actual.shape == target.shape and actual.dtype == target.dtype == np.float32
    finite = np.isfinite(target)
    np.testing.assert_array_equal(np.isfinite(actual), finite)
    exact = ~finite | (target == 0)
    np.testing.assert_array_equal(actual[exact], target[exact], strict=True)
    ratio = np.zeros_like(target, dtype=np.float64)
    values = target[finite].astype(np.float64)
    ratio[finite] = np.abs(actual[finite] - values) / (1 + np.abs(values))
    where = np.unravel_index(ratio.argmax(), ratio.shape)
    summary = f'{name} ratio={ratio.max():.10g} env={where[0]} index={where[1:]}'
    assert ratio.max() <= 16 * np.finfo(np.float32).eps, summary


def exercise(program, launch, reference, tets, case):
    from neuron_sim.runtime.conv import CAPACITY

    width = 128 * program.G
    nenv = {'corner': 1, 'tail': width + 1, 'mixed': 129, 'large': 4096}.get(case, 7)
    assert 0 < program.sbuf_peak <= CAPACITY
    assert program.reads == ('density', 'acceleration', 'valid', 'fixed')
    assert program.dtypes == (np.float32, np.float32, np.int32, np.int32)
    for _step, inputs in enumerate(frames(case, nenv, tets)):
        data = program.bind(*inputs)
        expected = fem_mass_load(reference, tets, *inputs)
        assert program.writes == (*expected._fields, 'element_valid', 'bad_env')
        targets = (np.broadcast_to(expected.volume, data.valid.shape), *expected[1:])
        chunks = []
        for start, ports in zip(range(0, nenv, width), program.batches(data), strict=True):
            count = min(width, nenv - start)
            indices = np.pad(np.arange(start, start + count), (0, width - count))
            for port, source, dtype in zip(ports, inputs, program.dtypes, strict=True):
                np.testing.assert_array_equal(port, source[indices].reshape(port.shape).astype(dtype), strict=True)
            outputs = launch(*ports)
            shapes = [(len(tets), 1), (len(tets), 1), (len(reference), 1), (len(reference), 1),
                      (4 * len(tets), 3), (len(reference), 3), (len(tets), 1), (1, 1)]
            for field, shape in zip(outputs, shapes, strict=True):
                assert field.shape == (128, program.G, *shape)
            chunks.append([field.reshape(width, -1)[:count] for field in outputs])
        *fields, bits, bad = [np.concatenate(parts) for parts in zip(*chunks, strict=True)]
        np.testing.assert_array_equal(bits, inputs[2].astype(np.int32), strict=True)
        unhealthy = np.zeros(nenv, bool)
        for name, field, target in zip(expected._fields, fields, targets, strict=True):
            check_field(name, field.reshape(target.shape), target)
            unhealthy |= ~np.isfinite(target).reshape(nenv, -1).all(axis=1)
        np.testing.assert_array_equal(bad[:, 0], unhealthy.astype(np.int32), strict=True)
        if case == 'corner' and len(tets) == 2:
            np.testing.assert_array_equal(fields[4][0, :12].reshape(4, 3),
                                          [[1, -3, 2], [1, -3, 2], [2, -6, 4], [1, -3, 2]])
        if case == 'uniform' and len(tets) == 2:
            np.testing.assert_array_equal(fields[2][0], [4, 4, 4, 1, 3, 0])
            np.testing.assert_array_equal(fields[5][0], np.repeat([-20, -20, -20, -5, -15, 0], 3))


@pytest.mark.simulator
@pytest.mark.parametrize('skew', [False, True])
@pytest.mark.parametrize('case', CASES)
def test_simulation(case, skew):
    from neuron_sim.fem.core.fem_mass_load import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, group = mesh(skew)
    program = fem.build(reference, tets, group)

    def simulate(*ports):
        with simulator_only():
            return program.simulate_batch(*ports)

    exercise(program, simulate, reference, tets, case)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [0, 1, 7, 129, 4096])
def test_broadcast_and_unpack(nenv):
    from neuron_sim.fem.core.fem_mass_load import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    acceleration = np.random.default_rng(108).normal(size=(nenv, 6, 3)).astype(np.float32)
    inputs = [4, 6], acceleration, True, [True, False, True, False, False, False]
    with simulator_only():
        result = fem.build(REST, TETS).run(*inputs)
    target = fem_mass_load(REST, TETS, *inputs)
    np.testing.assert_array_equal(result[0], target.volume, strict=True)
    for name, field, expected in zip(target._fields[1:], result[1:], target[1:], strict=True):
        if nenv:
            check_field(name, field, expected)
        else:
            np.testing.assert_array_equal(field, expected, strict=True)


@pytest.mark.simulator
def test_active_errors():
    from neuron_sim.fem.core.fem_mass_load import kernel as fem

    reference, tets, group = mesh(True)
    program = fem.build(reference, tets, group)
    with pytest.raises(ValueError, match='volume'):
        program.run(1, REST[None], True, False)
    with pytest.raises(ValueError, match='density'):
        program.run(-1, REST[None], [True, True, False], False)
    with pytest.raises(IndexError, match='bounds'):
        fem.build(REST, TETS - 1)


@pytest.fixture(scope='module', params=[False, True], ids=['shared', 'skew'])
def compiled(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.fem.core.fem_mass_load import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY

    reference, tets, group = mesh(request.param)
    program = fem.build(reference, tets, group)
    folder = tmp_path_factory.mktemp('mass_load')
    compile_trn2 = compiled_support.namespace()['compile_trn2']
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    work = folder / 'sg00'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
    scheduled = None

    def launch(*ports):
        nonlocal scheduled
        if scheduled is None:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compile_trn2(program.function, *ports, artifacts_dir=str(folder),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
            assert report['instructions']['DMA'] == program.instructions['DMA']
            return outputs

        for name, port in zip(program.reads, ports, strict=True):
            np.save(work / f'{name}.npy', port)
        for path in paths:
            path.unlink()
        result = subprocess.run(
            [driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
             '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
            cwd=work, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        assert result.stdout.count('bir_sim_0 finished') == 1, result.stdout
        return tuple(np.load(path) for path in paths)

    return program, launch, reference, tets


@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_compiled(compiled, case):
    exercise(*compiled, case)


def _bad_env_probe(bad_env, rows, width):
    """Run bad_env on one (rows, width) field per partition: two lanes in three hold one NaN or infinity, placed
    so that every row and column is hit; returns the per-lane flags and the expected ones."""
    import nki
    from neuron_sim.runtime import conv
    from neuron_sim.types import Binding
    from tests.support.kernel_contract_checks import simulator_only

    program = conv.unary_kernel(None, Binding('bad_env_probe', ('field',), ('bad_env',)), nki.jit,
                                lambda cx, field, seed, steps: bad_env(cx, (field,)), 1, rows, width, None, 0)
    field = np.random.default_rng(rows * 8 + width).normal(size=(128, 1, rows, width)).astype(np.float32)
    flat = field.reshape(128, rows * width)
    lanes = np.arange(128)
    expected = lanes % 3 != 0
    for lane in lanes[expected]:
        flat[lane, (lane // 3) % flat.shape[1]] = (np.nan, np.inf, -np.inf)[(lane // 3) % 3]
    with simulator_only():
        bad = program.simulate_batch(field)
    return np.asarray(bad).reshape(128) != 0, expected


@pytest.mark.simulator
@pytest.mark.parametrize('width', [1, 3])
@pytest.mark.parametrize('rows', [1, 2, 3, 5, 8, 13])
def test_bad_env_folds_every_row(rows, width):
    """The rows of the product of finite flags fold by halving; a non-finite entry in any row
    still raises the flag."""
    from neuron_sim.fem.core.fem_mass_load import kernel as fem

    flags, expected = _bad_env_probe(fem._bad_env, rows, width)
    np.testing.assert_array_equal(flags, expected)
