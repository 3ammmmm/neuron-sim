"""Independent thickness quadrature and virtual work for layered cloth.

Compare both NKI execution paths to the reference, including every physical output.
"""

import subprocess
from contextlib import nullcontext
from importlib.metadata import distribution
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_laminate.reference import cloth_laminate, laminate_response
from tests.support import compiled
from tests.support.chip_probe import resources

PATCH = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [1, -1, 0], [3, 1, 0]])
FACES = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4]])
LAYERS = np.array([[0.17, -0.11, 0.37, 3.1, 1.6, 0.7], [0.21, 0.08, -0.61, 1.2, 4.3, 1.1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected, difference=False):
    error = np.abs(actual.astype(np.float64) - expected)
    limit = 16 * np.finfo(actual.dtype).eps
    if difference and actual.dtype == np.float64:
        limit = 32 * np.finfo(np.float64).eps ** (2 / 3)
    ratio = error / (limit * (1 + np.abs(expected)))
    assert np.max(ratio, initial=0) <= 1, ratio


def _tensor(vector):
    first, second, shear = vector
    return np.array([[first, shear / 2], [shear / 2, second]])


def _integrate(state, layer):
    """Two Gauss points, resolving normal and tangential tractions on material cuts."""
    depth, centre, radians, warp, weft, shear = layer
    along = np.array([np.cos(radians), np.sin(radians)])
    across = np.array([-along[1], along[0]])
    energy = 0.0
    load = np.zeros(6)
    for height in centre + np.array([-1, 1]) * depth / np.sqrt(12):
        strain = _tensor(state[:3] + height * state[3:])
        axial = warp * (along @ strain @ along)
        lateral = weft * (across @ strain @ across)
        tangent = 2 * shear * (along @ strain @ across)
        stress = np.outer(axial * along + tangent * across, along)
        stress += np.outer(lateral * across + tangent * along, across)
        energy += depth / 4 * np.sum(stress * strain)
        traction = stress[[0, 1, 0], [0, 1, 1]]
        load += depth / 2 * np.concatenate((traction, height * traction))
    return energy, load


def _gradient(energy, state):
    step = np.cbrt(np.finfo(np.float64).eps)
    offsets = np.eye(state.size).reshape(-1, *state.shape) * step
    return np.array([(energy(state + delta) - energy(state - delta)) / (2 * step)
                     for delta in offsets]).reshape(state.shape)


@pytest.mark.parametrize('enabled', [[True, True], [True, False], [False, True], [False, False]])
def test_thickness_integral(dtype, enabled):
    state = np.array([0.012, -0.023, 0.033, -0.041, 0.027, 0.019], dtype=dtype)
    layers = LAYERS.astype(dtype)
    result = laminate_response(state[:3], state[3:], *layers.T, active=enabled)
    assert all(field.dtype == dtype for field in result)
    stiffness = np.zeros((6, 6))
    for index, layer in enumerate(layers.astype(float)):
        if not enabled[index]:
            for field in result[3:]:
                np.testing.assert_array_equal(field[index], 0)
            continue
        energy, load = _integrate(state.astype(float), layer)
        _check(result.layer_energy[index], energy)
        _check(result.layer_force[index], load[:3])
        _check(result.layer_moment[index], load[3:])
        stiffness += np.column_stack([_integrate(unit, layer)[1] for unit in np.eye(6)])
    _check(result.membrane, stiffness[:3, :3])
    _check(result.coupling, stiffness[:3, 3:])
    _check(result.bending, stiffness[3:, 3:])


@pytest.mark.parametrize('sign', [-1, 1])
def test_generalized_work(dtype, sign):
    state = np.array([0.02, -0.01, 0.03, 0.04, -0.03, 0.02], dtype=dtype)
    layers = LAYERS.astype(dtype)
    layers[:, 1] *= sign
    result = laminate_response(state[:3], state[3:], *layers.T)
    for index, layer in enumerate(layers.astype(float)):
        expected = _gradient(lambda value, ply=layer: _integrate(value, ply)[0], state.astype(float))
        _check(result.layer_force[index], expected[:3], True)
        _check(result.layer_moment[index], expected[3:], True)


def test_stack_reversal(dtype):
    strain = np.array([0.125, 0.25, -0.0625], dtype=dtype)
    forward = laminate_response(strain, strain, *LAYERS.T)
    layers = LAYERS[::-1].copy()
    layers[:, 1] *= -1
    backward = laminate_response(strain, -strain, *layers.T)
    _check(backward.membrane, forward.membrane)
    _check(backward.bending, forward.bending)
    _check(backward.coupling, -forward.coupling)
    _check(backward.layer_force, forward.layer_force[::-1])
    _check(backward.layer_moment, -forward.layer_moment[::-1])
    assert np.linalg.norm(forward.coupling) > 0


def test_symmetric_and_single(dtype):
    strain = np.array([0.25, -0.125, 0.5], dtype=dtype)
    single = laminate_response(strain, strain, 0.5, 0, 0, 2, 5, 3)
    double = laminate_response(strain, strain, 0.25, [-0.125, 0.125], 0, 2, 5, 3)
    for response in (single, double):
        np.testing.assert_array_equal(response.coupling, 0)
        _check(response.membrane, np.diag([1, 2.5, 1.5]))
        _check(response.bending, np.diag([2, 5, 3]) / 96)
        _check(response.layer_moment.sum(axis=0), np.array([0.5, -0.625, 1.5]) / 96)


@pytest.mark.parametrize('offset', [-0.25, 0, 0.25])
def test_eccentric_extension(dtype, offset):
    reference = PATCH[:4].astype(dtype)
    current = reference[None].copy()
    current[..., 1] *= 1.25
    result = cloth_laminate(reference, current, FACES[:2], 0.5, offset, 0, 1, 2, 1)
    tension = (1.25**2 - 1) / 2
    normal = 2 * offset * tension / 1.25
    expected = np.array([[0, 1.25 * tension / 2, -1.5 * normal], [0, -1.25 * tension / 2, -0.5 * normal],
                         [0, -1.25 * tension, normal], [0, 1.25 * tension, normal]])
    _check(result.node_force[0], expected)
    _check(result.response.layer_moment, [0, tension * offset, 0])
    np.testing.assert_array_equal(result.curvature, 0)


def _patch_energy(points):
    """Planar rest patch: fit Green strain by side lengths and folds by signed tip heights."""
    bends = np.zeros((3, 2, 2))
    areas = [1, 1, 1.5]
    for start, end, tip, other, adjacent in [(0, 1, 2, 3, 1), (1, 2, 0, 4, 2)]:
        tangent = points[end] - points[start]
        tangent /= np.linalg.norm(tangent)
        normal = np.cross(tangent, points[tip] - points[start])
        normal /= np.linalg.norm(normal)
        arm = points[other] - points[start]
        fold = np.arctan2(-arm @ normal, arm @ np.cross(tangent, normal))
        edge = PATCH[end, :2] - PATCH[start, :2]
        transverse = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        for index in (0, adjacent):
            bends[index] += fold * np.linalg.norm(edge) * np.outer(transverse, transverse) / (2 * areas[index])
    energies = []
    for face, bend in zip(FACES, bends, strict=True):
        flat = PATCH[face, :2].astype(float)
        sides = np.roll(flat, -1, axis=0) - flat
        axis = sides[0] / np.linalg.norm(sides[0])
        axes = np.array([axis, [-axis[1], axis[0]]])
        moved = np.roll(points[face], -1, axis=0) - points[face]
        changes = ((moved**2).sum(axis=1) - (sides**2).sum(axis=1)) / 2
        horizontal, vertical = sides.T
        modes = np.linalg.solve(np.column_stack((horizontal**2, vertical**2, horizontal * vertical)), changes)
        tensors = [axes @ field @ axes.T for field in (_tensor(modes), bend)]
        state = np.array([[field[0, 0], field[1, 1], 2 * field[0, 1]] for field in tensors]).ravel()
        energies.append(sum(_integrate(state, layer)[0] for layer in LAYERS))
    return np.array(energies) * areas


def test_shared_edges(dtype):
    reference = PATCH.astype(dtype)
    points = reference + np.array([[0.003, 0.004, 0], [0.03, 0.005, 0.01], [-0.01, 0.01, -0.02],
                                   [0, -0.03, 0.09], [0.01, 0.01, -0.05]], dtype=dtype)
    fixed = np.array([True, False, True, False, False])
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    result = cloth_laminate(reference, np.stack((points, points @ rotation)), FACES, *LAYERS.T, fixed=fixed)
    assert result.valid.all()
    assert all(field.dtype == dtype for field in (result.strain, result.curvature, result.energy,
                                                   result.node_force, result.reaction))
    _check(result.energy[0], _patch_energy(points.astype(float)))
    expected = -_gradient(lambda value: _patch_energy(value).sum(), points.astype(float))
    _check(result.node_force[0], expected, True)
    _check(result.node_force[1], expected @ rotation, True)
    _check(result.reaction[0, fixed], -expected[fixed], True)
    np.testing.assert_array_equal(result.reaction[0, ~fixed], 0)
    _check(result.node_force.sum(axis=1), 0)
    _check(np.cross(points, result.node_force[0]).sum(axis=0), 0)


def test_batched_fold(dtype):
    reference = PATCH[:4].astype(dtype)
    angles = np.linspace(-0.6, 0.7, 129)
    current = np.tile(reference, (129, 1, 1))
    current[:, 3, 1] = -np.cos(angles)
    current[:, 3, 2] = -np.sin(angles)
    enabled = (np.arange(129)[:, None, None] & np.array([1, 2])) != 0
    fixed = np.arange(129)[:, None] % 4 == np.arange(4)
    result = cloth_laminate(reference, current, FACES[:2], 0.25, [-0.125, 0.125], 0, 1, 3, 2, enabled, fixed)
    assert result.valid.shape == (129, 2) and result.valid.all()
    _check(result.strain, 0)
    _check(result.curvature, angles[:, None, None] * [0, 1, 0])
    _check(result.response.layer_force[..., 1], angles[:, None, None] * enabled * [-1, 1] * 3 / 32)
    _check(result.response.layer_moment[..., 1], angles[:, None, None] * enabled / 64)
    _check(result.energy, angles[:, None]**2 * enabled.sum(axis=-1) / 128)
    tension = angles * (enabled[:, 0] @ np.array([-1, 1])) * 3 / 32
    torque = angles * enabled[:, 0].sum(axis=-1) / 32
    _check(result.node_force[:, 2, 1], -tension)
    _check(result.node_force[:, 2, 2], torque)
    _check(result.node_force[:, 3, 1], tension * np.cos(angles) - torque * np.sin(angles))
    _check(result.node_force[:, 3, 2], tension * np.sin(angles) + torque * np.cos(angles))
    np.testing.assert_array_equal(result.node_force[::4], 0)
    np.testing.assert_array_equal(result.reaction[fixed], -result.node_force[fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)


def test_rigid_motion_and_rest_fold(dtype):
    reference = PATCH[:4].astype(dtype)
    reference[3, 2] = 0.75
    rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=dtype)
    current = reference @ rotation + 2
    result = cloth_laminate(reference, current[None], FACES[:2], *LAYERS.T)
    for field in (result.strain, result.curvature, result.energy, result.node_force):
        _check(field, 0)


@pytest.mark.parametrize('collapse', ['rest', 'current'])
def test_degenerate_triangle(dtype, collapse):
    reference = PATCH[:4].astype(dtype)
    current = reference[None].copy()
    current[0, 2, 1] = 1.125
    if collapse == 'rest':
        reference[3] = reference[1]
    else:
        current[0, 3] = current[0, 1]
    with np.errstate(all='raise'):
        result = cloth_laminate(reference, current, FACES[:2], *LAYERS.T)
    np.testing.assert_array_equal(result.valid, [[True, collapse == 'current']])
    np.testing.assert_array_equal(result.curvature, 0)
    assert np.isfinite(result.node_force).all() and result.energy[0, 0] > 0
    if collapse == 'rest':
        np.testing.assert_array_equal(result.energy[0, 1], 0)
        np.testing.assert_array_equal(result.node_force[0, 3], 0)
    else:
        _check(result.strain[0, 1], [0, 0, -1])


def test_boundary_face(dtype):
    reference = PATCH[:3].astype(dtype)
    current = reference[None].copy()
    current[0, 1, 0] = 2.5
    result = cloth_laminate(reference, current, FACES[:1], 0.5, 0.2, 0, 2, 3, 4)
    stress = (1.25**2 - 1) / 2
    _check(result.energy, stress**2 / 2)
    _check(result.node_force[0, :, 0], np.array([1, -1, 0]) * stress * 1.25 / 2)
    np.testing.assert_array_equal(result.curvature, 0)


def _compile(program, inputs, folder):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY

    compile_trn2 = compiled.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, initial = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = distribution('neuronx-cc').locate_file('neuronxcc')
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(*batch):
        for name, value in zip(program.reads, batch, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in outputs:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True, timeout=60)
        return tuple(np.load(path) for path in outputs)

    return initial, replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from neuron_sim.cloth.core.cloth_laminate import kernel
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    programs = {}

    def evaluate(args):
        mesh, data = kernel.bind(*args)
        if mesh not in programs:
            program = kernel.build(mesh)
            assert 0 < program.sbuf_peak <= CAPACITY
            programs[mesh] = program, program.simulate_batch if request.param == 'nki' else None
        program, launch = programs[mesh]
        batches = []
        with simulator_only() if request.param == 'nki' else nullcontext():
            for inputs in program.batches(data):
                if launch is None:
                    output, launch = _compile(program, inputs, tmp_path_factory.mktemp('laminate'))
                    programs[mesh] = program, launch
                else:
                    output = launch(*inputs)
                batches.append(output)
        assert len(batches) == (data.nenv + 127) // 128
        result = {}
        for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True):
            shape = getattr(data, name).shape
            assert all(part.dtype == np.float32 and part.shape[:2] == (128, 1) for part in parts)
            result[name] = np.concatenate(parts)[:data.nenv].reshape(shape)
        return result

    return evaluate


def _case(kind, nenv):
    reference = PATCH.astype(np.float32)
    faces = FACES
    layers = LAYERS.astype(np.float32)
    if kind == 'single':
        faces = faces[:1]
        layers = layers[:1]
    if kind == 'symmetric':
        layers[1] = layers[0]
        layers[1, 1] *= -1
    if kind == 'reverse':
        layers = layers[::-1].copy()
        layers[:, 1] *= -1
    if kind == 'rotated':
        layers[:, 2] += [np.pi / 2, -7.3]
        reference[:, 2] = [0, .17, -.15, .2, -.3]
    if kind == 'invalid':
        reference[4] = reference[2]
    rng = np.random.default_rng(139)
    current = reference + rng.uniform(-.12, .12, (nenv, *reference.shape)).astype(np.float32)
    current[:, 3, 2] += .42
    current[:, 4, 2] -= .37
    if kind == 'collapse':
        current[:, 3] = current[:, 0]
    if kind == 'wrapped':
        reference[3] = [1, 1, .25]
        current[:, :3] = reference[:3]
        current[:, 3] = [1, 1, -.25]
    shape = nenv, len(faces), len(layers)
    active = np.ones(shape, bool)
    material = np.broadcast_to(layers, (*shape, 6)).copy()
    if kind in ('disabled', 'tail'):
        active[:] = rng.random(shape) > .3
        active[0] = False
        active[-1] = True
        material[..., 0] *= rng.uniform(.6, 1.4, shape)
        material[..., 2] += rng.uniform(-2, 2, shape)
        material[..., 3:] *= rng.uniform(.7, 1.3, (*shape, 3))
        material[~active] = np.nan
    fixed = (np.arange(nenv)[:, None] + np.arange(len(reference))) % 3 == 0
    return reference, current, faces, *np.moveaxis(material, -1, 0), active, fixed


def _compare(actual, expected):
    fields = expected._asdict()
    fields.update(fields.pop('response')._asdict())
    fields['force'] = fields['layer_force'].sum(axis=-2)
    fields['moment'] = fields['layer_moment'].sum(axis=-2)
    assert fields.keys() == actual.keys()
    worst = absolute = 0.
    for name, target in fields.items():
        result = actual[name]
        assert result.shape == target.shape
        if name == 'valid':
            np.testing.assert_array_equal(result, target)
            continue
        assert target.dtype == result.dtype == np.float32
        assert np.isfinite(result).all()
        value = target.astype(np.float64)
        error = np.abs(result - value)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + np.abs(value)))
        worst = max(worst, ratio.max())
        absolute = max(absolute, error.max())
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('kind,nenv', [
    ('single', 1), ('symmetric', 7), ('asymmetric', 7), ('reverse', 7), ('rotated', 7),
    ('disabled', 7), ('invalid', 7), ('collapse', 7), ('wrapped', 1), ('tail', 129),
])
def test_response(run, kind, nenv):
    args = _case(kind, nenv)
    result = run(args)
    _compare(result, cloth_laminate(*args))
    active, fixed = args[-2:]
    for name in ('layer_force', 'layer_moment', 'layer_energy'):
        np.testing.assert_array_equal(result[name][~active], 0)
    np.testing.assert_array_equal(result['reaction'][~fixed], 0)
    np.testing.assert_array_equal(result['reaction'][fixed], -result['node_force'][fixed])
    if kind == 'symmetric':
        np.testing.assert_array_equal(result['coupling'], 0)
    if kind in ('asymmetric', 'reverse'):
        assert np.any(result['coupling']) and np.any(result['curvature'])
        assert np.any(result['node_force'][:, 1])
    if kind in ('disabled', 'tail'):
        np.testing.assert_array_equal(result['node_force'][0], 0)
        assert np.any(result['node_force'][-1])
