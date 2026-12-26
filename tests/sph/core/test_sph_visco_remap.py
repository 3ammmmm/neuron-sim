"""Independent mass matrix, affine flow and target-pair checks.

Runtime two-cloud inputs on NKI and post-allocation trn2 BIR.
"""

import inspect
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.sph.core.sph_visco_remap.static import BINDING
from neuron_sim.sph.core.sph_cloud_remap.reference import sph_cloud_remap
from neuron_sim.sph.core.sph_visco_remap.reference import sph_visco_remap
from neuron_sim.sph.core.sph_visco_remap.reference import sph_visco_remap as reference
from tests.chip.contact.test_broadphase import segment_resources
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, reference, scale=None):
    reference = np.asarray(reference, np.float64)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (abs(reference) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - reference) / bound
    assert np.all(ratio <= 1), ratio.max()


def _scene(dtype, weights, count=1):
    weights = np.asarray(weights, dtype)
    sources, targets = weights.shape
    source = (count, sources)
    target = (count, targets)
    ids = np.arange(sources, dtype=dtype)
    old = np.broadcast_to(np.eye(3), (*source, 3, 3)).astype(dtype)
    old[..., 0, 0] += (ids + 1) / 4
    old[..., 1, 2] = old[..., 2, 1] = (ids - 1) / 8
    pos = np.zeros((*target, 3), dtype)
    pos[..., 0] = np.arange(targets) * 0.375
    return dict(source_weight=np.tile(weights, (count, 1, 1)), source_mass=np.tile(ids + 1, (count, 1)),
                source_vel=np.tile(np.stack((ids, 1 - ids, ids / 4), axis=-1), (count, 1, 1)),
                source_valid=np.ones(source, bool), source_conformation=old,
                source_history_material=np.ones(source, int),
                target_pos=pos, target_valid=np.ones(target, bool), material=np.ones(target, int),
                smoothing_length=1., modulus=0.75, relaxation_time=np.tile(0.25 + np.arange(targets) / 4, (count, 1)),
                dt=0.125)


def _verify(data, gradient=None):
    result = sph_visco_remap(**data)
    assert tuple(result) == BINDING.writes
    dtype = data['target_pos'].dtype
    for name, value in result.items():
        if name not in ('valid', 'pair', 'pair_valid', 'history_material'):
            assert value.dtype == dtype
    for name in ('conformation', 'remapped_conformation', 'stress'):
        np.testing.assert_array_equal(result[name], result[name].swapaxes(-1, -2))
    assert (np.linalg.eigvalsh(result['conformation']) > 0).all()
    identity = np.eye(3)
    shape = data['target_valid'].shape
    for env, points in enumerate(data['target_pos'].astype(float)):
        def field(name, row=env):
            return data[name][row].astype(float)

        output = {key: value[env] for key, value in result.items()}
        count = len(points)
        valid = data['source_valid'][env]
        material = data['material'][env]
        live = data['target_valid'][env] & (material >= 0)
        source_mass = field('source_mass')[valid]
        source_vel = field('source_vel')[valid]
        old = field('source_conformation')[valid]
        history = data['source_history_material'][env, valid]
        matrix = field('source_weight')[valid].T
        matrix[~live] = 0
        totals = matrix.sum(axis=0)
        matrix[:, totals > 0] /= totals[totals > 0]
        mass = matrix @ source_mass
        incoming = source_mass[:, None] * source_vel
        momentum = matrix @ incoming
        active = mass > 0
        velocity = np.zeros_like(points)
        velocity[active] = momentum[active] / mass[active, None]
        initial = np.tile(identity, (count, 1, 1))
        for dest in np.flatnonzero(active):
            initial[dest] = sum(matrix[dest, src] * source_mass[src] *
                                (old[src] if history[src] == material[dest] else identity)
                                for src in np.flatnonzero(matrix[dest])) / mass[dest]
        _check(output['mass'], mass)
        _check(output['momentum'], momentum)
        _check(output['remapped_vel'], velocity)
        _check(output['remapped_conformation'], initial)
        _check(output['unallocated_mass'], source_mass[totals == 0].sum())
        _check(output['unallocated_momentum'], incoming[totals == 0].sum(axis=0))
        _check(output['mass'].sum() + output['unallocated_mass'], source_mass.sum())
        np.testing.assert_array_equal(output['valid'], active)
        np.testing.assert_array_equal(output['history_material'], np.where(active, material, -1))
        for key in ('conformation', 'remapped_conformation'):
            np.testing.assert_array_equal(output[key][~active], initial[~active])
        for key in ('mass', 'momentum', 'density', 'force', 'vel', 'stress', 'gradient', 'remapped_vel'):
            np.testing.assert_array_equal(output[key][~active], 0)

        step = np.broadcast_to(data['dt'], shape[:1])[env].astype(float)
        tau = np.broadcast_to(data['relaxation_time'], shape)[env].astype(float)
        modulus = np.broadcast_to(data['modulus'], shape)[env].astype(float)
        jacobian = np.zeros_like(initial) if gradient is None else np.broadcast_to(gradient[env], initial.shape)
        flow = identity + step * jacobian
        transported = flow @ initial @ flow.swapaxes(-1, -2)
        updated = initial.copy()
        updated[active] = identity + np.exp(-step / tau[active, None, None]) * (transported[active] - identity)
        stress = np.zeros_like(initial)
        for dest in np.flatnonzero(active):
            stress[dest] = modulus[dest] * (updated[dest] - identity * np.trace(updated[dest]) / 3)
        _check(output['gradient'], jacobian)
        _check(output['conformation'], updated)
        _check(output['stress'], stress)

        radius = float(data['smoothing_length'])
        coefficient = 315 / (64 * np.pi * radius**9)
        density = np.zeros(count)
        for dest in np.flatnonzero(active):
            for other in np.flatnonzero(active):
                diff = points[dest] - points[other]
                density[dest] += mass[other] * coefficient * max(0, radius**2 - diff @ diff)**3
        _check(output['density'], density)
        force = np.zeros_like(points)
        pairs = list(combinations(range(count), 2))
        assert output['pair'].shape == (len(pairs), 2)
        for slot, (left, right) in enumerate(pairs):
            diff = points[right] - points[left]
            base = radius**2 - diff @ diff
            enabled = active[left] and active[right] and base > 0
            assert output['pair_valid'][slot] == enabled
            if not enabled:
                np.testing.assert_array_equal(output['pair'][slot], -1)
                np.testing.assert_array_equal(output['grad_i'][slot], 0)
                np.testing.assert_array_equal(output['pair_force'][slot], 0)
                continue
            np.testing.assert_array_equal(output['pair'][slot], [left, right])
            grad = 6 * coefficient * base**2 * diff
            reaction = sum(stress[end] @ grad / density[end]**2 for end in (left, right)) * mass[left] * mass[right]
            _check(output['grad_i'][slot], grad)
            _check(output['pair_force'][slot], [reaction, -reaction])
            force[left] += reaction
            force[right] -= reaction
        _check(output['force'], force)
        velocity[active] += step * force[active] / mass[active, None]
        _check(output['vel'], velocity)
        final = (output['mass'][:, None] * output['vel']).sum(axis=0) + output['unallocated_momentum']
        _check(final, incoming.sum(axis=0), abs(incoming).sum(axis=0))
    return result


def test_binding():
    assert tuple(inspect.signature(sph_visco_remap).parameters) == BINDING.reads
    assert BINDING.segment == 'sph_visco_remap'


@pytest.mark.parametrize('step', [0., 0.125, 64.])
def test_split_merge(dtype, step):
    data = _scene(dtype, [[0.25, 0.75, 0, 0], [0, 1, 0, 0], [0, 0.5, 0, 0.5], [0, 0, 0, 0]])
    data['dt'] = step
    _verify(data)


def test_permutation(dtype):
    order = [2, 0, 3, 1]
    data = _scene(dtype, np.eye(4))
    baseline = _verify(data)
    data['source_weight'] = data['source_weight'][:, :, order]
    for name in ('target_pos', 'relaxation_time'):
        data[name] = data[name][:, order]
    shuffled = _verify(data)
    for name in ('mass', 'momentum', 'conformation', 'stress', 'force', 'vel'):
        _check(shuffled[name], baseline[name][:, order])


@pytest.mark.parametrize('shape', [(0, 3), (2, 0), (3, 4)])
def test_empty_mapping(dtype, shape):
    _verify(_scene(dtype, np.zeros(shape)))


def test_mask_and_material_reset(dtype):
    data = _scene(dtype, [[1, 1, 1, 1], [1, 0, 1, 0], [1, 1, 1, 1]])
    data['source_valid'][0, 2] = False
    data['source_history_material'][0, 1] = -1
    data['source_conformation'][0, 1:] = np.nan
    for name in ('source_mass', 'source_vel', 'source_weight'):
        data[name][0, 2] = np.nan
    data['target_valid'][0, 2] = False
    data['material'][0] = [1, 2, 1, -1]
    data['target_pos'][0, 2:] = np.nan
    data['relaxation_time'][0, 2:] = np.nan
    _verify(data)


def test_cloud_mapping_new_neighbors(dtype):
    data = _scene(dtype, np.eye(4))
    source = data['target_pos'].copy()
    source[0, :, 0] = [0, 0.125, 2, 4]
    data['target_pos'][0, :, 0] = [2, 0, 0.5, 0.5]
    dummy = np.zeros((1, 4), dtype)
    mapping = sph_cloud_remap(source, data['source_vel'], data['source_mass'], dummy, np.ones_like(dummy),
                              dummy[..., None], data['source_valid'], data['target_pos'], data['target_valid'], 1.)
    data['source_weight'] = mapping['source_weight']
    _verify(data)


def test_affine_shear_129(dtype):
    order = [2, 0, 3, 1]
    data = _scene(dtype, np.eye(4)[order], 129)
    data['target_pos'][:] = np.vstack((np.zeros(3), np.eye(3))) * 0.5
    gradient = np.zeros((129, 3, 3))
    gradient[:, 0, 1] = np.arange(-64, 65) / 128
    data['source_vel'][:] = data['target_pos'][:, order] @ gradient.swapaxes(-1, -2)
    data['dt'] = np.arange(129, dtype=dtype) / 512
    data['modulus'] = np.tile(np.array([0, 0.25, 0.5, 1], dtype), (129, 1))
    _verify(data, gradient)


@pytest.mark.parametrize('bad', ['asymmetric', 'indefinite', 'weight', 'tau'])
def test_reject_invalid_input(dtype, bad):
    data = _scene(dtype, np.eye(2))
    if bad == 'asymmetric':
        data['source_conformation'][0, 1, 0, 1] = 0.5
    elif bad == 'indefinite':
        data['source_conformation'][0, 1, 0, 0] = -1
    elif bad == 'weight':
        data['source_weight'][0, 0, 1] = -0.5
    else:
        data['relaxation_time'][0, 0] = 0
    with pytest.raises(ValueError):
        sph_visco_remap(**data)


CASES = ('split_merge', 'off_diagonal', 'reorder', 'no_incoming', 'masked', 'material', 'shear129',
         'two_frames', 'scaled_flow', 'rectangular', 'five_targets', 'mixed_rank', 'empty_sources', 'empty_targets')
TOL = 16 * np.finfo(np.float32).eps


def _frame(case):
    count = 129 if case == 'shear129' else 1 if case == 'split_merge' else 7
    weights = np.eye(4)
    if case == 'rectangular':
        weights = [[1, 2, 0, 0], [0, 1, 1, 0], [0, 0, 0, 3]]
    elif case == 'five_targets':
        weights = np.eye(5)
    elif case == 'mixed_rank':
        weights = np.eye(6)
    elif case in ('empty_sources', 'empty_targets'):
        weights = np.zeros((0, 2) if case == 'empty_sources' else (1, 0))
    data = _scene(np.float32, weights, count)
    for name in ('source_history_material', 'material'):
        data[name] = data[name].astype(np.int32)
    if case in ('empty_sources', 'empty_targets'):
        return data
    data['source_vel'] *= .125
    if case == 'split_merge':
        data['source_weight'][:] = [[1, 3, 0, 0], [0, 1, 0, 0], [0, 3, 0, 2], [0, 0, 0, 0]]
    elif case == 'off_diagonal':
        tensor = data['source_conformation']
        tensor[..., 0, 2] = tensor[..., 2, 0] = np.arange(4) / 12
        data['dt'] = 0.
    elif case == 'reorder':
        data['source_weight'][::2] = np.eye(4)[[2, 0, 3, 1]]
        data['target_pos'][1::2, :, 0] = [2., .5, 0., .5]
    elif case == 'no_incoming':
        data['source_weight'].fill(0)
        data['source_conformation'].fill(np.nan)
    elif case == 'five_targets':
        data['target_pos'][:] = np.vstack((np.zeros(3), np.eye(3), np.ones(3))) * .375
        data['target_pos'][1::2, 4] += .5
        data['source_vel'][:] = np.random.default_rng(168).uniform(-.1, .1, data['source_vel'].shape)
    elif case == 'mixed_rank':
        data['target_pos'][:] = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                                         [1, 1, 0], [1, 0, 1]]) * .375
        data['target_valid'][::3, 4:] = False
        data['target_valid'][1::3, 3::2] = False
        data['source_vel'][..., 0] = 3 * data['target_pos'][..., 1]
        data['source_vel'][:, 5, 2] += .25
    elif case == 'masked':
        data['source_valid'][:, 0] = False
        for name in ('source_mass', 'source_vel', 'source_weight', 'source_conformation'):
            data[name][:, 0] = np.nan
        data['target_valid'][:, 1] = False
        data['material'][:, 3] = -1
        data['source_weight'][:, 1, 2] = .25
        data['source_weight'][:, :, 1::2] = np.nan
        data['target_pos'][:, 1::2] = np.nan
        data['relaxation_time'][:, 1::2] = np.nan
    elif case == 'material':
        data['source_history_material'][:] = [2**25, -1, 2**25 + 1, 1]
        data['material'][:] = [2**25 + 1, 2, 2**25 + 1, 1]
        data['source_conformation'][:, :2] = np.nan
        data['source_weight'][:, 2, 0] = 1
    elif case in ('shear129', 'scaled_flow', 'two_frames'):
        order = [2, 0, 3, 1]
        data['source_weight'][:] = np.eye(4)[order]
        data['target_pos'][:] = np.vstack((np.zeros(3), np.eye(3))) * .5
        data['source_vel'].fill(0)
        rate = np.linspace(-.5, .5, count, dtype=np.float32)
        data['source_vel'][..., 0] = rate[:, None] * data['target_pos'][:, order, 1]
        data['modulus'] = np.tile(np.array([0, .25, .5, 1], np.float32), (count, 1))
        data['dt'] = np.linspace(0, .25, count, dtype=np.float32)
        if case == 'scaled_flow':
            data['source_vel'] *= 12
    return data


def _next(data, outputs):
    result = dict(data, source_valid=outputs['valid'], source_mass=outputs['mass'], source_vel=outputs['vel'],
                  source_conformation=outputs['conformation'], source_history_material=outputs['history_material'],
                  source_weight=data['source_weight'][:, :, [3, 2, 0, 1]], target_pos=data['target_pos'].copy())
    result['target_pos'][:, 1] = [2., .125, 0.]
    result['target_pos'][1::2, 0] = [.125, .125, .125]
    return result


def _system(pos, expected):
    mass = expected['mass']
    volume = np.divide(mass, expected['density'], out=np.zeros_like(mass), where=expected['valid'])
    env, slot = np.nonzero(expected['pair_valid'])
    ends = expected['pair'][env, slot]
    row = (env[:, None], ends)
    other = (env[:, None], ends[:, ::-1])
    grad = expected['grad_i'][env, slot]
    weight = volume[other][..., None] * np.stack((grad, -grad), axis=1)
    fields = np.concatenate((pos, expected['remapped_vel']), axis=-1)
    sums = np.zeros((*mass.shape, 3, 6), mass.dtype)
    np.add.at(sums, row, weight[..., :, None] * (fields[other] - fields[row])[..., None, :])
    return sums[..., :3], sums[..., 3:]


def _check_gradient(data, actual, expected):
    moment, rhs = _system(data['target_pos'], expected)
    singular = np.linalg.svd(moment, compute_uv=False)
    full = singular[..., -1] > 3 * np.finfo(np.float32).eps * singular[..., 0]
    np.testing.assert_array_equal(actual['gradient'][~full], 0.)
    kappa = np.ones(full.shape)
    if not full.any():
        return kappa, 0.
    precise = {name: value.astype(np.float64) if np.asarray(value).dtype == np.float32 else value
               for name, value in data.items()}
    coefficient, _ = _system(precise['target_pos'], reference(**precise))
    kappa[full] = np.linalg.cond(coefficient[full], np.inf)
    matrix = moment[full].astype(np.float64)
    target = rhs[full].astype(np.float64)
    solution = actual['gradient'][full].swapaxes(-1, -2).astype(np.float64)
    bound = TOL * (abs(matrix) @ abs(solution) + abs(target) + 1)
    ratio = abs(matrix @ solution - target) / bound
    assert ratio.max() <= 1, ('gradient residual', ratio.max(), np.argwhere(full)[ratio.argmax() // 9])
    return kappa, ratio.max()


def _kernel_check(case, data, actual, expected):
    assert tuple(actual) == tuple(expected) == BINDING.writes
    kappa, residual = _check_gradient(data, actual, expected)
    worst = (0., '')
    for name, want in expected.items():
        got = actual[name]
        assert got.shape == want.shape and got.dtype == want.dtype, name
        if want.dtype != np.float32:
            np.testing.assert_array_equal(got, want, err_msg=name)
            continue
        assert np.isfinite(got).all(), name
        error = np.abs(got.astype(float) - want)
        scale = np.abs(want.astype(float))
        if name == 'force':
            scale.fill(0.)
            env, slot = np.nonzero(expected['pair_valid'])
            np.add.at(scale, (env[:, None], expected['pair'][env, slot]),
                      np.abs(expected['pair_force'][env, slot].astype(float)))
        bound = TOL * (1 + scale)
        if name in ('gradient', 'conformation', 'stress'):
            bound *= kappa[..., None, None]
        ratio = error / bound
        maximum = ratio.max(initial=0.)
        assert maximum <= 1, (case, name, maximum, np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, (float(maximum), name))
        if name in ('grad_i', 'pair_force'):
            inactive = ~expected['pair_valid']
        elif name.startswith('unallocated'):
            continue
        else:
            inactive = ~expected['valid']
        np.testing.assert_array_equal(got[inactive].view(np.uint32), want[inactive].view(np.uint32), err_msg=name)


@pytest.fixture(scope='module', params=('nki', 'trn2'))
def execute(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.sph.core.sph_visco_remap import kernel
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'nki':
        def simulate(data):
            with _testing.simulator_only():
                return kernel.sph_visco_remap(**data)

        return simulate

    compiler = compiled_support.namespace()

    def launch(leaf, *args):
        folder = tmp_path_factory.mktemp('visco')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](leaf.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        log = (folder / 'log-neuron-cc.txt').read_text()
        assert '--target trn2' in log and 'bir_sim finished' in log and 'Physical memory simulation!' in log
        report = segment_resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= _conv.CAPACITY
        assert report['instructions']['DMA'] == len(leaf.reads) + len(leaf.writes)
        for name, output in zip(leaf.writes, outputs, strict=True):
            if name in ('valid', 'pair_valid'):
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
        return outputs

    return lambda data: kernel._run(data, 1, launch)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
def test_remap(case, execute):
    data = _frame(case)
    expected = reference(**data)
    if case == 'mixed_rank':
        np.testing.assert_array_equal(expected['gradient'][1::3], 0.)
        assert np.any(expected['gradient'][::3]) and np.any(expected['gradient'][2::3])
    actual = execute(data)
    _kernel_check(case, data, actual, expected)
    if case == 'two_frames':
        next_data = _next(data, expected)
        second = reference(**next_data)
        assert np.any(second['pair_valid'] != expected['pair_valid'])
        _kernel_check('second', next_data, execute(_next(data, actual)), second)
