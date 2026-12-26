"""Compare runtime MPM frames against the reference on both CPU verification levels.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_damage.reference import mpm_damage
from neuron_sim.mpm.core.mpm_deformation_update.reference import mpm_deformation_update
from neuron_sim.mpm.material.mpm_damage.reference import mpm_damage as reference
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def scene(dtype, shape=(1, 1)):
    return dict(deformation_gradient=np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)).copy(),
                history=np.zeros(shape, dtype), reference_volume=np.full(shape, 0.5, dtype),
                lame_lambda=2, shear_modulus=3, onset=0.0625, failure=2.0625,
                node_index=np.broadcast_to([0, 1, 0], (*shape, 3)).copy(),
                weight_gradient=np.broadcast_to(np.array([[1, 0, 1], [-1, -1, -1], [0, 1, 0]], dtype),
                                                (*shape, 3, 3)).copy(),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, 3), bool), nnode=3)


def exact(actual, expected):
    np.testing.assert_array_equal(actual, np.asarray(expected, dtype=actual.dtype), strict=True)


def check_bound(actual, reference, magnitude=None):
    assert actual.shape == reference.shape
    if actual.dtype == np.float64:
        exact(actual, reference)
        return 0
    assert actual.dtype == np.float32
    scale = abs(reference) if magnitude is None else magnitude
    ratio = abs(actual - reference) / (16 * np.finfo(np.float32).eps * (scale + 1))
    assert np.all(ratio <= 1), ratio.max()
    return ratio.max()


@pytest.mark.parametrize('axis', range(3))
def test_load_unload_reload(dtype, axis):
    data = scene(dtype)
    peak = damage = 0
    for stretch in (1, 1.0625, 1.25, 1.5, 1.125, 1, 0.5, 1.5, 1.75, 2, 1.25, 0.75):
        data['deformation_gradient'][0, 0, axis, axis] = stretch
        result = mpm_damage(**data)
        strain = (stretch**2 - 1) / 2
        drive = 4 * max(strain, 0)**2
        old_damage = damage
        exact(data['history'], [[peak]])
        peak = max(peak, drive)
        damage = min(1, max(0, (peak - 0.0625) / 2))
        exact(result.drive, [[drive]])
        exact(result.history, [[peak]])
        exact(result.damage, [[damage]])
        exact(result.dissipation, [[0.5 * drive * (damage - old_damage)]])
        assert result.valid.item() and 0 <= old_damage <= result.damage.item() <= 1
        stress = np.full(3, 2 * strain) * (1 - damage if stretch > 1 else 1)
        stress[axis] *= 4 * stretch
        exact(result.piola, [[np.diag(stress)]])
        stress[axis] *= stretch
        exact(result.tau, [[np.diag(stress)]])
        exact(result.grid_force, [[-0.5 * stress, 0.5 * stress, np.zeros(3)]])
        data['history'] = result.history


@pytest.mark.parametrize('peak', [0, 0.0625, 1.0625, 2.0625])
def test_rotation(dtype, peak):
    data = scene(dtype)
    data['history'].fill(peak)
    data['deformation_gradient'][0, 0] = [[0, 0, -1], [1, 0, 0], [0, -1, 0]]
    result = mpm_damage(**data)
    assert result.valid.item()
    exact(result.history, [[peak]])
    exact(result.damage, [[max(0, (peak - 0.0625) / 2)]])
    for field in (result.drive, result.dissipation, result.piola, result.tau, result.slot_force, result.grid_force):
        exact(field, np.zeros_like(field))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_shared_grid(dtype, nenv):
    data = scene(dtype, (nenv, 3))
    data['lame_lambda'] = np.array([2, 4, 1], dtype)
    data['shear_modulus'] = np.array([1, 2, 3], dtype)
    data['reference_volume'] = np.arange(1, nenv + 1, dtype=dtype)[:, None] / 128
    data['history'][:, 1] = 1.0625
    data['node_index'][:, 1] = [1, 2, 1]
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    for env, particle in np.ndindex(nenv, 3):
        stretches = [1.25, 0.5, 1] if particle == 0 else [1.5, 0.75, 1]
        data['deformation_gradient'][env, particle] = rotation @ np.diag(np.roll(stretches, (env + particle) % 3))
    result = mpm_damage(**data)
    grid = np.zeros((nenv, 3, 3))
    magnitude = np.zeros_like(grid)
    worst = 0
    assert result.valid.dtype == bool and result.valid.all()
    for field in result[:-1]:
        assert field.dtype == dtype
    for env, particle in np.ndindex(nenv, 3):
        key = env, particle
        deformation = data['deformation_gradient'][key].astype(float)
        strain = np.diag(deformation.T @ deformation - np.eye(3)) / 2
        lam = float(data['lame_lambda'][particle])
        mu = float(data['shear_modulus'][particle])
        volume = (env + 1) / 128
        drive = lam / 2 * max(sum(strain), 0)**2 + mu * sum(value**2 for value in strain if value > 0)
        peak = max(drive, float(data['history'][key]))
        damage = min(1, max(0, (peak - 0.0625) / 2))
        bulk = lam * sum(strain) * (1 - damage if sum(strain) > 0 else 1)
        second = np.diag([bulk + 2 * mu * value * (1 - damage if value > 0 else 1) for value in strain])
        tau = deformation @ second @ deformation.T
        exact(result.drive[key], drive)
        exact(result.history[key], peak)
        exact(result.damage[key], damage)
        loss = volume * drive * (damage - (0.5 if particle == 1 else 0))
        worst = max(worst, check_bound(result.dissipation[key], loss))
        exact(result.piola[key], deformation @ second)
        exact(result.tau[key], tau)
        for slot, node in enumerate(data['node_index'][key]):
            force = -volume * tau @ data['weight_gradient'][key][slot]
            worst = max(worst, check_bound(result.slot_force[key][slot], force))
            grid[env, node] += force
            magnitude[env, node] += abs(force)
    worst = max(worst, check_bound(result.grid_force, grid, magnitude),
                check_bound(result.grid_force.sum(axis=1), np.zeros((nenv, 3)), abs(grid).sum(axis=1)))


def test_oblique_float32():
    data = scene(np.float32, (129, 1))
    rng = np.random.default_rng(29)
    data['deformation_gradient'][:, 0] += rng.uniform(-0.18, 0.18, (129, 3, 3)).astype(np.float32)
    result = mpm_damage(**data)
    assert result.valid.all()
    left, stretch, right = np.linalg.svd(data['deformation_gradient'].astype(float))
    strain = (stretch**2 - 1) / 2
    trace = strain.sum(axis=-1)
    drive = np.maximum(trace, 0)**2 + 3 * np.sum(np.maximum(strain, 0)**2, axis=-1)
    damage = np.clip((drive - 0.0625) / 2, 0, 1)
    pressure = 2 * trace * np.where(trace > 0, 1 - damage, 1)
    principal = pressure[..., None] + 6 * strain * np.where(strain > 0, 1 - damage[..., None], 1)
    piola = (left * (stretch * principal)[..., None, :]) @ right
    tau = (left * (stretch**2 * principal)[..., None, :]) @ left.swapaxes(-1, -2)
    slots = -0.5 * data['weight_gradient'] @ tau
    grid = np.zeros((129, 3, 3))
    grid[:, 0] = slots[:, 0, 0] + slots[:, 0, 2]
    grid[:, 1] = slots[:, 0, 1]
    expected = (drive, drive, damage, 0.5 * drive * damage, piola, tau, slots)
    magnitude = abs(grid)
    magnitude[:, 0] = abs(slots[:, 0, 0]) + abs(slots[:, 0, 2])
    worst = check_bound(result.grid_force, grid, magnitude)
    for actual, target in zip(result[:-2], expected, strict=True):
        worst = max(worst, check_bound(actual, target))


def test_deformation_input(dtype):
    data = scene(dtype)
    data['weight_gradient'][0, 0] = [[1, 0, 0], [-1, 0, 0], [0, 0, 0]]
    data['node_index'][0, 0, 2] = -1
    velocity = np.array([[[1, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype)
    for speed, stretch in [(1, 1.5), (-1, 0.75)]:
        _, updated, _, valid, _ = mpm_deformation_update(
            speed * velocity, data['node_index'], data['weight_gradient'], data['deformation_gradient'],
            0.5, data['particle_valid'], data['neighbor_valid'])
        data.update(deformation_gradient=updated, particle_valid=valid)
        result = mpm_damage(**data)
        exact(result.history, [[1.5625]])
        exact(result.damage, [[0.75]])
        exact(result.drive, [[1.5625 if stretch > 1 else 0]])
        data['history'] = result.history


@pytest.mark.parametrize('name,value', [('history', -1), ('history', np.nan), ('reference_volume', 0),
                                        ('reference_volume', np.inf), ('lame_lambda', -1), ('shear_modulus', np.nan),
                                        ('onset', -1), ('failure', 0.0625), ('failure', np.inf),
                                        ('deformation_gradient', -1), ('deformation_gradient', 0),
                                        ('deformation_gradient', np.nan), ('deformation_gradient', np.inf),
                                        ('particle_valid', False), ('weight_gradient', np.nan)])
def test_invalid_isolated(dtype, name, value):
    data = scene(dtype, (1, 2))
    data['history'].fill(0.25)
    data['deformation_gradient'][..., 0, 0] = 1.5
    data['node_index'][0, 0] = -1
    if np.isscalar(data[name]):
        data[name] = np.full((1, 2), data[name], dtype)
    data[name].flat[0] = value
    with np.errstate(all='raise'):
        result = mpm_damage(**data)
    exact(result.valid, [[False, True]])
    exact(result.history, [[data['history'][0, 0], 1.5625]])
    for field in (result.drive, result.damage, result.dissipation, result.piola, result.tau, result.slot_force):
        exact(field[0, 0], np.zeros_like(field[0, 0]))
    exact(result.grid_force[0, 1], [1.40625, 0.15625, 0.15625])


def test_no_neighbors(dtype):
    data = scene(dtype)
    data['deformation_gradient'][0, 0, 0, 0] = 1.5
    data['neighbor_valid'].fill(False)
    data['weight_gradient'].fill(np.nan)
    data['node_index'].fill(-1)
    result = mpm_damage(**data)
    assert result.valid.item()
    exact(result.history, [[1.5625]])
    exact(result.dissipation, [[0.5859375]])
    exact(result.grid_force, np.zeros((1, 3, 3)))
    exact(result.slot_force, np.zeros((1, 1, 3, 3)))


@pytest.mark.parametrize('node', [-1, 3])
def test_reference_bad_node(dtype, node):
    data = scene(dtype)
    data['node_index'][0, 0, 1] = node
    with pytest.raises(IndexError, match='active node'):
        mpm_damage(**data)


@pytest.fixture(scope='module')
def program():
    from neuron_sim.mpm.material.mpm_damage import kernel as device

    return device.build(nparticle=3, nslot=3, nnode=3)


@pytest.fixture(scope='module')
def compiled(program, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.material.mpm_damage import kernel as device
    from tests.support.compiled import namespace

    folder = tmp_path_factory.mktemp('damage')
    compile_trn2 = namespace()['compile_trn2']
    case = _frame('shared')
    data = device.bind(**case)
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compile_trn2(program.function, *next(program.batches(data)),
                                   artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0 and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert report['instructions']['DMA'] == len(program.reads) + len(program.writes)
    _check(case, _unpack(data, [first]), reference(**case))
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    driver = package / 'starfish/bin/walrus_driver'
    tables = package / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]

    def replay(inputs):
        for name, value in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', value)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                       cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return replay


def _unpack(data, batches):
    from neuron_sim.mpm.material.mpm_damage import kernel as device

    fields = {}
    for name, parts in zip(device.BINDING.writes, zip(*batches, strict=True), strict=True):
        host = getattr(data, name)
        array = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        assert array.dtype == host.dtype
        fields[name] = array
    assert np.isin(fields['valid'], [-1, 0, 1]).all()
    return device.unpack(data.replace(**fields))


@pytest.fixture(params=['nki', pytest.param('compiler', marks=pytest.mark.compiled)])
def run(request, program):
    from neuron_sim.mpm.material.mpm_damage import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'compiler':
        launch = request.getfixturevalue('compiled')

        def execute(case):
            data = device.bind(**case)
            return _unpack(data, [launch(batch) for batch in program.batches(data)])
    else:
        def execute(case):
            with simulator_only():
                data = device.bind(**case)
                return _unpack(data, [program.simulate_batch(*batch) for batch in program.batches(data)])
    return execute


def _check(case, result, expected):
    np.testing.assert_array_equal(result.valid, expected.valid, strict=True)
    magnitude = np.zeros_like(expected.grid_force, dtype=np.float64)
    env, particle, slot = np.nonzero(expected.valid[..., None] & case['neighbor_valid']
                                     & (case['weight_gradient'] != 0).any(axis=-1))
    nodes = case['node_index'][env, particle, slot]
    np.add.at(magnitude, (env, nodes), abs(expected.slot_force[env, particle, slot]))
    worst = 0.
    for name, actual, target in zip(expected._fields[:-1], result[:-1], expected[:-1], strict=True):
        assert actual.dtype == target.dtype == np.float32 and actual.shape == target.shape
        if name != 'grid_force':
            invalid = ~expected.valid
            np.testing.assert_array_equal(actual[invalid].view('u4'), target[invalid].view('u4'))
        finite = np.isfinite(target)
        np.testing.assert_array_equal(actual[~finite], target[~finite])
        scale = magnitude if name == 'grid_force' else abs(target.astype(float))
        bound = 16 * np.finfo(np.float32).eps * (scale[finite] + 1)
        ratio = abs(actual[finite].astype(float) - target[finite]) / bound
        assert np.all(ratio <= 1), (name, ratio.max())
        worst = max(worst, ratio.max(initial=0))
    np.testing.assert_array_equal(result.slot_force[~case['neighbor_valid']], 0.)
    assert (result.history[result.valid] >= case['history'][result.valid]).all()
    assert ((result.damage >= 0) & (result.damage <= 1)).all()
    assert (result.dissipation >= 0).all()


def _frame(name):
    nenv = {'single': 1, 'tail': 129, 'oblique': 129, 'disabled': 129}.get(name, 7)
    case = scene(np.float32, (nenv, 3))
    deformation = case['deformation_gradient']
    deformation[:, 0, 0, 0] = 1.5
    deformation[:, 1] = np.diag([1.25, .625, 1.125])
    deformation[:, 2] = np.diag([.5, 1., .75])
    case['history'][:, 1] = .75
    case['node_index'][:, 1] = [1, 2, 1]
    if name == 'rotation':
        deformation[:] = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
    elif name == 'shared':
        case['node_index'][:, 2] = [1, 0, 1]
        case['weight_gradient'][:, 2] *= 2
    elif name == 'mixed':
        case.update(lame_lambda=[2, 4, 1], shear_modulus=[1, 2, 3], onset=[0, .2, .5], failure=[2, 1.8, 3])
        case['reference_volume'][:] = np.arange(1, nenv + 1)[:, None] / 16
    elif name == 'oblique':
        deformation[:] = np.eye(3) + np.random.default_rng(129).uniform(-.18, .18, deformation.shape)
    elif name == 'tail':
        case['history'][:, 1] = np.arange(nenv) / 128
        deformation[-1, 2, 1, 1] = 1.625
        case['node_index'][-1, 2] = [2, 1, 0]
    elif name == 'disabled':
        case['particle_valid'][::2, 0] = False
        deformation[::2, 0] = np.nan
        case['node_index'][::2, 0] = -1
    elif name == 'inverted':
        deformation[:, 1, 0, 0] = -1
        deformation[:, 2, 1] = 0
    elif name == 'nonfinite':
        deformation[0, 0, 0, 0] = np.inf
        case['history'][1, 1] = np.nan
        case['weight_gradient'][2, 2, 1, 0] = np.nan
        case['reference_volume'][3, 1] = np.inf
    elif name == 'bad_material':
        case.update(lame_lambda=[-1, 2, 2], shear_modulus=[3, np.nan, 3], failure=[1, 2, .0625])
    elif name == 'missing':
        case['neighbor_valid'].fill(False)
        case['weight_gradient'].fill(np.nan)
        case['node_index'].fill(-1)
    elif name == 'partial':
        case['neighbor_valid'][:, 1, 0] = False
        case['weight_gradient'][:, 0, 1] = 0
        case['node_index'][:, 0, 1] = -1
    elif name == 'broken':
        case['history'].fill(4.)
    elif name == 'shear':
        deformation[:, :, 1, 2] = .25
        deformation[:, :, 2, 0] = -.125
    return case


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['single', 'rotation', 'shared', 'mixed', 'oblique', 'tail', 'disabled',
                                  'inverted', 'nonfinite', 'bad_material', 'missing', 'partial', 'broken', 'shear'])
def test_frame(run, name):
    case = _frame(name)
    _check(case, run(case), reference(**case))


@pytest.mark.simulator
@pytest.mark.parametrize('axis', range(3))
def test_cycle(run, axis):
    case = scene(np.float32, (7, 3))
    expected_history = case['history'].copy()
    previous = np.zeros_like(expected_history)
    for stretch in (1.25, 1.5, 1.125, .75, 1.75):
        case['deformation_gradient'][:, 0, axis, axis] = stretch
        result = run(case)
        expected = reference(**dict(case, history=expected_history))
        _check(case, result, expected)
        assert (result.damage >= previous).all()
        if stretch <= 1.125:
            np.testing.assert_array_equal(result.dissipation, 0.)
        previous, case['history'], expected_history = result.damage, result.history, expected.history
    case['history'] = np.zeros_like(previous)
    case['deformation_gradient'][:] = np.eye(3)
    case['deformation_gradient'][-1, 2, axis, axis] = 1.5
    reset = run(case)
    _check(case, reset, reference(**case))
    assert np.count_nonzero(reset.history) == 1 and reset.damage[-1, 2] == .75


@pytest.mark.simulator
@pytest.mark.parametrize('node', [-1, 3])
def test_kernel_bad_node(run, node):
    case = _frame('single')
    case['node_index'][0, 0, 1] = node
    with pytest.raises(IndexError, match='active node'):
        reference(**case)
    with pytest.raises(IndexError, match='active node'):
        run(case)
