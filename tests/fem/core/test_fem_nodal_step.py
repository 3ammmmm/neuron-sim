"""Independent scalar assembly, committed state and momentum checks.

Node-level checks shared by the NKI and scheduled trn2 executions.
Compile once, then rebind each frame to the same scheduled trn2 program.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

_FACE = [[3, 0, 2, 1], [2, 4, 0, 3]]


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, topology=_FACE, nenv=1):
    rng = np.random.default_rng(6006)
    tets = np.array(topology, dtype=np.int32).reshape(-1, 4)
    shape = (nenv, 8, 3)

    def vectors(size):
        return rng.integers(-16, 17, size=size).astype(dtype) / 4

    return dict(
        tets=tets, element_force=vectors((nenv, len(tets), 4, 3)), valid=True,
        external_force=vectors(shape), inv_mass=np.array([2, 1, 0.5, 0.25, 1, 2, 1, 4], dtype=dtype),
        fixed=False, position=vectors(shape), velocity=vectors(shape), dt=0.125,
    )


def _reference(tets, element_force, valid, external_force, inv_mass, fixed, position, velocity, dt):
    shape = position.shape[:2]
    valid = np.broadcast_to(valid, element_force.shape[:2])
    fixed = np.broadcast_to(fixed, shape)
    inv_mass = np.broadcast_to(inv_mass, shape)
    dt = np.broadcast_to(dt, shape)
    internal = np.zeros(position.shape, dtype=np.float64)
    total = np.empty_like(internal)
    moved = position.astype(np.float64)
    speed = velocity.astype(np.float64)
    for env in range(shape[0]):
        for elem, nodes in enumerate(tets):
            if valid[env, elem]:
                for corner, node in enumerate(nodes):
                    internal[env, node] += element_force[env, elem, corner]
        for node in range(shape[1]):
            for axis in range(3):
                index = (env, node, axis)
                total[index] = internal[index] + external_force[index]
                if not fixed[env, node]:
                    step = float(dt[env, node])
                    impulse = step * total[index]
                    speed[index] += impulse * inv_mass[env, node]
                    moved[index] += step * speed[index]
    return internal, total, moved, speed


def _check(case):
    expected = _reference(**case)
    original = {name: value.copy() for name, value in case.items() if isinstance(value, np.ndarray)}
    result = fem_nodal_step(**case)
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == case['position'].dtype
        np.testing.assert_array_equal(actual, target)
    for name, value in original.items():
        np.testing.assert_array_equal(case[name], value)
    return result


@pytest.mark.parametrize('topology', [
    [[5, 2, 0, 3]], _FACE, [[3, 0, 2, 1], [5, 6, 3, 4]], [],
], ids=['single', 'shared-face', 'shared-node', 'empty'])
def test_assembly_and_isolated_node(dtype, topology):
    result = _check(_case(dtype, topology))
    np.testing.assert_array_equal(result.internal_force[:, 7], 0)


@pytest.mark.parametrize('nenv', [7, 129])
def test_environment_masks(dtype, nenv):
    case = _case(dtype, nenv=nenv)
    env = np.arange(nenv)[:, None]
    case['valid'] = (env & [1, 2]) != 0
    case['element_force'][~case['valid']] = np.nan
    case['fixed'] = env % 8 == np.arange(8)
    case['dt'] = (env % 3).astype(dtype) / 8
    case['inv_mass'] = case['inv_mass'] * (1 + env % 2).astype(dtype)
    _check(case)


def test_fixed_load_is_retained(dtype):
    case = _case(dtype)
    case['fixed'] = np.arange(8) == 3
    result = _check(case)
    assert np.any(result.internal_force[0, 3]) and np.any(result.total_force[0, 3])
    np.testing.assert_array_equal(result.velocity[0, 3], case['velocity'][0, 3])
    np.testing.assert_array_equal(result.position[0, 3], case['position'][0, 3])


@pytest.mark.parametrize('node', [3, 7], ids=['shared', 'isolated'])
def test_external_only_change(dtype, node):
    case = _case(dtype, nenv=7)
    before = _check(case)
    case['external_force'][-1, node, 1] += 8
    after = _check(case)
    np.testing.assert_array_equal(after.internal_force, before.internal_force)
    change = np.zeros_like(before.total_force)
    change[-1, node, 1] = 8
    np.testing.assert_array_equal(after.total_force - before.total_force, change)


def test_withdraw_all_second_step(dtype):
    case = _case(dtype)
    first = _check(case)
    assert np.any(first.internal_force)
    case.update(position=first.position, velocity=first.velocity, dt=0.25, valid=False)
    case['external_force'].fill(0)
    second = _check(case)
    np.testing.assert_array_equal(second.internal_force, 0)
    np.testing.assert_array_equal(second.velocity, first.velocity)
    np.testing.assert_array_equal(second.position, first.position + first.velocity / 4)


def test_element_force_free_momentum(dtype):
    case = _case(dtype, [[0, 1, 2, 3], [0, 2, 1, 4]], nenv=2)
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype=dtype)
    stress = 6 * (np.arange(36, dtype=dtype).reshape(2, 2, 3, 3) - 15)
    case['element_force'] = fem_element_force(reference, case['tets'], stress, True)
    case['external_force'].fill(0)
    result = _check(case)
    assert np.any(result.internal_force)
    np.testing.assert_array_equal(result.internal_force.sum(axis=1), 0)
    impulse = (result.velocity - case['velocity']) / case['inv_mass'][:, None]
    np.testing.assert_array_equal(impulse, case['dt'] * result.internal_force)
    np.testing.assert_array_equal(impulse.sum(axis=1), 0)


TETS = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [4, 5, 6, 7]], np.int32)
NODES = 9
CASES = ('assembly', 'withdraw', 'switch', 'external', 'corner', 'nonfinite', 'upstream')


def frame(nenv):
    rng = np.random.default_rng(106 + nenv)
    shape = (nenv, NODES)
    env = np.arange(nenv)[:, None]
    nodes = np.arange(NODES)
    return dict(element_force=rng.standard_normal((nenv, 3, 4, 3), dtype=np.float32),
                valid=np.ones((nenv, 3), bool), external_force=rng.standard_normal((*shape, 3), dtype=np.float32),
                inv_mass=(1 + (env + nodes) % 7).astype(np.float32) / 3, fixed=(env + nodes) % 6 == 0,
                position=rng.standard_normal((*shape, 3), dtype=np.float32),
                velocity=rng.standard_normal((*shape, 3), dtype=np.float32),
                dt=(1 + (env + nodes) % 4).astype(np.float32) / 30)


def check(actual, expected, data):
    hold = data['fixed'] | (data['dt'] == 0)
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(np.isfinite(got), finite)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        ratio = np.zeros(ref.shape, np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = np.abs(got[finite] - target) / (1 + np.abs(target))
        assert ratio.max() <= 16 * np.finfo(np.float32).eps
        if name in ('position', 'velocity'):
            np.testing.assert_array_equal(got[hold].view(np.uint32), data[name][hold].view(np.uint32))
    np.testing.assert_array_equal(actual.internal_force[:, -1], 0)
    np.testing.assert_array_equal(actual.total_force[:, -1], data['external_force'][:, -1])


def exercise(run, nenv, case):
    from neuron_sim.fem.material.fem_element_force.kernel import fem_element_force

    data = frame(nenv)
    if case == 'upstream':
        mesh = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1],
                         [1, 0, -1], [0, 1, -1], [0, 0, -2], [3, 2, 1]], np.float32)
        stress = np.random.default_rng(105).standard_normal((nenv, 3, 3, 3), dtype=np.float32)
        data['element_force'] = fem_element_force(mesh, TETS, stress, data['valid'])
        assert np.all(np.any(data['element_force'] != 0, axis=(2, 3)))
    if case == 'nonfinite':
        data['valid'][::2, 1] = False
        data['element_force'][~data['valid']] = [np.nan, np.inf, -np.inf]
        data['element_force'][-1, 0, 0] = [np.inf, -np.inf, np.nan]
        data['fixed'][-1, 0] = True
        data['dt'][-1, 5:7] = [0., -0.]
        data['inv_mass'][-1, 5:7] = np.nan
        data['external_force'][-1, 7] = [np.nan, np.inf, -np.inf]
        data['fixed'][-1, 7] = False
    first = run(**data)
    reference = numpy_ref(TETS, **data)
    check(first, reference, data)
    if case in ('external', 'corner'):
        if case == 'external':
            node = NODES - 1
            data['external_force'][-1, node, 1] += 8
        else:
            node = TETS[1, 3]
            data['element_force'][-1, 1, 3, 1] += 8
        second = run(**data)
        check(second, numpy_ref(TETS, **data), data)
        for before, after in zip(first, second, strict=True):
            unchanged = np.ones(before.shape, bool)
            unchanged[-1, node, 1] = False
            np.testing.assert_array_equal(before[unchanged], after[unchanged])
        if case == 'external':
            np.testing.assert_array_equal(first.internal_force, second.internal_force)
        assert first.total_force[-1, node, 1] != second.total_force[-1, node, 1]
        if not data['fixed'][-1, node]:
            assert first.velocity[-1, node, 1] != second.velocity[-1, node, 1]
    if case in ('withdraw', 'switch'):
        actual = first
        for step in range(2):
            data.update(position=actual.position, velocity=actual.velocity)
            data['dt'] *= .75
            if case == 'switch':
                data['fixed'] = ~data['fixed']
            else:
                data['valid'][:, 1] = False
                data['valid'][1::2, 0] = False
                if step:
                    data['valid'][:] = False
                data['element_force'][~data['valid']] = np.nan
            actual = run(**data)
            reference = numpy_ref(TETS, **dict(data, position=reference.position, velocity=reference.velocity))
            check(actual, reference, data)
        if case == 'withdraw':
            np.testing.assert_array_equal(actual.internal_force, 0)
            np.testing.assert_array_equal(actual.total_force, data['external_force'])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_nodes(nenv, case):
    from neuron_sim.fem.core.fem_nodal_step import kernel as nodal

    exercise(nodal.build(TETS, NODES).run, nenv, case)


@pytest.mark.simulator
@pytest.mark.parametrize('tets', [TETS[:0], TETS[::-1], np.array([[2, 2, 2, 2], [2, 8, 1, 2]])])
def test_static_topology_and_broadcast(tets):
    from neuron_sim.fem.core.fem_nodal_step import kernel as nodal

    data = frame(257)
    data.update(valid=True, dt=-.03125, fixed=False, inv_mass=np.arange(NODES, dtype=np.float32))
    data['element_force'] = data['element_force'][:, :len(tets)]
    actual = nodal.fem_nodal_step(tets, **data, G=2)
    for got, expected in zip(actual, numpy_ref(tets, **data), strict=True):
        np.testing.assert_array_equal(got, expected, strict=True)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.fem.core.fem_nodal_step import kernel as nodal
    from neuron_sim.runtime.conv import CAPACITY

    leaf = nodal.build(TETS, NODES)
    assert leaf.reads == ('element_force', 'valid', 'external_force', 'inv_mass', 'fixed', 'position', 'velocity', 'dt')
    assert leaf.writes == ('internal_force', 'total_force', 'position', 'velocity')
    folder = tmp_path_factory.mktemp('nodal')
    compiler = compiled_support.namespace()
    initial = frame(128)
    args = next(leaf.batches(SimpleNamespace(nenv=128, **initial)))
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, outputs = compiler['compile_trn2'](
            leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True,
        )
    assert Path(neff) == folder / 'kernel.neff' and Path(neff).stat().st_size > 0
    log = (folder / 'log-neuron-cc.txt').read_text()
    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
    physical = (128, 1, NODES, 3)
    assert all(tile.shape == physical for tile in outputs)
    check(nodal.FemNodalStep(*(tile[:, 0] for tile in outputs)), numpy_ref(TETS, **initial), initial)
    report = resources(folder)
    assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= CAPACITY
    assert report['instructions']['DMA'] == leaf.instructions['DMA'] == 12

    work = folder / 'sg00'
    scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    driver = root / 'starfish/bin/walrus_driver'
    tables = root / 'pwp/pwp_bin_trainium/act_info.json'
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(4)]

    def run(**data):
        nenv = len(data['position'])
        chunks = [[] for name in leaf.writes]
        for batch, ports in enumerate(leaf.batches(SimpleNamespace(nenv=nenv, **data))):
            for index, port in enumerate(ports):
                np.save(work / f'arg{index}.npy', port)
            for path in paths:
                path.unlink()
            launch = subprocess.run(
                [driver, '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                 '--enable-check-outputs=false', f'--program-dir={folder}', f'--act-root-json={tables}'],
                cwd=work, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            assert 'bir_sim_0 finished' in launch.stdout, launch.stdout
            count = min(128, nenv - batch * 128)
            for path, parts in zip(paths, chunks, strict=True):
                tile = np.load(path)
                assert tile.shape == physical and tile.dtype == np.float32
                parts.append(tile[:count, 0])
                if count < 128:
                    np.testing.assert_array_equal(tile[count:, 0], np.broadcast_to(parts[0][0], tile[count:, 0].shape))
        return nodal.FemNodalStep(*(np.concatenate(parts) for parts in chunks))

    return run


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', CASES)
def test_compiled_nodes(compiled, nenv, case):
    exercise(compiled, nenv, case)
