"""Compare every committed interface field at both NKI execution levels.

Dense interpolation and virtual work on two triangulations of a square.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.core.fem_interface_tie.reference import fem_interface_tie as numpy_ref
from neuron_sim.fem.core.fem_interface_tie.reference import fem_interface_tie
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources


def _kernel_case(count, mode):
    rng = np.random.default_rng(127 + count)
    nodes_a = np.array([[0, 2, 1], [2, 3, 0], [1, 0, 2], [2, 3, 0]])
    nodes_b = np.array([[1, 3, 5], [3, 4, 5], [4, 0, 5], [0, 1, 5]])
    shape = (count, len(nodes_a))

    def field(*dims):
        return rng.uniform(-.75, .75, dims).astype(np.float32)

    def barycentric():
        weights = abs(field(*shape, 3))
        return weights / weights.sum(axis=2, keepdims=True)

    case = dict(position_a=field(count, 4, 3), velocity_a=field(count, 4, 3), nodes_a=nodes_a,
                weights_a=barycentric(), position_b=field(count, 7, 3), velocity_b=field(count, 7, 3),
                nodes_b=nodes_b, weights_b=barycentric(), normal=field(*shape, 3), area=abs(field(*shape)),
                normal_stiffness=abs(field(*shape)), tangent_stiffness=.625, normal_damping=.75,
                tangent_damping=abs(field(*shape)), active=np.ones(shape, bool))
    if mode == 'padding':
        case['active'][::2, 0] = False
        case['active'][:, 2] = False
        case['area'][:, 2:] = [np.nan, 0]
        case['normal'][:, 2:] = np.nan
        case['weights_b'][:, 2:] = np.inf
        case['normal_stiffness'][:, 2:] = np.nan
        nodes_a[2:] = -1
        nodes_b[2:] = 77
        case['active'][-1] = False
        case['position_a'][-1] = np.nan
        case['velocity_b'][-1] = np.inf
    elif mode == 'damping':
        case.update(normal_stiffness=0., tangent_stiffness=0., weights_a=[.125, .375, .5], normal=[-1, 2, 3])
    elif mode == 'elastic':
        case.update(normal_damping=0., tangent_damping=0., area=.375, weights_b=[.25, .25, .5])
        case['normal'] *= np.array([1e-32, 1e32, 1e-8, 1e8], np.float32)[:, None]
    elif mode == 'repeated':
        nodes_a[0] = [2, 2, 2]
        nodes_b[:, 0] = 5
        case['area'][::2, 1] = 0
    elif mode == 'reversed':
        for field_name in ('nodes', 'position', 'velocity', 'weights'):
            first, second = field_name + '_a', field_name + '_b'
            case[first], case[second] = case[second], case[first]
        case['active'][1::2, ::2] = False
    elif mode in ('single', 'empty'):
        size = int(mode == 'single')
        for name in ('nodes_a', 'nodes_b'):
            case[name] = case[name][:size]
        for name in ('weights_a', 'weights_b', 'normal', 'area', 'normal_stiffness', 'tangent_damping', 'active'):
            case[name] = case[name][:, :size]
    return case


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('compiled', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    from nki import _config

    from neuron_sim.fem.core.fem_interface_tie import kernel as tie
    from neuron_sim.runtime import conv as _conv

    if request.param == 'nki':
        return tie.fem_interface_tie
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
    compiler = compiled_support.namespace()

    def compiled(**case):
        data = tie.prepare(**case)
        program = tie.build(data.position_a.shape[1], case['nodes_a'], data.position_b.shape[1], case['nodes_b'])
        batches = []
        for index, args in enumerate(program.batches(data)):
            folder = tmp_path / str(index)
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                         simulate_compiled=True)
            stats = resources(folder)
            graph, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
            function, = json.loads(graph.read_text())['functions']
            opcodes = Counter(op['opcode'] for block in function['blocks'] for op in block['instructions'])
            assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            assert opcodes['TensorTensor'] and opcodes['CopyPredicated'] and opcodes['Reciprocal']
            assert opcodes['DMACopy'] == len(program.reads) + len(program.writes)
            assert len(outputs) == len(program.writes) == 10
            batches.append(outputs)
        assert len(batches) == (data.nenv + 127) // 128
        fields = [np.concatenate(parts)[:data.nenv, 0] for parts in zip(*batches, strict=True)]
        return tie.FemInterfaceTie(tie.InterfaceSide(*fields[:4]), tie.InterfaceSide(*fields[4:8]), *fields[8:])

    return compiled


def _kernel_check(case, actual, expected):
    from neuron_sim.fem.core.fem_interface_tie import kernel as tie

    silent = ~case['active'] | (case['area'] == 0)
    peak = error = 0.
    for name, value, reference in zip(tie.BINDING.writes, (*actual.side_a, *actual.side_b, *actual[2:]),
                                      (*expected.side_a, *expected.side_b, *expected[2:]), strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype == np.float32
        assert np.isfinite(value).all()
        if name.startswith('node_force'):
            side = name[-1]
            weights = np.broadcast_to(case['weights_' + side], (*silent.shape, 3))
            force = getattr(expected, 'side_' + side).point_force
            scale = np.zeros_like(reference, dtype=np.float64)
            env, point = np.nonzero(~silent)
            terms = weights[env, point, :, None] * force[env, point, None, :]
            np.add.at(scale, (env[:, None], case['nodes_' + side][point]), abs(terms))
            np.testing.assert_array_equal(value[scale == 0], 0.)
        else:
            scale = abs(reference.astype(np.float64))
            np.testing.assert_array_equal(value[silent].view(np.uint32), 0)
        difference = abs(value.astype(np.float64) - reference)
        ratio = difference / (16 * np.finfo(np.float32).eps * (scale + 1))
        assert ratio.max() <= 1, (name, ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))
        peak = max(peak, float(ratio.max()))
        error = max(error, float(difference.max()))


@pytest.mark.parametrize(('count', 'mode'), [(1, 'single'), (7, 'padding'), (5, 'damping'), (3, 'elastic'),
                                            (9, 'repeated'), (11, 'reversed'), (129, 'dynamic')])
def test_interface(execute, count, mode):
    case = _kernel_case(count, mode)
    _kernel_check(case, execute(**case), numpy_ref(**case))


@pytest.mark.simulator
def test_wrong_side_reduction(execute, monkeypatch):
    from neuron_sim.fem.core.fem_interface_tie import kernel as tie

    case = _kernel_case(7, 'dynamic')
    assemble = tie._assemble
    captured = []

    def crossed(cx, count, nodes, weights, force):
        captured.append(weights)
        return assemble(cx, count, nodes, captured[0], force)

    monkeypatch.setattr(tie, '_assemble', crossed)
    wrong = execute(**case)
    with pytest.raises(AssertionError, match='node_force_b'):
        _kernel_check(case, wrong, numpy_ref(**case))


@pytest.mark.simulator
def test_nki_empty_and_invalid_indices():
    from neuron_sim.fem.core.fem_interface_tie import kernel as tie

    case = _kernel_case(1, 'single')
    case['nodes_b'][0, 2] = -1
    with pytest.raises(IndexError):
        tie.fem_interface_tie(**case)
    result = tie.fem_interface_tie(**_kernel_case(1, 'empty'))
    assert result.normal_traction.shape == (1, 0, 3)
    for side in (result.side_a, result.side_b):
        np.testing.assert_array_equal(side.node_force, 0.)


_MATRIX_A = np.array([[.5, .25, .25, 0, 0], [.375, 0, .25, .375, 0], [.125, .5, .375, 0, 0]])
_MATRIX_B = np.array([[.25, .25, 0, 0, .5, 0], [.125, 0, 0, .375, .5, 0], [0, .5, .25, 0, .25, 0]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, count=1):
    rng = np.random.default_rng(2701)
    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    data = dict(
        nodes_a=np.array([[0, 1, 2], [0, 2, 3], [0, 1, 2]]),
        nodes_b=np.array([[0, 1, 4], [3, 0, 4], [1, 2, 4]]),
        weights_a=np.array([[.5, .25, .25], [.375, .25, .375], [.125, .5, .375]], dtype),
        weights_b=np.array([[.25, .25, .5], [.375, .125, .5], [.5, .25, .25]], dtype),
        normal=rng.uniform(-2, 2, (count, 3, 3)).astype(dtype),
        area=rng.uniform(.1, 1, (count, 3)).astype(dtype),
        normal_stiffness=np.array([2, .5, 1], dtype), tangent_stiffness=dtype(.75),
        normal_damping=dtype(.25), tangent_damping=np.array([.5, 1, .125], dtype),
    )
    for side, mesh in [('a', square + [[0, 0, -1]]), ('b', square + [[.5, .5, 0], [0, 0, 1]])]:
        shape = (count, len(mesh), 3)
        data['position_' + side] = (mesh + rng.uniform(-.25, .25, shape)).astype(dtype)
        data['velocity_' + side] = rng.uniform(-.5, .5, shape).astype(dtype)
    return data


def _check(actual, expected, dtype, scale=None):
    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + (abs(expected) if scale is None else scale))
    ratio = abs(actual.astype(np.float64) - expected) / bound
    assert np.all(ratio <= 1), ratio.max()


@pytest.mark.parametrize('count', [1, 7, 129])
def test_matrix_and_virtual_work(dtype, count):
    data = _case(dtype, count)
    result = fem_interface_tie(**data)
    states = []
    for side, matrix, output in [('a', _MATRIX_A, result.side_a), ('b', _MATRIX_B, result.side_b)]:
        position = matrix @ data['position_' + side].astype(np.float64)
        velocity = matrix @ data['velocity_' + side].astype(np.float64)
        _check(output.point_position, position, dtype)
        _check(output.point_velocity, velocity, dtype)
        states.append((position, velocity))

    gap = states[1][0] - states[0][0]
    relative = states[1][1] - states[0][1]
    axis = data['normal'].astype(np.float64)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    projector = axis[..., :, None] * axis[..., None, :]
    total = np.zeros_like(gap)
    for name, transform, actual in [('normal', projector, result.normal_traction),
                                    ('tangent', np.eye(3) - projector, result.tangent_traction)]:
        stiffness = np.asarray(data[name + '_stiffness'], np.float64)[..., None]
        damping = np.asarray(data[name + '_damping'], np.float64)[..., None]
        expected = np.einsum('...ij,...j->...i', transform, stiffness * gap + damping * relative)
        _check(actual, expected, dtype)
        total += expected
    force = total * data['area'][..., None]
    rng = np.random.default_rng(2712)
    for matrix, load, output in [(_MATRIX_A, force, result.side_a), (_MATRIX_B, -force, result.side_b)]:
        _check(output.point_force, load, dtype)
        _check(output.node_force, matrix.T @ load, dtype, matrix.T @ abs(load))
        np.testing.assert_array_equal(output.node_force[:, -1], 0)
        variation = rng.uniform(-1, 1, output.node_force.shape)
        work = (variation * output.node_force).sum((1, 2))
        point_work = ((matrix @ variation) * load).sum((1, 2))
        scale = (abs(variation) * (matrix.T @ abs(load))).sum((1, 2))
        bound = 16 * np.finfo(dtype).eps * (1 + scale)
        assert np.all(abs(work - point_work) <= bound)


def test_independent_mesh_permutations(dtype):
    data = _case(dtype, 7)
    original = fem_interface_tie(**data)
    orders = {'a': [3, 2, 4, 1, 0], 'b': [1, 5, 2, 0, 3, 4]}
    for side, order in orders.items():
        for state in ['position_', 'velocity_']:
            data[state + side] = data[state + side][:, order]
        corners = [1, 2, 0] if side == 'a' else [2, 0, 1]
        data['nodes_' + side] = np.argsort(order)[data['nodes_' + side][:, corners]]
        data['weights_' + side] = data['weights_' + side][:, corners]
    changed = fem_interface_tie(**data)
    for side, before, after in [('a', original.side_a, changed.side_a), ('b', original.side_b, changed.side_b)]:
        _check(after.node_force, before.node_force[:, orders[side]].astype(np.float64), dtype)
        for actual, expected in zip(after[:3], before[:3], strict=True):
            _check(actual, expected.astype(np.float64), dtype)


def test_common_motion_and_crossed_weights(dtype):
    data = _case(dtype)
    corners = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    for side, mesh in [('a', corners + [[0, 0, -1]]), ('b', corners + [[.5, .5, 0], [0, 0, 1]])]:
        position = np.array([mesh], dtype)[..., [2, 0, 1]] + np.array([1, 2, -1], dtype)
        data['position_' + side] = position
        data['velocity_' + side] = np.cross(np.array([1, -2, 3], dtype), position) + 1
    result = fem_interface_tie(**data)
    for side in [result.side_a, result.side_b]:
        np.testing.assert_array_equal(side.point_position, [[[1, 2.5, -.75], [1, 2.25, -.375], [1, 2.875, -.625]]])
        np.testing.assert_array_equal(side.node_force, 0)
        np.testing.assert_array_equal(side.point_force, 0)
    data['weights_b'] = data['weights_a']
    crossed = fem_interface_tie(**data)
    assert np.any(crossed.side_b.point_position != result.side_b.point_position)
    assert np.any(crossed.side_a.node_force != 0)


@pytest.mark.parametrize('normal, expected_normal, expected_tangent', [
    ([0, 0, -3], [0, 0, 6], [1.25, 2.5, 0]),
    ([2, 0, 0], [2.5, 0, 0], [0, 2.5, 3.5]),
])
def test_current_frame(dtype, normal, expected_normal, expected_tangent):
    data = _case(dtype)
    data.update(normal=normal, area=.5, active=[True, False, False])
    data['position_a'][:] = data['velocity_a'][:] = 0
    data['position_b'][:] = [1, 2, 2]
    data['velocity_b'][:] = [1, 2, 4]
    data.update(normal_damping=.5, tangent_damping=.5)
    result = fem_interface_tie(**data)
    np.testing.assert_array_equal(result.normal_traction[0, 0], expected_normal)
    np.testing.assert_array_equal(result.tangent_traction[0, 0], expected_tangent)
    load = (np.array(expected_normal) + expected_tangent) / 2
    np.testing.assert_array_equal(result.side_a.node_force.sum(1)[0], load)
    np.testing.assert_array_equal(result.side_b.node_force.sum(1)[0], -load)


def test_damping_dissipates(dtype):
    data = _case(dtype, 7)
    data.update(normal_stiffness=0, tangent_stiffness=0)
    result = fem_interface_tie(**data)
    power_a = (data['velocity_a'] * result.side_a.node_force).sum((1, 2))
    power_b = (data['velocity_b'] * result.side_b.node_force).sum((1, 2))
    assert np.all(power_a + power_b < 0)


def test_empty_interface(dtype):
    data = _case(dtype)
    for field in ['nodes_a', 'nodes_b', 'weights_a', 'weights_b', 'normal_stiffness', 'tangent_damping']:
        data[field] = data[field][:0]
    data.update(normal=data['normal'][:, :0], area=data['area'][:, :0])
    result = fem_interface_tie(**data)
    for side in [result.side_a, result.side_b]:
        assert side.point_force.shape == (1, 0, 3)
        np.testing.assert_array_equal(side.node_force, 0)


def test_mask_and_zero_area(dtype):
    data = _case(dtype, 2)
    data.update(active=[[True, False, True], [False, False, True]], area=[.25, np.nan, 0])
    data['nodes_a'][1:] = -1
    data['nodes_b'][1:] = 99
    data['weights_b'][1:] = np.nan
    data['normal'][:, 1:] = 0
    with np.errstate(all='raise'):
        result = fem_interface_tie(**data)
    for side in [result.side_a, result.side_b]:
        assert np.any(side.node_force[0])
        np.testing.assert_array_equal(side.node_force[1], 0)
        for values in (*side[:3], result.normal_traction, result.tangent_traction):
            np.testing.assert_array_equal(values[:, 1:], 0)
            np.testing.assert_array_equal(values[1], 0)


@pytest.mark.parametrize('field, value, error', [
    ('weights_a', [.25, .5, .5], ValueError), ('weights_b', [-1, 1, 1], ValueError),
    ('normal', [0, 0, 0], ValueError), ('area', -1, ValueError), ('nodes_b', -1, IndexError),
])
def test_invalid_active_row(dtype, field, value, error):
    data = _case(dtype)
    data[field][0] = value
    with pytest.raises(error):
        fem_interface_tie(**data)
