"""Compare both device paths to the standalone float32 damping step."""

import inspect
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_consistent_damping.static import BINDING
from neuron_sim.fem.material.fem_consistent_damping.reference import run
from neuron_sim.fem.material.fem_consistent_damping.reference import run as numpy_ref
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def problem(dtype, batch=1):
    rng = np.random.default_rng(5701)
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=dtype)
    shape = (batch, len(reference), 3)
    fixed = rng.random(shape[:2]) < 0.35
    fixed[:, 0] = True
    fixed[:, 2] = False
    return dict(reference=reference, tets=np.array([[0, 1, 2, 3], [4, 1, 2, 3]]),
                velocity=rng.uniform(-0.5, 0.5, shape).astype(dtype),
                force=rng.uniform(-0.25, 0.25, shape).astype(dtype),
                density=rng.uniform(3, 6, (batch, 2)).astype(dtype),
                lame_lambda=np.array([2, 0.5], dtype=dtype), lame_mu=np.array([1, 1.5], dtype=dtype),
                alpha=np.array([0.25, 0.75], dtype=dtype), beta=np.array([0.125, 0.25], dtype=dtype),
                dt=rng.uniform(0.1, 0.25, batch).astype(dtype), fixed=fixed,
                prescribed=rng.uniform(-0.5, 0.5, shape).astype(dtype), valid=np.ones((batch, 2), bool))


def dense(data, env):
    points = data['reference'].astype(float)
    size = 3 * len(points)
    mass = np.zeros((size, size))
    damping = np.zeros_like(mass)
    for elem, tet in enumerate(data['tets']):
        if not data['valid'][env, elem]:
            continue
        affine = np.column_stack((np.ones(4), points[tet]))
        volume = abs(np.linalg.det(affine)) / 6
        gradients = np.linalg.inv(affine)[1:].T
        local_mass = data['density'][env, elem] * volume * np.kron(np.ones((4, 4)) + np.eye(4), np.eye(3)) / 20
        strain = []
        for grad in gradients:
            for direction in np.eye(3):
                field = np.outer(direction, grad)
                strain.append(((field + field.T) / 2).ravel())
        strain = np.array(strain)
        trace = gradients.ravel()
        stiffness = volume * (data['lame_lambda'][elem] * np.outer(trace, trace)
                              + 2 * data['lame_mu'][elem] * (strain @ strain.T))
        indices = (3 * tet[:, None] + np.arange(3)).ravel()
        block = np.ix_(indices, indices)
        mass[block] += local_mass
        damping[block] += data['alpha'][elem] * local_mass + data['beta'][elem] * stiffness

    step = float(data['dt'][env])
    old = data['velocity'][env].astype(float).ravel()
    load = data['force'][env].astype(float).ravel()
    fixed = data['fixed'][env].repeat(3)
    free = ~fixed
    speed = data['prescribed'][env].astype(float).flatten()
    system = mass + step * damping
    rhs = mass[free] @ old + step * load[free] - system[free][:, fixed] @ speed[fixed]
    speed[free] = np.linalg.solve(system[free][:, free], rhs)
    reaction = np.zeros(size)
    reaction[fixed] = (system[fixed] @ speed - mass[fixed] @ old) / step - load[fixed]
    nodal = (speed * (damping @ speed)).reshape(-1, 3).sum(axis=1)
    return mass, damping, speed.reshape(-1, 3), reaction.reshape(-1, 3), nodal, speed @ damping @ speed


def check(actual, expected, scale=None):
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(float) - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    assert np.max(error / bound) <= 1


def compare(data):
    result = run(**data)
    assert result._fields == BINDING.writes
    expected = [np.stack(fields) for fields in zip(*(dense(data, env) for env in range(len(data['dt']))), strict=True)]
    for name, actual, target in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == data['velocity'].dtype
        scale = None
        if name == 'reaction':
            mass, damping, speed = expected[:3]
            change = (speed - data['velocity']).reshape(len(speed), -1, 1)
            inertia = np.abs(mass) @ abs(change) / data['dt'][:, None, None]
            drag = np.abs(damping) @ abs(speed.reshape(change.shape))
            scale = (inertia + drag).reshape(speed.shape) + abs(data['force'])
        check(actual, target, scale)
    fixed = data['fixed']
    np.testing.assert_array_equal(result.next_velocity[fixed], data['prescribed'][fixed])
    np.testing.assert_array_equal(result.reaction[~fixed], 0)
    assert np.all(result.power >= 0)
    return result


@pytest.mark.parametrize('batch', [1, 7, 129])
@pytest.mark.parametrize('mode', ['none', 'mass', 'stiffness', 'both'])
def test_moving_supports(dtype, batch, mode):
    data = problem(dtype, batch)
    if mode in ('none', 'mass'):
        data['beta'].fill(0)
    if mode in ('none', 'stiffness'):
        data['alpha'].fill(0)
    result = compare(data)
    if mode == 'none':
        np.testing.assert_array_equal(result.nodal_power, 0)


def test_single_tet_moving_corner(dtype):
    data = problem(dtype)
    data['valid'][0, 1] = False
    data['density'][0] = [120, np.nan]
    data['fixed'][0] = [True, False, False, False, True]
    for name in ('velocity', 'force', 'alpha', 'beta', 'prescribed'):
        data[name].fill(0)
    data['prescribed'][0, 0, 0] = 1
    data['dt'].fill(0.25)
    result = compare(data)
    assert result.mass[0, 0, 3] == 1
    check(result.next_velocity[0, 1:4, 0], np.full(3, -0.25))
    check(result.reaction[0, 0, :], np.array([5, 0, 0]))


def test_signed_nodal_loss(dtype):
    data = problem(dtype)
    data['fixed'].fill(True)
    data['prescribed'].fill(0)
    data['prescribed'][0, :, 0] = [-0.125, 1, 1, 1, 1]
    data['beta'].fill(0)
    result = compare(data)
    assert result.nodal_power[0, 0] < 0 < result.power[0]


def test_free_mesh(dtype):
    data = problem(dtype, 7)
    data['fixed'].fill(False)
    data['prescribed'].fill(np.nan)
    compare(data)


def test_binding():
    assert tuple(inspect.signature(run).parameters) == BINDING.reads


@pytest.mark.parametrize('field', ['dt', 'density', 'alpha', 'beta', 'lame_mu', 'lame_lambda', 'force'])
def test_invalid_parameters(dtype, field):
    data = problem(dtype)
    data[field].fill(np.inf if field == 'force' else -5)
    with pytest.raises(ValueError):
        run(**data)


def test_isolated_free_node(dtype):
    data = problem(dtype, 7)
    data['valid'][-1, 1] = False
    data['fixed'][-1, 4] = False
    with pytest.raises(ValueError, match='positive definite'):
        run(**data)


def test_collapsed_reference(dtype):
    data = problem(dtype)
    data['reference'][3] = data['reference'][2]
    with pytest.raises(ValueError, match='volume'):
        run(**data)


def _frame(case, count):
    rng = np.random.default_rng(15700 + count)
    reference = np.array([[0, 0, 0], [1, .1, 0], [0, 1, .125], [.1, 0, 1], [1, 1, 1]], np.float32)
    tets = np.array([[0, 1, 2, 3], [4, 1, 2, 3]])
    if case in ('single', 'signed'):
        reference, tets = reference[:4], tets[:1]
    shape = (count, len(reference), 3)
    elements = (count, len(tets))

    def samples(low, high, size=elements):
        return rng.uniform(low, high, size).astype(np.float32)

    fixed = rng.random(shape[:2]) < .4
    fixed[:, 0], fixed[:, 2] = True, False
    args = dict(velocity=samples(-.45, .45, shape), force=samples(-.15, .15, shape), density=samples(3, 6),
                lame_lambda=samples(.5, 2), lame_mu=samples(.8, 1.6), alpha=samples(.1, .8), beta=samples(.05, .3),
                dt=samples(.08, .2, count), fixed=fixed, prescribed=samples(-.6, .6, shape),
                valid=np.ones(elements, bool))
    if case in ('none', 'mass', 'signed'):
        args['beta'] = 0.
    if case in ('none', 'stiffness'):
        args['alpha'] = 0.
    if case == 'free':
        fixed.fill(False)
        args['prescribed'].fill(np.nan)
    if case == 'signed':
        fixed.fill(True)
        args['prescribed'].fill(1.)
        args['prescribed'][:, 0] = -.25
    if case == 'masked':
        inactive = np.arange(count) % 2
        args['valid'][np.arange(count), inactive] = False
        fixed[np.arange(count), 4 * inactive] = True
        for name in ('density', 'lame_lambda', 'lame_mu', 'alpha', 'beta'):
            args[name][~args['valid']] = np.nan
    if case == 'tail':
        fixed[-1] = ~fixed[0]
    return reference, tets, args


def _check(actual, expected, args):
    assert actual._fields == expected._fields == BINDING.writes
    fixed = args['fixed']
    count = len(fixed)
    speed = expected.next_velocity.astype(np.float64).reshape(count, -1, 1)
    delta = speed - args['velocity'].reshape(speed.shape)
    inertia = (abs(expected.mass) @ abs(delta)) / args['dt'][:, None, None]
    drag = abs(expected.damping) @ abs(speed)
    balance = (inertia + drag).reshape(args['force'].shape) + abs(args['force'])
    for name, value, reference in zip(BINDING.writes, actual, expected, strict=True):
        assert value.dtype == reference.dtype == np.float32 and value.shape == reference.shape
        assert np.isfinite(value).all() and np.isfinite(reference).all()
        reference = reference.astype(np.float64)
        scale = balance if name == 'reaction' else abs(reference)
        error = abs(value - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + scale))
        assert ratio.max() <= 1, (name, ratio.max())
    assert actual.next_velocity[fixed].tobytes() == args['prescribed'][fixed].tobytes()
    np.testing.assert_array_equal(actual.reaction[~fixed], 0.)


def _compiled(program, args, folder):
    compiler = compiled.namespace()
    data = program.inputs(**args)
    chunks = []
    for index, batch in enumerate(program.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler['compile_trn2'](program.function, *batch, artifacts_dir=str(artifacts),
                                                simulate_compiled=True)
        counts = compiler['instruction_counts'](artifacts)
        assert Path(neff).stat().st_size and counts['TENSOR_REDUCE'] > 0
        chunks.append(outputs)
    assert len(chunks) == (data.nenv + 128 * program.G - 1) // (128 * program.G)
    return program.unpack(chunks, data.nenv)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [
    ('single', 1), ('none', 7), ('mass', 5), ('stiffness', 8), ('signed', 3), ('free', 4),
    ('masked', 9), ('switch', 7), ('tail', 129),
])
def test_damping(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.fem.material.fem_consistent_damping import kernel as fem
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    reference, tets, args = _frame(case, count)
    group = 2 if case == 'mass' else 1
    for step in range(2 if case == 'switch' else 1):
        if step:
            args['fixed'] = ~args['fixed']
            args['prescribed'] *= -.5
        expected = numpy_ref(reference, tets, **args)
        if level == 'nki':
            with simulator_only():
                if not step:
                    program = fem.build(reference, tets, G=group)
                actual = program.run(**args)
        else:
            if not step:
                program = fem.build(reference, tets, G=group)
            actual = _compiled(program, args, tmp_path / str(step))
        assert 0 < program.sbuf_peak <= CAPACITY
        _check(actual, expected, args)
        if case == 'none':
            for field in (actual.damping, actual.nodal_power, actual.power):
                np.testing.assert_array_equal(field, 0.)
        if case == 'signed':
            assert (actual.nodal_power[:, 0] < 0).all() and (actual.power > 0).all()


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['mass', 'next_velocity', 'reaction'])
def test_nki_rejects_fault(monkeypatch, fault):
    from neuron_sim.fem.material.fem_consistent_damping import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, args = _frame('switch', 7)
    expected = numpy_ref(reference, tets, **args)
    scatter, matvec, emit = fem._scatter, fem._matvec, fem.emit
    mass = None
    calls = 0

    def diagonal_only(cx, matrix, local, tet):
        nonlocal mass
        if mass is None:
            mass = matrix
        if matrix != mass:
            return scatter(cx, matrix, local, tet)
        for index, node in enumerate(tet):
            scatter(cx, matrix, local.rows(3 * index, 3).cols(3 * index, 3), [node])

    def omit_coupling(cx, matrix, vector):
        nonlocal calls
        calls += 1
        result = matvec(cx, matrix, vector)
        if calls == 2:
            cx.issue('fill', result, result, 0.)
        return result

    def no_reaction(cx, *inputs):
        outputs = emit(cx, *inputs)
        cx.issue('fill', outputs[3], outputs[3], 0.)
        return outputs

    if fault == 'mass':
        monkeypatch.setattr(fem, '_scatter', diagonal_only)
    elif fault == 'next_velocity':
        monkeypatch.setattr(fem, '_matvec', omit_coupling)
    else:
        monkeypatch.setattr(fem, 'emit', no_reaction)
    with simulator_only():
        actual = fem.run(reference, tets, **args)
    with pytest.raises(AssertionError, match=fault):
        _check(actual, expected, args)


@pytest.mark.simulator
def test_nki_isolated_free_node():
    from neuron_sim.fem.material.fem_consistent_damping import kernel as fem
    from tests.support.kernel_contract_checks import simulator_only

    reference, tets, args = _frame('switch', 3)
    args['valid'][1, 1] = False
    args['fixed'][1, 4] = False
    with simulator_only(), pytest.raises(ValueError, match='positive definite'):
        fem.run(reference, tets, **args)
