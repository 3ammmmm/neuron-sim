"""Exercise the same Maxwell steps in NKI and in compiled trn2 simulation."""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.thermal.fem_relaxation_heat.reference import fem_relaxation_heat
from neuron_sim.fem.thermal.fem_relaxation_heat.reference import fem_relaxation_heat as numpy_ref
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _reference_check(actual, expected):
    expected = np.broadcast_to(np.asarray(expected, dtype=np.float64), actual.shape)
    error = np.abs(actual.astype(np.float64) - expected)
    bound = 16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected))
    assert np.all(error <= bound), (actual, expected, error / bound)


def _reference_case(dtype, nenv=1):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=dtype)
    current = np.repeat(reference[None], nenv, axis=0)
    current[:, 1, 0] = 2
    return dict(
        reference=reference, tets=np.array([[0, 1, 2, 3]]), current=current,
        previous_strain=np.zeros((nenv, 1, 3, 3), dtype), history=np.zeros((nenv, 1, 1, 3, 3), dtype),
        lame_lambda=np.array([2], dtype), lame_mu=np.array([1], dtype),
        branch_lambda=np.array([[4]], dtype), branch_mu=np.array([[2]], dtype), tau=np.array([[2]], dtype),
        temperature=np.full((nenv, 4), 3, dtype), heat_capacity=2, dt=dtype(1),
    )


def _advance(case):
    result = fem_relaxation_heat(**case)
    case.update(previous_strain=result.strain, history=result.history, temperature=result.temperature)
    return result


def test_instantaneous_step(dtype):
    case = _reference_case(dtype)
    case['dt'] = 0
    result = fem_relaxation_heat(**case)
    np.testing.assert_array_equal(result.equilibrium_energy, 4.5)
    np.testing.assert_array_equal(result.equilibrium_change, 4.5)
    np.testing.assert_array_equal(result.branch_energy, 9)
    np.testing.assert_array_equal(result.branch_work, 9)
    np.testing.assert_array_equal(result.branch_change, 9)
    np.testing.assert_array_equal(result.external_work, 13.5)
    np.testing.assert_array_equal(result.history, 0)
    np.testing.assert_array_equal(result.dissipation, 0)
    np.testing.assert_array_equal(result.nodal_heat, 0)
    np.testing.assert_array_equal(result.temperature, 3)


def test_short_hold(dtype):
    case = _reference_case(dtype)
    case['dt'] = dtype(2**-30)
    case['branch_mu'].fill(2**30)
    result = fem_relaxation_heat(**case)
    lost = 2.25 * (2**30 + 2) * -math.expm1(-2**-30)
    _reference_check(result.dissipation, lost)
    _reference_check(result.temperature, 3 + lost / 2)


def test_constant_strain_frames(dtype):
    case = _reference_case(dtype)
    for frame in range(1, 9):
        result = _advance(case)
        stored = 9 * math.exp(-frame)
        lost = 9 * math.exp(1 - frame) * (1 - math.exp(-1))
        _reference_check(result.history, np.diag([1.5 * (1 - math.exp(-frame / 2)), 0, 0]))
        _reference_check(result.branch_energy, stored)
        _reference_check(result.branch_change, stored if frame == 1 else -lost)
        _reference_check(result.dissipation, lost)
        _reference_check(result.branch_heat, lost)
        _reference_check(result.nodal_heat, lost / 4)
        _reference_check(result.temperature, 3 + (9 - stored) / 2)
        np.testing.assert_array_equal(result.external_work, 13.5 if frame == 1 else 0)
        np.testing.assert_array_equal(result.equilibrium_energy, 4.5)


def test_unload(dtype):
    case = _reference_case(dtype)
    _advance(case)
    case['current'][:] = case['reference']
    result = _advance(case)
    loaded = 9 * (1 - math.exp(-0.5))**2
    _reference_check(result.branch_work, 9 * (1 - 2 * math.exp(-0.5)))
    _reference_check(result.external_work, 4.5 - 18 * math.exp(-0.5))
    _reference_check(result.branch_energy, loaded / math.e)
    _reference_check(result.branch_change, (loaded - 9) / math.e)
    _reference_check(result.dissipation, loaded * (1 - 1 / math.e))
    _reference_check(result.history, np.diag([1.5 * (math.exp(-0.5) - math.exp(-1)), 0, 0]))
    assert np.all(result.external_work < 0) and np.all(result.nodal_heat > 0)
    np.testing.assert_array_equal(result.equilibrium_change, -4.5)


@pytest.mark.parametrize('mode', ['elastic', 'equilibrated', 'no_conversion', 'empty'])
def test_no_heat(dtype, mode):
    case = _reference_case(dtype)
    if mode == 'elastic':
        case['branch_lambda'].fill(0)
        case['branch_mu'].fill(0)
    elif mode == 'equilibrated':
        case['history'][..., 0, 0] = 1.5
        case['previous_strain'][..., 0, 0] = 1.5
    elif mode == 'no_conversion':
        case['heat_fraction'] = 0
    else:
        for name in ('branch_lambda', 'branch_mu', 'tau'):
            case[name] = case[name][:, :0]
        case['history'] = case['history'][:, :, :0]
    result = fem_relaxation_heat(**case)
    if mode == 'no_conversion':
        _reference_check(result.dissipation, 9 * (1 - math.exp(-1)))
    else:
        np.testing.assert_array_equal(result.dissipation, 0)
    np.testing.assert_array_equal(result.equilibrium_energy, 4.5)
    np.testing.assert_array_equal(result.nodal_heat, 0)
    np.testing.assert_array_equal(result.temperature, 3)


def test_branch_partition_and_fixed_heat(dtype):
    case = _reference_case(dtype)
    case.update(branch_lambda=np.array([[4, 0, 2]], dtype), branch_mu=np.array([[2, 1, 0]], dtype),
                tau=np.array([[2, 1, 4]], dtype), history=np.zeros((1, 1, 3, 3, 3), dtype),
                heat_fraction=[0.25, 1, 0], fixed=[True, False, True, False])
    result = fem_relaxation_heat(**case)
    work = np.array([9, 2.25, 2.25])
    stored = work * np.exp([-1, -2, -0.5])
    heat = (work - stored) * [0.25, 1, 0]
    _reference_check(result.branch_work, work)
    _reference_check(result.branch_energy, stored)
    _reference_check(result.dissipation, work - stored)
    _reference_check(result.branch_heat, heat)
    _reference_check(result.nodal_heat, heat.sum() / 4)
    _reference_check(result.fixed_heat, [-heat.sum() / 4, 0, -heat.sum() / 4, 0])
    np.testing.assert_array_equal(result.temperature[:, ::2], 3)
    _reference_check(result.temperature[:, 1::2], 3 + heat.sum() / 2)
    np.testing.assert_array_equal(result.external_work, 18)
    mechanical = result.equilibrium_change + (result.branch_change + result.dissipation).sum(axis=2)
    _reference_check(mechanical, 18)
    absorbed = (result.nodal_capacity * (result.temperature - case['temperature'])).sum(axis=1)
    _reference_check(absorbed - result.fixed_heat.sum(axis=1), heat.sum())


def test_frozen_and_reset(dtype):
    case = _reference_case(dtype, 5)
    case['history'].fill(0.25)
    case['previous_strain'].fill(0.5)
    case['current'][0, 1, 0] = -1
    case['current'][1, 2, 0] = np.nan
    case['current'][2, 3, 2] = 0
    case.update(valid=np.array([[True], [True], [True], [False], [True]]), reset=[False, False, False, True, True])
    result = fem_relaxation_heat(**case)
    np.testing.assert_array_equal(result.active[:, 0], [False, False, False, False, True])
    np.testing.assert_array_equal(result.history[:3], 0.25)
    np.testing.assert_array_equal(result.strain[:3], 0.5)
    np.testing.assert_array_equal(result.history[3], 0)
    np.testing.assert_array_equal(result.strain[3], 0)
    np.testing.assert_array_equal(result.external_work[:4], 0)
    np.testing.assert_array_equal(result.nodal_capacity[:4], 0)
    np.testing.assert_array_equal(result.temperature[:4], 3)
    np.testing.assert_array_equal(result.external_work[4], 13.5)
    _reference_check(result.history[4], np.diag([1.5 * (1 - math.exp(-0.5)), 0, 0]))
    np.testing.assert_array_equal(case['history'], 0.25)
    np.testing.assert_array_equal(case['previous_strain'], 0.5)
    np.testing.assert_array_equal(case['temperature'], 3)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_face_and_balance(dtype, nenv):
    rng = np.random.default_rng(48048)
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, -6], [5, 6, 7]], dtype)
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    current = np.repeat(reference[None], nenv, axis=0)
    current[:, 1:, :] += rng.uniform(-0.25, 0.25, (nenv, 5, 3)).astype(dtype)
    previous = rng.uniform(-0.1, 0.1, (nenv, 2, 3, 3)).astype(dtype)
    previous += previous.swapaxes(-1, -2)
    history = rng.uniform(-0.1, 0.1, (nenv, 2, 2, 3, 3)).astype(dtype)
    history += history.swapaxes(-1, -2)
    temperature = rng.uniform(1, 4, (nenv, 6)).astype(dtype)
    fixed = rng.random((nenv, 6)) < 0.3
    fixed[:, 1] = True
    fixed[:, 2] = False
    tau = np.array([[1, 0.5], [2, 4]], dtype)
    fraction = np.array([[1, 0.5], [0.75, 0.25]], dtype)
    result = fem_relaxation_heat(
        reference, tets, current, previous, history, np.array([1, 2], dtype), np.array([2, 1], dtype),
        np.array([[1, 2], [0, 3]], dtype), np.array([[2, 0], [1, 2]], dtype), tau, temperature, [2, 3],
        0.25, heat_fraction=fraction, fixed=fixed,
    )
    for name, field in result._asdict().items():
        assert field.dtype == (np.bool_ if name == 'active' else dtype)
    assert result.history.shape == history.shape and result.temperature.shape == temperature.shape
    np.testing.assert_array_equal(result.volume, [1, 2])
    np.testing.assert_array_equal(result.active, True)
    np.testing.assert_array_equal(result.nodal_capacity, np.tile([2, 2, 2, 0.5, 1.5, 0], (nenv, 1)))
    np.testing.assert_array_equal(result.temperature[fixed], temperature[fixed])
    np.testing.assert_array_equal(result.temperature[:, 5], temperature[:, 5])
    np.testing.assert_array_equal(result.fixed_heat[~fixed], 0)
    for env in range(nenv):
        source = np.zeros(6)
        for elem, nodes in enumerate(tets):
            volume = (1, 2)[elem]
            edges = current[env, nodes[1:]].astype(float) / np.array([1, 2, (3, -6)[elem]])[:, None]
            strain = (edges @ edges.T - np.eye(3)) / 2
            old = previous[env, elem].astype(float)
            _reference_check(result.strain[env, elem], strain)
            pairs = (((1, 2), (1, 2), (2, 0)), ((2, 1), (0, 1), (3, 2)))[elem]
            work = 0.0
            for index, (bulk, shear) in enumerate(pairs):
                branch = index - 1
                internal = history[env, elem, branch].astype(float) if index else np.zeros((3, 3))
                residual = strain - internal
                initial = old - internal
                stress = bulk * residual.trace() * np.eye(3) + 2 * shear * residual
                initial_stress = bulk * initial.trace() * np.eye(3) + 2 * shear * initial
                jump = volume * np.sum((stress + initial_stress) * (strain - old)) / 2
                work += jump
                energy = volume * np.sum(stress * residual) / 2
                if not index:
                    _reference_check(result.equilibrium_energy[env, elem], energy)
                    _reference_check(result.equilibrium_change[env, elem], jump)
                    continue
                slot = (env, elem, branch)
                decay = math.exp(-0.25 / float(tau[elem, branch]))
                loss = energy * (1 - decay**2)
                heat = loss * float(fraction[elem, branch])
                _reference_check(result.history[slot], strain - decay * residual)
                _reference_check(result.branch_energy[slot], energy * decay**2)
                _reference_check(result.branch_work[slot], jump)
                _reference_check(result.branch_change[slot], jump - loss)
                _reference_check(result.dissipation[slot], loss)
                _reference_check(result.branch_heat[slot], heat)
                for node in nodes:
                    source[node] += heat / 4
            _reference_check(result.external_work[env, elem], work)
        _reference_check(result.nodal_heat[env], source)
        _reference_check(result.fixed_heat[env], -source * fixed[env])
        _reference_check(result.temperature[env], temperature[env].astype(float) + source * ~fixed[env] / [2, 2, 2, 0.5, 1.5, 1])


@pytest.mark.parametrize('name,value', [('dt', -1), ('heat_capacity', 0), ('heat_fraction', 1.1), ('tau', 0)])
def test_invalid_parameters(dtype, name, value):
    case = _reference_case(dtype)
    case[name] = np.array([[value]], dtype) if name == 'tau' else value
    with pytest.raises(ValueError):
        fem_relaxation_heat(**case)


REST = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3], [0, 0, -6], [4, 5, 6]], np.float32)
TETS = np.array([[0, 1, 2, 3], [2, 0, 1, 4]], np.int32)
LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.fem.thermal.fem_relaxation_heat import kernel as device
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    def prepare(tets, branches):
        program = device.build(REST, tets, branches)
        assert program.sbuf_peak <= CAPACITY
        if request.param == 'nki':
            def simulate(**inputs):
                with simulator_only():
                    return program.run(**inputs)
            return simulate

        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        compiler = compiled_support.namespace()['compile_trn2']

        def compiled(*args):
            folder = tmp_path / f'batch-{len(list(tmp_path.iterdir()))}'
            folder.mkdir()
            neff, outputs = compiler(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            return outputs

        monkeypatch.setattr(program, 'simulate_batch', compiled)
        return program.run

    return prepare


def _kernel_case(nenv=1, count=1, branches=1):
    current = np.tile(REST, (nenv, 1, 1))
    current[:, 1, 0] = 2
    return dict(current=current, previous_strain=np.zeros((nenv, count, 3, 3), np.float32),
                history=np.zeros((nenv, count, branches, 3, 3), np.float32),
                lame_lambda=np.array([2, 3], np.float32)[:count], lame_mu=np.array([1, 2], np.float32)[:count],
                branch_lambda=np.array([[4, 0, 2], [1, 3, 4]], np.float32)[:count, :branches],
                branch_mu=np.array([[2, 1, 0], [3, 0, 2]], np.float32)[:count, :branches],
                tau=np.array([[2, 1, 4], [.5, 2, 1]], np.float32)[:count, :branches],
                temperature=np.full((nenv, len(REST)), 3, np.float32), heat_capacity=2, dt=1.)


def _kernel_check(actual, expected, inputs):
    assert actual._fields == expected._fields
    maximum = (0., '', 0)
    for name in expected._fields:
        result, reference = getattr(actual, name), getattr(expected, name)
        assert result.shape == reference.shape and result.dtype == reference.dtype
        if name in ('active', 'volume'):
            np.testing.assert_array_equal(result, reference)
            continue
        if not result.size:
            continue
        assert np.isfinite(result).all(), name
        error = np.abs(result.astype(float) - reference)
        ratio = error / (LIMIT * (1 + np.abs(reference.astype(float))))
        assert (ratio <= 1).all(), (name, ratio.max(), result, reference)
        maximum = max(maximum, (ratio.max(), name, np.unravel_index(ratio.argmax(), ratio.shape)[0]))
    frozen = ~expected.active
    for name in ('strain', 'history'):
        np.testing.assert_array_equal(getattr(actual, name)[frozen], getattr(expected, name)[frozen])
    unchanged = (expected.nodal_heat == 0) | inputs.get('fixed', False)
    np.testing.assert_array_equal(actual.temperature[unchanged], inputs['temperature'][unchanged])
    np.testing.assert_array_equal(actual.nodal_heat[expected.nodal_heat == 0], 0)
    np.testing.assert_array_equal(actual.nodal_capacity[expected.nodal_capacity == 0], 0)


def _step(run, tets, inputs, reference_inputs=None):
    expected = numpy_ref(REST, tets, **(inputs if reference_inputs is None else reference_inputs))
    originals = {key: inputs[key].copy() for key in ('previous_strain', 'history', 'temperature')}
    actual = run(**inputs)
    for key, field in originals.items():
        np.testing.assert_array_equal(inputs[key], field)
    assert not np.shares_memory(actual.history, inputs['history'])
    _kernel_check(actual, expected, inputs)
    return actual, expected


@pytest.mark.parametrize('mode', ['jump', 'hold', 'short', 'insulated', 'equilibrated', 'elastic', 'no_branches'])
def test_source(launch, mode):
    branches = 0 if mode == 'no_branches' else 1
    inputs = _kernel_case(branches=branches)
    if mode == 'jump':
        inputs['dt'] = 0
    elif mode == 'short':
        inputs['dt'] = 2**-30
        inputs['branch_mu'].fill(2**30)
    elif mode == 'insulated':
        inputs['heat_fraction'] = 0
    elif mode == 'equilibrated':
        inputs['history'][..., 0, 0] = 1.5
        inputs['previous_strain'][..., 0, 0] = 1.5
    elif mode == 'elastic':
        inputs['branch_lambda'].fill(0)
        inputs['branch_mu'].fill(0)
    actual, _ = _step(launch(TETS[:1], branches), TETS[:1], inputs)
    if mode == 'hold':
        lost = 9 * -np.expm1(-1.)
        assert abs(actual.dissipation.item() - lost) <= LIMIT * (1 + lost)
        assert abs(actual.temperature[0, 1] - (3 + lost / 2)) <= LIMIT * (4 + lost / 2)
    elif mode == 'short':
        assert actual.dissipation.item() > 2
    else:
        np.testing.assert_array_equal(actual.nodal_heat, 0)
    if mode in ('jump', 'equilibrated'):
        np.testing.assert_array_equal(actual.history, inputs['history'])


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_nodes(launch, nenv):
    inputs = _kernel_case(nenv, 2, 3)
    rng = np.random.default_rng(148)
    inputs['current'][:] = REST + rng.uniform(-.2, .2, inputs['current'].shape)
    for name in ('previous_strain', 'history'):
        tensor = inputs[name]
        tensor[:] = rng.uniform(-.08, .08, tensor.shape)
        tensor += tensor.swapaxes(-2, -1)
    fixed = rng.random((nenv, len(REST))) < .25
    fixed[:, 0] = True
    fixed[:, 1] = False
    inputs.update(heat_capacity=rng.uniform(1, 3, (nenv, 2)), dt=.25, fixed=fixed,
                  heat_fraction=[[1, 0, .25], [.5, .75, 1]])
    actual, _ = _step(launch(TETS, 3), TETS, inputs)
    assert (actual.fixed_heat[:, 0] < 0).all()
    assert (actual.temperature[:, 1] > 3).all()
    if nenv > 128:
        assert not np.array_equal(actual.history[0], actual.history[128])


def test_inactive_and_reset(launch):
    inputs = _kernel_case(7, 2, 2)
    inputs['history'].fill(.125)
    inputs['previous_strain'].fill(.25)
    inputs['current'][0, 3, 2] = -1
    inputs['current'][1, 4, 0] = np.nan
    inputs['current'][2, 1, 0] = 0
    inputs['current'][3, 2, 1] = np.inf
    inputs['valid'] = np.ones((7, 2), bool)
    inputs['valid'][4:6] = False
    inputs['reset'] = np.arange(7) >= 5
    inputs['history'][5:] = np.nan
    actual, _ = _step(launch(TETS, 2), TETS, inputs)
    np.testing.assert_array_equal(actual.history[5], 0)
    np.testing.assert_array_equal(actual.history[4], .125)


@pytest.mark.parametrize('mode', ['constant', 'unload', 'material'])
def test_feedback(launch, mode):
    run = launch(TETS[:1], 2)
    inputs = _kernel_case(7, 1, 2)
    reference = inputs.copy()
    for frame in range(3):
        if frame == 1 and mode == 'unload':
            inputs['current'][:] = REST
        if frame == 1 and mode == 'material':
            inputs['branch_mu'] *= 1.25
            inputs['tau'] *= 2
            inputs['lame_lambda'] *= .5
            inputs.update(dt=.125, heat_fraction=[.5, 0], heat_capacity=3)
            reference.update(dt=.125, heat_fraction=[.5, 0], heat_capacity=3)
        actual, expected = _step(run, TETS[:1], inputs, reference)
        if frame == 1 and mode == 'unload':
            assert (actual.external_work < 0).all()
        if frame and mode == 'constant':
            np.testing.assert_array_equal(actual.external_work, 0)
        for state, result in ((inputs, actual), (reference, expected)):
            state.update(previous_strain=result.strain, history=result.history, temperature=result.temperature)


@pytest.mark.simulator
def test_double_heat_detected(launch, monkeypatch):
    from neuron_sim.fem.thermal.fem_relaxation_heat import kernel as device

    commit = device._commit

    def duplicate(cx, tets, heat, *args):
        cx.issue('add', heat, heat, heat)
        return commit(cx, tets, heat, *args)

    monkeypatch.setattr(device, '_commit', duplicate)
    with pytest.raises(AssertionError, match='nodal_heat'):
        _step(launch(TETS[:1], 1), TETS[:1], _kernel_case())
