"""Independent material ledgers and closed-form distance steps, and the same material ledgers and XPBD frames
run through both NKI execution levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.pbd.boundary.pbd_mass_transfer.reference import pbd_mass_transfer
from neuron_sim.pbd.boundary.pbd_mass_transfer.reference import pbd_mass_transfer as reference


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _case(dtype, masses, transfers=(), edges=(), count=1):
    mass = np.tile(np.array(masses, dtype), (count, 1))
    vectors = np.zeros((*mass.shape, 3), dtype)
    return dict(timestep=1, position=vectors.copy(), velocity=vectors.copy(), acceleration=vectors.copy(),
                mass=mass, fixed=np.zeros_like(mass, bool), valid=np.ones_like(mass, bool),
                transfers=np.array(transfers, int).reshape(-1, 2), requested=np.ones((count, len(transfers)), dtype),
                request_valid=np.ones((count, len(transfers)), bool), endpoints=np.array(edges, int).reshape(-1, 2),
                rest_length=np.ones((count, len(edges)), dtype), compliance=np.zeros((count, len(edges)), dtype),
                constraint_valid=np.ones((count, len(edges)), bool), iterations=1)


def _reference_check(actual, expected):
    reference = np.asarray(expected, np.float64)
    assert actual.shape == reference.shape
    ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(actual.dtype).eps * (1 + abs(reference)))
    peak = ratio.max(initial=0)
    assert peak <= 1, peak
    return peak


def _ledger(case):
    mass = case['mass'].astype(float)
    velocity = case['velocity'].astype(float)
    velocity[case['fixed']] = 0
    amounts = np.zeros_like(case['requested'], float)
    carried = np.zeros((*amounts.shape, 3))
    balance = np.zeros_like(mass)
    momentum = np.zeros_like(velocity)
    for env, requests in enumerate(case['requested'].astype(float)):
        for node, stock in enumerate(mass[env]):
            slots = [slot for slot, (source, target) in enumerate(case['transfers'])
                     if source == node and source != target and case['request_valid'][env, slot]]
            demand = sum(requests[slot] for slot in slots)
            retained = stock - min(stock, demand)
            balance[env, node] += retained
            momentum[env, node] += retained * velocity[env, node]
            if not demand:
                continue
            for slot in slots:
                target = case['transfers'][slot, 1]
                amount = min(stock, demand) * requests[slot] / demand
                amounts[env, slot] = amount
                carried[env, slot] = amount * velocity[env, node]
                balance[env, target] += amount
                momentum[env, target] += carried[env, slot]
    support = np.where(case['fixed'][..., None], momentum, 0)
    speed = np.zeros_like(momentum)
    moving = (balance > 0) & ~case['fixed']
    speed[moving] = momentum[moving] / balance[moving, None]
    return amounts, carried, balance, speed, support


@pytest.mark.parametrize('count', [1, 7, 129])
def test_ledger(dtype, count):
    case = _case(dtype, [3, 1, 2, 0, 4], [(0, 1), (0, 2), (2, 0), (1, 3), (3, 4), (4, 1), (0, 1)], count=count)
    rng = np.random.default_rng(630)
    case['requested'][:] = rng.integers(0, 17, size=(count, 7)) / 4
    case['request_valid'][:] = rng.random((count, 7)) > .2
    case['velocity'][:] = rng.uniform(-1, 1, (count, 5, 3))
    case['fixed'][::3, 1] = True
    expected = _ledger(case)
    for array in case.values():
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    result = pbd_mass_transfer(**case)
    peak = max(_reference_check(actual, ref) for actual, ref in zip(result[:5], expected, strict=True))
    for actual in (result.predicted_position, result.position, result.velocity):
        peak = max(peak, _reference_check(actual, expected[3]))
    assert all(array.dtype == dtype for array in result[:-1])
    np.testing.assert_array_equal(result.velocity[case['fixed']], 0)


def test_cycle_no_forwarding(dtype):
    case = _case(dtype, [4, 1, 2], [(0, 1), (1, 2), (2, 0)])
    case['requested'][:] = [3, 4, 2]
    case['velocity'][0] = np.eye(3)
    result = pbd_mass_transfer(**case)
    np.testing.assert_array_equal(result.transferred, [[3, 1, 2]])
    np.testing.assert_array_equal(result.mass, [[3, 3, 1]])
    _reference_check(result.velocity, [[[1/3, 0, 2/3], [1, 0, 0], [0, 1, 0]]])
    np.testing.assert_array_equal(result.transported_momentum[0], np.diag([3, 1, 2]))


@pytest.mark.parametrize('iterations', [0, 1, 5])
def test_single_debit(dtype, iterations):
    case = _case(dtype, [8, 0, 0], [(0, 1), (0, 2), (0, 1)], [(0, 1), (1, 2)])
    case['position'][0, :, 0] = [0, 2, 4]
    case['requested'][:] = [1, 2, 1]
    case['iterations'] = iterations
    result = pbd_mass_transfer(**case)
    np.testing.assert_array_equal(result.mass, [[4, 2, 2]])
    np.testing.assert_array_equal(result.history.inv_mass, [[.25, .5, .5]])
    np.testing.assert_array_equal(result.history.valid, iterations > 0)
    case['requested'] *= 3
    limited = pbd_mass_transfer(**case)
    np.testing.assert_array_equal(limited.transferred, [[2, 4, 2]])
    np.testing.assert_array_equal(limited.mass, [[0, 4, 4]])
    np.testing.assert_array_equal(limited.history.valid, [[False, iterations > 0]])


def test_empty_and_inactive(dtype):
    case = _case(dtype, [1, 0, 2, np.nan], [(0, 1), (1, 2), (0, 0), (0, 2), (2, 3)], [(0, 1), (1, 3)])
    case['valid'][0, 3] = False
    case['request_valid'][0, 3] = False
    case['requested'][:] = [1, 5, 7, np.nan, np.nan]
    case['position'][0, :, 0] = [4, 6, 9, np.nan]
    case['velocity'][0, :, 0] = [2, np.nan, 0, np.nan]
    case['acceleration'][0, :, 0] = [10, 1, 0, np.nan]
    result = pbd_mass_transfer(**case)
    np.testing.assert_array_equal(result.transferred, [[1, 0, 0, 0, 0]])
    np.testing.assert_array_equal(result.mass, [[0, 1, 2, 0]])
    np.testing.assert_array_equal(result.position[..., 0], [[4, 9, 9, 0]])
    np.testing.assert_array_equal(result.velocity[..., 0], [[0, 3, 0, 0]])
    np.testing.assert_array_equal(result.history.valid, False)


@pytest.mark.parametrize('fixed', [False, True])
@pytest.mark.parametrize('iterations', [1, 4])
def test_pair(dtype, fixed, iterations):
    case = _case(dtype, [3, 1], [(0, 1)], [(0, 1)])
    case.update(timestep=.5, iterations=iterations)
    case['fixed'][0, 1] = fixed
    case['velocity'][0, :, 0] = [1, -1]
    case['position'][0, 1, 0] = 4
    case['compliance'][:] = .25
    result = pbd_mass_transfer(**case)
    load = 2.5 / (1.5 if fixed else 2)
    np.testing.assert_array_equal(result.predicted_position[..., 0], [[.5, 4]])
    _reference_check(result.history.multiplier, [[-load]])
    _reference_check(result.position[..., 0], [[.5 + .5*load, 4 if fixed else 4 - .5*load]])
    _reference_check(result.velocity[..., 0], [[1 + load, 0 if fixed else -load]])
    np.testing.assert_array_equal(result.transfer_impulse[..., 0], [[0, int(fixed)]])
    _reference_check(result.projection_impulse[..., 0], [[0, -2*load if fixed else 0]])
    if fixed:
        np.testing.assert_array_equal(result.position[:, 1], case['position'][:, 1])
        np.testing.assert_array_equal(result.velocity[:, 1], 0)


def test_fixed_source_and_singular_pairs(dtype):
    case = _case(dtype, [2, 1, 1, 1], [(0, 2)], [(0, 1), (2, 3)])
    case['fixed'][0, :2] = True
    case['velocity'][0, 0] = 42
    case['position'][0, 1, 0] = 3
    result = pbd_mass_transfer(**case)
    np.testing.assert_array_equal(result.mass, [[1, 1, 2, 1]])
    np.testing.assert_array_equal(result.position, case['position'])
    np.testing.assert_array_equal(result.velocity, 0)
    np.testing.assert_array_equal(result.history.valid, False)
    np.testing.assert_array_equal(result.history.multiplier, 0)


def test_local_history(dtype):
    case = _case(dtype, [1, 1, 1, 1], [(0, 1)], [(0, 1), (2, 3)], 7)
    case['position'][..., 0] = [0, 3, 6, 9]
    case['request_valid'][:] = False
    case['compliance'][:] = 2
    previous = pbd_mass_transfer(**case).history
    np.testing.assert_array_equal(previous.multiplier, -.5)
    case['request_valid'][0, 0] = True
    case['requested'][0, 0] = .5
    case['fixed'][1, 2] = True
    case['constraint_valid'][2, 0] = False
    case['compliance'][3, 0] = 1
    case['rest_length'][4, 1] = 2
    case['timestep'] = .5
    reset = np.zeros((7, 4), bool)
    reset[5, 1] = True
    result = pbd_mass_transfer(**case, history=previous, reset=reset)
    expected = np.full((7, 2), -.125)
    expected[np.arange(6), [0, 1, 0, 0, 1, 0]] = 0
    np.testing.assert_array_equal(result.initial_multiplier, expected)
    np.testing.assert_array_equal(previous.multiplier, -.5)
    case['constraint_valid'][:] = True
    follow = pbd_mass_transfer(**case, history=result.history, reset=np.arange(7) == 6)
    np.testing.assert_array_equal(follow.initial_multiplier[6], 0)
    assert follow.initial_multiplier[2, 0] == 0
    assert follow.initial_multiplier[2, 1] != 0


def test_warm_displacement_and_sweeps(dtype):
    case = _case(dtype, [1, 1, 1], edges=[(0, 1), (1, 2)])
    case['position'][..., 0] = [0, 3, 6]
    first = pbd_mass_transfer(**case)
    np.testing.assert_array_equal(first.position[..., 0], [[1, 3.5, 4.5]])
    warm = pbd_mass_transfer(**case, history=first.history)
    case['iterations'] = 2
    cold = pbd_mass_transfer(**case)
    for result in (warm, cold):
        np.testing.assert_array_equal(result.position[..., 0], [[1.75, 3.125, 4.125]])
        np.testing.assert_array_equal(result.history.multiplier, [[-1.75, -1.875]])
        np.testing.assert_array_equal(result.velocity.sum(axis=1), 0)


def test_support_under_constant_load(dtype):
    case = _case(dtype, [1, 1], edges=[(0, 1)])
    case['fixed'][0, 0] = True
    case['position'][0, 1, 0] = 2
    case['acceleration'][0, 1, 0] = 1
    case['compliance'][:] = 1
    previous = pbd_mass_transfer(**case).history
    case['timestep'] = .5
    warm = pbd_mass_transfer(**case, history=previous)
    np.testing.assert_array_equal(warm.initial_multiplier, [[-.25]])
    np.testing.assert_array_equal(warm.position, case['position'])
    np.testing.assert_array_equal(warm.velocity, 0)
    np.testing.assert_array_equal(warm.projection_impulse[..., 0], [[.5, 0]])
    case['iterations'] = 0
    free = pbd_mass_transfer(**case, history=warm.history)
    np.testing.assert_array_equal(free.initial_multiplier, 0)
    np.testing.assert_array_equal(free.projection_impulse, 0)
    np.testing.assert_array_equal(free.velocity[..., 0], [[0, .5]])
    np.testing.assert_array_equal(free.history.valid, False)


def test_closed_system(dtype):
    case = _case(dtype, [3, 2, 1], [(0, 1), (1, 2), (2, 0)], [(0, 1), (1, 2), (2, 0)], 129)
    rng = np.random.default_rng(63)
    case['position'][:] = rng.uniform(-1, 1, (129, 3, 3))
    case['velocity'][:] = rng.uniform(-1, 1, (129, 3, 3))
    case['requested'][:] = rng.uniform(0, 1, (129, 3))
    case['compliance'][:] = [.5, 1, 2]
    case['iterations'] = 3
    result = pbd_mass_transfer(**case)
    before = case['mass'].astype(float)[..., None] * case['velocity']
    after = result.mass.astype(float)[..., None] * result.velocity
    error = abs(after.sum(axis=1) - before.sum(axis=1))
    bound = 16 * np.finfo(dtype).eps * 3 * (1 + abs(before).sum(axis=1))
    peak = (error / bound).max()
    assert peak <= 1
    _reference_check(result.mass.sum(axis=1), case['mass'].sum(axis=1))
    np.testing.assert_array_equal(result.transfer_impulse, 0)
    np.testing.assert_array_equal(result.projection_impulse, 0)


@pytest.mark.parametrize('key', ['mass', 'requested', 'compliance', 'timestep', 'iterations'])
def test_invalid(key):
    case = _case(np.float64, [1, 1], [(0, 1)], [(0, 1)])
    case['requested'][:] = .5
    if key in ('timestep', 'iterations'):
        case[key] = -1
    else:
        case[key][0, 0] = -1
    with pytest.raises(ValueError):
        pbd_mass_transfer(**case)


def _kernel_check(data, actual, expected):
    for result, ref in ((actual, expected), (actual.history, expected.history)):
        for name in ref._fields:
            if name == 'history':
                continue
            got, want = getattr(result, name), getattr(ref, name)
            assert got.shape == want.shape and got.dtype == want.dtype, name
            if want.dtype != np.float32 or name in ('timestep', 'rest_length', 'compliance'):
                assert got.tobytes() == want.tobytes(), name
                continue
            np.testing.assert_array_equal(np.isfinite(got), np.isfinite(want))
            finite = np.isfinite(want)
            np.testing.assert_array_equal(got[~finite], want[~finite])
            values = want[finite].astype(float)
            ratio = abs(got[finite].astype(float) - values) / (16 * np.finfo(np.float32).eps * (1 + abs(values)))
            worst = ratio.max(initial=0.)
            assert worst <= 1, (name, worst)
    stationary = expected.history.inv_mass == 0
    for name in ('position', 'predicted_position', 'velocity', 'inherited_velocity'):
        assert getattr(actual, name)[stationary].tobytes() == getattr(expected, name)[stationary].tobytes(), name
    for name in ('transfer_impulse', 'projection_impulse'):
        free = ~data['fixed']
        assert getattr(actual, name)[free].tobytes() == getattr(expected, name)[free].tobytes(), name
    silent = expected.transferred == 0
    for name in ('transferred', 'transported_momentum'):
        assert getattr(actual, name)[silent].tobytes() == getattr(expected, name)[silent].tobytes(), name
    for got, want in ((actual.history.multiplier, expected.history.multiplier),
                      (actual.initial_multiplier, expected.initial_multiplier)):
        assert got[want == 0].tobytes() == want[want == 0].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.boundary.pbd_mass_transfer import kernel as transfer

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(data, kernel=None, reference_data=None):
        expected = reference(**(data if reference_data is None else reference_data))
        model, packed = transfer.prepare(**data)
        if kernel is None:
            kernel = transfer.build(model)
        assert kernel.sbuf_peak <= 212984
        batches = []
        for args in kernel.batches(packed):
            if request.param == 'nki':
                result = kernel.simulate_batch(*args)
            else:
                folder = tmp_path / str(len(list(tmp_path.iterdir())))
                folder.mkdir()
                neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            assert len(result) == len(kernel.writes)
            assert all(field.shape[:2] == (128, 1) for field in result)
            for name, field in zip(kernel.writes, result, strict=True):
                if name in ('solved', 'enabled', 'active'):
                    assert field.dtype == np.int32 and ((field == 0) | (field == 1)).all()
            batches.append(result)
        assert len(batches) == (packed.nenv + 127) // 128
        source, target = data['transfers'].T
        enabled = data['request_valid'] & data['valid'][:, source] & data['valid'][:, target] & (source != target)
        active = data['constraint_valid'] & (expected.mass[:, data['endpoints']] > 0).all(axis=2)
        for name, mask in (('enabled', enabled), ('active', active)):
            physical = np.concatenate([batch[kernel.writes.index(name)] for batch in batches])
            np.testing.assert_array_equal(physical[:packed.nenv, 0, :mask.shape[1], 0], mask)
        actual = transfer.unpack(packed, batches)
        _kernel_check(data, actual, expected)
        return actual, expected, kernel

    return execute


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_budget_cycle(run, envs):
    data = _case(np.float32, [3, 1, 2, 0, 4], [(0, 1), (0, 2), (2, 0), (1, 3), (3, 4), (4, 1), (0, 1), (0, 0)],
                 count=envs)
    rng = np.random.default_rng(163)
    data['requested'][:] = rng.uniform(0, 4, data['requested'].shape)
    data['requested'][0] = [3, 2, 1, 1, 4, 2, 1, np.nan]
    data['velocity'][:] = rng.uniform(-1, 1, data['velocity'].shape)
    data['fixed'][::3, 1] = True
    data['valid'][1::4, 4] = False
    data['mass'][~data['valid']] = np.nan
    data['request_valid'][2::3, 1] = False
    data['requested'][~data['request_valid']] = np.nan
    data['iterations'] = 0
    result, _, _ = run(data)
    np.testing.assert_array_equal(result.transferred[0], [1.5, 1, 1, 1, 0, 2, .5, 0])
    np.testing.assert_array_equal(result.mass[0], [1, 4, 2, 1, 2])


def _chain(envs):
    data = _case(np.float32, [2, 1, 2, 3, 0], [(2, 3), (3, 2), (0, 4), (4, 0)], [(0, 1), (1, 2), (2, 3)], envs)
    data.update(timestep=.5, iterations=2)
    data['requested'][:] = [.5, 0, .25, 0]
    data['fixed'][:, 0] = True
    data['position'][:, :, 0] = [-0., 1.5, 2.25, 3.5, 4]
    data['position'][:, 1, 1] = .25
    data['compliance'][:] = [.125, .25, .0625]
    data['velocity'][:, 2, 2] = .25
    data['acceleration'][:, 1, 1] = -.125
    data['velocity'][:, 3, 0] = np.linspace(-.5, .5, envs)
    return data


def test_reversed_flow(run):
    data = _chain(7)
    first, reference_state, kernel = run(data)
    data['requested'][:] = [0, .5, 0, .25]
    data['reset'] = np.zeros_like(data['valid'])
    data['reset'][1, 1] = True
    data['rest_length'][2, 0] = .75
    data['compliance'][3, 0] = 0
    data['constraint_valid'][4, 0] = False
    data['reset'][5, 3] = True
    data['timestep'] = .75

    def advance(state):
        return dict(data, mass=state.mass, position=state.position, velocity=state.velocity, history=state.history)

    second, _, _ = run(advance(first), kernel, advance(reference_state))
    assert (second.initial_multiplier[[0, 5, 6], 0] != 0).all()
    assert not second.initial_multiplier[1:5, 0].any()
    assert not second.initial_multiplier[:, 1:].any()
    np.testing.assert_array_equal(second.mass, data['mass'])


def test_tail_support(run):
    data = _chain(129)
    data['requested'][::2, 1] = .125
    data['valid'][1::3, 3] = False
    data['position'][~data['valid']] = np.nan
    data['constraint_valid'][2::4, 1] = False
    data['compliance'][~data['constraint_valid']] = np.nan
    data['fixed'][-1, 2] = True
    result, _, _ = run(data)
    assert result.transfer_impulse[-1, 2, 0] != 0
    assert result.projection_impulse[-1, 0, 0] != 0


def test_unusable_and_rebound(run):
    data = _case(np.float32, [1, 1, 1, 0, 1], edges=[(0, 1), (1, 2), (2, 3), (2, 4)], count=7)
    data['fixed'][:, :2] = True
    data['position'][:, 0, 0] = -1
    data['position'][:, 4, 0] = 2
    data['compliance'][:, 3] = .5
    history = reference(**data).history
    data['history'] = history._replace(endpoints=history.endpoints[:, ::-1])
    data['reset'] = np.arange(7) % 2 == 0
    result, _, _ = run(data)
    assert not result.initial_multiplier.any()
    assert not result.history.valid[:, :3].any()
    assert result.history.valid[:, 3].all()


def test_zero_sweeps(run):
    data = _chain(1)
    data['history'] = reference(**data).history
    assert data['history'].multiplier.any()
    data['iterations'] = 0
    result, _, _ = run(data)
    assert not result.initial_multiplier.any() and not result.history.valid.any()
    assert result.position.tobytes() == result.predicted_position.tobytes()


@pytest.mark.simulator
def test_nki_entry_and_empty_tables():
    from neuron_sim.pbd.boundary.pbd_mass_transfer import kernel as transfer

    data = _case(np.float32, [0, 1], count=7)
    _kernel_check(data, transfer.pbd_mass_transfer(**data), reference(**data))
    data['mass'] = data['mass'].astype(np.float64)
    with pytest.raises(TypeError):
        transfer.pbd_mass_transfer(**data)
