"""Closed-form checks for chain refinement and the first compliant sweep.

Both NKI execution levels compare every physical output.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.pbd.scheduling.pbd_dynamic_topology.reference import EdgeHistory
from neuron_sim.pbd.scheduling.pbd_edge_refine.reference import Chain, Refinement, pbd_edge_refine


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def close(actual, expected):
    reference = np.asarray(expected, np.float64)
    error = np.abs(actual.astype(np.float64) - reference)
    bound = 16 * np.finfo(actual.dtype).eps * (np.abs(reference) + 1)
    assert np.all(error <= bound), (actual, reference, error / bound)


def case(dtype, size=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), size, axis=0)

    position = batch([[0, 0, 0], [99]*3, [8, 0, 0], [88]*3, [8, 6, 0]])
    chain = Chain(position, np.zeros_like(position), np.zeros_like(position), batch([.25, 9, .5, 8, 1]),
                  batch([1, 0, 1, 0, 1], bool), batch([[-1, -1], [2, 4], [0, 2], [-1, -1]], int),
                  batch([-1, 7, 42, -1], int), batch([99, 6, 4, 88]), batch([99, 1, .5, 88]),
                  batch([0, 1, 1, 0], bool))
    requests = Refinement(batch([2, 1], int), batch([.25, .75]), batch([[.25, .5], [.25, .5]]),
                          batch([[51, 52], [71, 72]], int), batch([1, 0], bool))
    history = EdgeHistory(batch([42, -1, -1, 7], int),
                          batch([[0, 2], [-1, -1], [-1, -1], [2, 4]], int), batch([-1, 0, 0, 3]))
    return chain, requests, history


def test_series_and_identity(dtype):
    chain, requests, history = case(dtype)
    for array in (*chain, *requests, *history):
        array.flags.writeable = False
    result = pbd_edge_refine(.5, chain, requests, history)
    equal(result.committed, [True])
    equal(result.node_slot, [[1, -1]])
    equal(result.right_slot, [[0, -1]])
    refined = result.refined
    equal(refined.edge_id, [[52, 7, 51, -1]])
    equal(refined.endpoints, [[[1, 2], [2, 4], [0, 1], [-1, -1]]])
    equal(refined.valid, [[1, 1, 1, 0, 1]])
    equal(refined.constraint_valid, [[1, 1, 1, 0]])
    equal(refined.rest_length, [[3, 6, 1, 88]])
    equal(refined.compliance, [[.375, 1, .125, 88]])
    equal(refined.position[0, 1], [2, 0, 0])
    equal(result.migrated, [[-1, 3, -1, 0]])
    equal(result.history.edge_id, refined.edge_id)
    equal(result.history.endpoints, refined.endpoints)
    for array in (*refined, result.migrated, result.predicted_position, *result.state, result.history.multiplier):
        if array.dtype.kind == 'f':
            assert array.dtype == dtype


def test_first_projection_right_before_left(dtype):
    chain, requests, history = case(dtype)
    chain.constraint_valid[:, 1] = False
    result = pbd_edge_refine(.5, chain, requests, history)
    close(result.refined.inv_mass[0, :3], [1/3, .5, 1])
    equal(result.predicted_position[0, :, 0], [0, 2, 8, 0, 8])
    close(result.history.multiplier, [[-1.5, 0, -25/16, 0]])
    close(result.state.position[0, :, 0], [3/16, 63/32, 7.5, 0, 8])
    close(result.state.velocity[0, :, 0], [3/8, -1/16, -1, 0, 0])
    equal(result.state.position[0, :, 1:], [[0, 0]] * 4 + [[6, 0]])


def test_equilibrated_tension(dtype):
    chain, requests, history = case(dtype)
    history.multiplier[:] = [-2, 0, 0, 0]
    result = pbd_edge_refine(.5, chain, requests, history)
    equal(result.state.position, result.predicted_position)
    equal(result.state.velocity, 0)
    equal(result.history.multiplier, [[-2, 0, -2, 0]])


def test_shared_mass_momentum_and_prediction(dtype):
    chain, requests, history = case(dtype)
    requests.enabled[:] = True
    chain.velocity[0, ::2] = [[1, 2, 3], [-3, 2, 1], [5, 4, -1]]
    chain.acceleration[0, 2] = [4, 0, -4]
    result = pbd_edge_refine(.5, chain, requests, history)
    refined = result.refined
    equal(result.node_slot, [[1, 3]])
    equal(result.right_slot, [[0, 3]])
    equal(refined.endpoints, [[[1, 2], [2, 3], [0, 1], [3, 4]]])
    equal(refined.position[0, 3], [8, 4.5, 0])
    equal(refined.rest_length, [[3, 4.5, 1, 1.5]])
    equal(refined.compliance, [[.375, .75, .125, .25]])
    equal(result.migrated, [[-1, 3, -1, 3]])
    mass = 1 / refined.inv_mass[0]
    close(mass, [3, 2, .5, 1, .5])
    close(mass.sum(), 7)
    equal(refined.velocity[0, ::2], chain.velocity[0, ::2])
    equal(refined.velocity[0, 1::2], [[-1, 2, 2], [1, 3, 0]])
    close(mass @ refined.velocity[0], [3, 16, 13])
    equal(result.predicted_position[0, 1::2], [[1.75, 1, .75], [8.75, 6, -.25]])


def test_unequal_donations(dtype):
    chain, requests, history = case(dtype)
    chain.position[0, 0] = [2, -3, 1]
    chain.position[0, 2] = [-1, 4, 6]
    chain.velocity[0, 0] = [2, -1, 3]
    chain.velocity[0, 2] = [-4, 3, 7]
    requests.ratio[0, 0] = .37
    requests.mass_share[0, 0] = [.3, .2]
    refined = pbd_edge_refine(.5, chain, requests, history).refined
    portion = float(requests.ratio[0, 0])
    left, right = requests.mass_share[0, 0].astype(np.float64) * [4, 2]
    close(refined.position[0, 1], [2 - 3 * portion, -3 + 7 * portion, 1 + 5 * portion])
    close(1 / refined.inv_mass[0, :3], [4 - left, left + right, 2 - right])
    momentum = np.array([2 * left - 4 * right, -left + 3 * right, 3 * left + 7 * right])
    close(refined.velocity[0, 1], momentum / (left + right))
    close((1 / refined.inv_mass[0, :3]) @ refined.velocity[0, :3], [0, 2, 26])


def test_fixed_donor_excluded(dtype):
    chain, requests, history = case(dtype)
    chain.inv_mass[:, 0] = 0
    chain.velocity[:, 0] = 20
    chain.velocity[:, 2] = [1, 2, 3]
    requests.mass_share[:, 0, 0] = 0
    result = pbd_edge_refine(.5, chain, requests, history)
    equal(result.committed, True)
    equal(result.refined.inv_mass[0, :3], [0, 1, 1])
    equal(result.refined.velocity[0, 1], [1, 2, 3])
    equal(result.state.position[:, 0], chain.position[:, 0])
    equal(result.state.velocity[:, 0], 0)


@pytest.mark.parametrize('reason', ['duplicate', 'occupied_id', 'same_child', 'missing', 'disabled',
                                    'nodes', 'edges', 'overdraw', 'empty', 'negative', 'fixed', 'ratio', 'nan'])
def test_reference_atomic_rejection(dtype, reason):
    chain, requests, history = case(dtype, 7)
    requests.enabled[:] = True
    chain.velocity[:, 0] = 2
    if reason == 'duplicate':
        requests.parent_slot[3, 1] = 2
    elif reason == 'occupied_id':
        requests.child_id[3, 1, 0] = 42
    elif reason == 'same_child':
        requests.child_id[3, 1, 1] = 51
    elif reason == 'missing':
        requests.parent_slot[3, 1] = 99
    elif reason == 'disabled':
        requests.parent_slot[3, 1] = 0
    elif reason == 'nodes':
        chain.valid[3, 3] = True
    elif reason == 'edges':
        chain.constraint_valid[3, 3] = True
        chain.endpoints[3, 3] = [0, 4]
        chain.edge_id[3, 3] = 90
    elif reason == 'overdraw':
        requests.mass_share[3, 1, 0] = .625
    elif reason == 'empty':
        requests.mass_share[3, 1] = 0
    elif reason == 'negative':
        requests.mass_share[3, 1, 1] = -.25
    elif reason == 'fixed':
        chain.inv_mass[3, 4] = 0
    elif reason == 'ratio':
        requests.ratio[3, 1] = 1
    else:
        requests.ratio[3, 1] = np.nan
    result = pbd_edge_refine(.5, chain, requests, history)
    equal(result.committed, np.arange(7) != 3)
    equal(result.node_slot[3], -1)
    equal(result.right_slot[3], -1)
    for output, original in ((result.refined, chain), (result.state, chain), (result.history, history)):
        for actual, expected in zip(output, original, strict=True):
            equal(actual[3], expected[3])
    equal(result.predicted_position[3], chain.position[3])
    equal(result.state.edge_id[result.committed], np.tile([52, 71, 51, 72], (6, 1)))


def test_reference_mixed_129(dtype):
    chain, requests, history = case(dtype, 129)
    index = np.arange(129)
    history.multiplier[:, 0] = -index
    history.multiplier[:, 3] = index + 10
    requests.ratio[:, 0] = np.linspace(.1, .9, 129)
    requests.enabled[1::3, 1] = True
    requests.parent_slot[1::3, 1] = 2
    history.endpoints[2::3, 0] = [2, 0]
    result = pbd_edge_refine(.5, chain, requests, history)
    good = index % 3 != 1
    equal(result.committed, good)
    equal(result.migrated[good, 1], index[good] + 10)
    for slot in (0, 2):
        equal(result.migrated[good, slot], np.where(index[good] % 3 == 0, -index[good], 0))
    portion = requests.ratio[good, 0].astype(np.float64)
    close(result.refined.position[good, 1, 0], 8 * portion)
    close(result.refined.rest_length[good, 0], 4 * (1 - portion))
    close(result.refined.compliance[good, 2], .5 * portion)
    equal(result.state.position[~good], chain.position[~good])


def test_cold_then_refine_again(dtype):
    chain, requests, _ = case(dtype)
    first = pbd_edge_refine(.5, chain, requests)
    equal(first.migrated, 0)
    requests.parent_slot[:, 0] = 0
    requests.child_id[:, 0] = [81, 82]
    second = pbd_edge_refine(.5, first.state, requests, first.history)
    equal(second.state.edge_id, [[81, 7, 51, 82]])
    equal(second.state.endpoints, [[[1, 3], [2, 4], [0, 1], [3, 2]]])
    equal(second.migrated, first.history.multiplier[:, [0, 1, 2, 0]])
    equal(second.refined.rest_length, [[.75, 6, 1, 2.25]])


def test_no_requests_still_advances(dtype):
    chain, requests, history = case(dtype)
    requests = Refinement(*(array[:, :0] for array in requests))
    history.edge_id[0, 3] = 99
    result = pbd_edge_refine(.5, chain, requests, history)
    equal(result.committed, True)
    equal(result.migrated, [[0, 0, -1, 0]])
    close(result.history.multiplier[0, 2], -1 - 2/2.75)
    close(result.state.position[0, 0, 0], .5/2.75)


def _check(actual, expected, timestep, steps):
    groups = [('step', ('committed', 'node_slot', 'right_slot', 'migrated', 'predicted_position'), actual, expected)]
    for group in ('refined', 'state', 'history'):
        reference = getattr(expected, group)
        groups.append((group, reference._fields, getattr(actual, group), reference))
    worst = 0.
    for group, names, result, reference in groups:
        for name in names:
            value, target = getattr(result, name), getattr(reference, name)
            assert value.shape == target.shape
            if target.dtype.kind != 'f':
                np.testing.assert_array_equal(value, target, err_msg=name)
                continue
            assert value.dtype == target.dtype == np.float32
            failed = ~expected.committed
            assert value[failed].tobytes() == target[failed].tobytes(), name
            finite = np.isfinite(target)
            np.testing.assert_array_equal(np.isfinite(value), finite)
            np.testing.assert_array_equal(value[~finite], target[~finite])
            scale = 1 + np.abs(target.astype(float))
            if group == 'state' and name == 'velocity':
                scale = steps * (1 + (abs(expected.state.position.astype(float))
                                      + abs(expected.refined.position.astype(float))) / timestep)
            error = abs(value[finite].astype(float) - target[finite])
            ratio = error / (16 * np.finfo(np.float32).eps * scale[finite])
            worst = max(worst, ratio.max(initial=0.))
            assert worst <= 1, (group, name, worst)
    fixed = ~expected.refined.valid | (expected.refined.inv_mass == 0)
    for name in ('predicted_position', 'position', 'velocity'):
        result, reference = (actual, expected) if name == 'predicted_position' else (actual.state, expected.state)
        assert getattr(result, name)[fixed].tobytes() == getattr(reference, name)[fixed].tobytes()


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.pbd.scheduling.pbd_edge_refine import kernel

    if request.param == 'trn2':
        monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        monkeypatch.setenv('NKI_LNC1_SHARED_HBM', '0')
        from tests.support.compiled import compile_trn2

    def execute(chain, edits, history=None, timestep=.5, prior=None):
        steps = 1 if prior is None else 2
        expected = pbd_edge_refine(timestep, chain if prior is None else prior.state, edits,
                                   history if prior is None else prior.history)
        model, data = kernel.prepare(timestep, chain, edits, history)
        leaf = kernel.build(model)
        assert leaf.sbuf_peak <= 212984
        batches = []
        for index, args in enumerate(leaf.batches(data)):
            if request.param == 'nki':
                outputs = leaf.simulate_batch(*args)
            else:
                folder = tmp_path / f'{steps}-{index}'
                folder.mkdir()
                neff, outputs = compile_trn2(leaf.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
                assert Path(neff).stat().st_size > 0
            assert len(outputs) == 20
            for offset in (0, 7, 12):
                assert np.isin(outputs[offset], [0, 1]).all()
            for offset, field in enumerate(outputs):
                integer = offset in (0, 1, 2, 7, 8, 9, 12, 17, 18)
                assert field.dtype == (np.int32 if integer else np.float32)
            batches.append(outputs)
        assert len(batches) == (len(chain.valid) + 127) // 128
        result = kernel.unpack(chain, edits, batches)
        _check(result, expected, timestep, steps)
        return result, expected

    return execute


def test_shared_momentum(run):
    chain, edits, history = case(np.float32, 7)
    edits.enabled[:] = True
    chain.velocity[:, ::2] = [[1, 2, 3], [-3, 2, 1], [5, 4, -1]]
    chain.acceleration[:, 2] = [4, 0, -4]
    edits.mass_share[1::2, 0] = [.125, .375]
    edits.parent_slot[2::3] = [1, 2]
    result, _ = run(chain, edits, history)
    np.testing.assert_array_equal(result.node_slot[0], [1, 3])
    np.testing.assert_array_equal(result.right_slot[0], [0, 3])


def test_kernel_mixed_129(run):
    chain, edits, history = case(np.float32, 129)
    edits.ratio[:, 0] = np.linspace(.1, .9, 129)
    history.multiplier[:, 0] = np.linspace(-2, 1, 129)
    history.endpoints[2::3, 0] = [2, 0]
    edits.enabled[1::3, 1] = True
    edits.parent_slot[1::3, 1] = 2
    chain.valid[::5, 1] = True
    edits.enabled[3::7] = [False, True]
    run(chain, edits, history)


def test_fixed_and_coincident(run):
    chain, edits, history = case(np.float32, 5)
    chain.inv_mass[:, 0] = 0
    chain.velocity[:, 0] = 20
    edits.mass_share[:4, 0, 0] = 0
    chain.position[1, 2] = 0
    chain.inv_mass[2, 4] = chain.inv_mass[2, 2] = 0
    edits.enabled[2] = False
    result, _ = run(chain, edits, history)
    np.testing.assert_array_equal(result.committed, [1, 1, 1, 1, 0])
    np.testing.assert_array_equal(result.history.multiplier[2], result.migrated[2])


def test_kernel_atomic_rejection(run):
    chain, edits, history = case(np.float32, 15)
    edits.enabled[:] = True
    chain.velocity[:, 0] = 2
    edits.parent_slot[0, 1] = 2
    edits.child_id[1, 1, 0] = 42
    edits.child_id[2, 1, 1] = 51
    edits.parent_slot[3, 1] = 99
    edits.parent_slot[4, 1] = 0
    chain.valid[5, 3] = True
    chain.constraint_valid[6, 3] = True
    chain.endpoints[6, 3] = [0, 4]
    chain.edge_id[6, 3] = 90
    edits.mass_share[7, 1, 0] = .5
    edits.mass_share[8, 1] = 0
    edits.mass_share[9, 1, 1] = -.25
    chain.inv_mass[10, 4] = 0
    edits.ratio[11, 1] = 1
    edits.ratio[12, 1] = np.nan
    edits.child_id[13, 1, 0] = -1
    result, _ = run(chain, edits, history)
    np.testing.assert_array_equal(result.committed, np.arange(15) == 14)


def test_cold_two_frames(run):
    chain, edits, _ = case(np.float32)
    first, expected = run(chain, edits)
    edits.parent_slot[:, 0] = 0
    edits.child_id[:, 0] = [81, 82]
    second, _ = run(first.state, edits, first.history, prior=expected)
    np.testing.assert_array_equal(second.state.edge_id, [[81, 7, 51, 82]])
    np.testing.assert_array_equal(second.migrated, first.history.multiplier[:, [0, 1, 2, 0]])


def test_empty_requests(run):
    chain, edits, history = case(np.float32, 3)
    history.edge_id[0, 3] = 99
    run(chain, Refinement(*(field[:, :0] for field in edits)), history)


def test_exact_ids_and_masked_garbage(run):
    chain, edits, history = case(np.float32, 4)
    chain.edge_id[:, 2] = history.edge_id[:, 0] = 2**27
    history.edge_id[2, 0] += 1
    edits.child_id[:, 0] = [2**27 + 1, 2**27 + 2]
    edits.child_id[1, 0, 1] = 2**27
    edits.mass_share[:, 1] = np.nan
    edits.parent_slot[:, 1] = -3
    chain.position[:, 3] = np.nan
    run(chain, edits, history)


def test_smaller_capacity_and_cold_rollback(run):
    chain, edits, _ = case(np.float32, 3)
    chain = Chain(*(field[:, :3] for field in chain))
    chain.constraint_valid[:, 1] = False
    edits = Refinement(*(field[:, :1] for field in edits))
    edits.ratio[1, 0] = 0
    edits.enabled[2] = False
    run(chain, edits, timestep=.25)


def test_zero_edge_capacity(run):
    chain, edits, _ = case(np.float32, 2)
    chain = Chain(*chain[:5], *(field[:, :0] for field in chain[5:]))
    edits.enabled[1] = False
    chain.velocity[:, 2] = [1., 2., 3.]
    result, _ = run(chain, edits)
    np.testing.assert_array_equal(result.committed, [False, True])
