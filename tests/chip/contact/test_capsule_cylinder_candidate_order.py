"""Directed edge generation and the live capsule-cylinder batches."""

import copy

import numpy as np
import pytest

from tests.chip.contact import test_narrowphase_capsule_cylinder as capture

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module')
def record():
    return capture.capture_current()


@pytest.mark.simulator
def test_directed_edge_order():
    """Compare the compressed run state with literal crossing/next emission."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.contact.narrowphase import capsule_cylinder_candidate_order as order
    from neuron_sim.runtime import conv as _conv
    context = _conv.Context(1)
    lower, upper = context.temp(1, 16), context.temp(1, 16)
    head = order._edge_order(order.native._Geometry(context), lower, upper, 1.)
    shapes, ops, result = tuple(context.shapes), tuple(context.ops), head.slot

    @nki.jit
    def kernel(low, high):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=low)
        nisa.dma_copy(dst=slots[1], src=high)
        order.execute_ops(slots, ops)
        output = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[result])
        return output

    rng = np.random.default_rng(149)
    planes = rng.uniform(-1, 1, (128, 16)).astype(np.float32)
    planes[:3] = 0
    planes[1, 5] = .25
    planes[2, 5] = -.25
    low = np.where(planes < 0, planes, -1.)
    high = np.where(planes > 0, planes, 1.)
    expected = []
    for lows, highs in zip(low, high, strict=True):
        polygon = [-1., 1.]
        for left, right in zip(lows, highs, strict=True):
            clipped = []
            for start, end in zip(polygon, polygon[1:] + polygon[:1], strict=True):
                if (left <= start <= right) != (left <= end <= right):
                    clipped.append(left if left > -1 else right)
                if left <= end <= right:
                    clipped.append(end)
            polygon = clipped
        expected.append(polygon[0] == max(polygon))
    assert set(expected) == {True, False}
    actual = nki.simulate(kernel)(low.reshape(shapes[0]), high.reshape(shapes[1]))
    np.testing.assert_array_equal(actual.ravel(), expected)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('env', capture.ENVIRONMENTS)
def test_live_batch(record, env):
    assert record['plan']['nenv'] == 128
    assert record['plan']['seed'] == record['plan']['group'] == 0
    original, = [row for row in record['base']['samples'] if row['env'] == env]
    assert original['index'] == env
    assert original['geom'] == {32: [6, 13], 91: [11, 8]}[env]
    for backend in ('chip', 'nki', 'trn2'):
        slots = sorted(original['c32'][backend]['slots'])
        assert len(slots) == 2 and slots[0][1] < slots[1][1]
    scan = [row for row in record['scan']['samples'] if row['env'] == env]
    assert len(scan) == 50
    for row in [original, *scan]:
        assert row['c64']['reference64']['ok'] and row['c32']['reference32']['ok']
        for backend in ('chip', 'nki', 'trn2'):
            assert row['c32'][backend]['ok']
            for stage in ('before', 'after'):
                trace = row['vs_reference32'][backend][stage]
                assert not trace['source_changed']
                assert not trace['pair_counts_changed']


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('batch', 'nenv'), [('base', 128), ('scan', 100)])
def test_standalone_launch(record, batch, nenv):
    launches = record[batch]['launches']
    for label in ('chip', 'repeat'):
        launch, = launches[label]['launches']
        assert (launch['kernel'], launch['nenv'], launch['executed']) == (capture.NAME, nenv, 'chip')
    assert launches['nki']['execution'] == 'simulator'
    assert launches['trn2']['neff_bytes'] > 0 and launches['trn2']['ops']


@pytest.mark.simulator
@pytest.mark.compiled
def test_wrong_source(record):
    original = capture._active(record['base']['samples'][0]['outputs']['chip']['after'])
    changed = copy.deepcopy(original)
    changed[1]['source'] = changed[0]['source']
    trace = capture._compare(original, changed)
    assert trace['source_changed'] and not trace['set_failed']
