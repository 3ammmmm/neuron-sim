from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures


@pytest.mark.simulator
@pytest.mark.parametrize("operation", ["gather", "scatter", "scatter_add"])
def test_static_rearrangement(operation):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv

    cx = conv.Context(2)
    source = cx.temp(6, 2)
    indices = [4, 5, 1, 2, 2, 3]
    if operation == "gather":
        target = conv.gather_static(cx, source, indices)
    else:
        target = cx.temp(6, 2)
        (conv.scatter_static if operation == "scatter" else conv.scatter_add_static)(cx, target, indices, source)
    assert cx.instructions["Vector"] == 3
    ops = tuple(cx.ops)
    shape = cx.shapes[0]

    @nki.jit
    def reorder(data):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
        nisa.dma_copy(dst=slots[0], src=data)
        nisa.memset(dst=slots[1], value=0)
        conv.execute_ops(slots, ops)
        out = nl.ndarray(shape, dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[1])
        return out

    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    expected = np.zeros_like(values)
    if operation == "gather":
        expected = values[:, :, indices]
    else:
        for index, body in enumerate(indices):
            if operation == "scatter_add":
                expected[:, :, body] += values[:, :, index]
            else:
                expected[:, :, body] = values[:, :, index]
    assert target.slot == 1
    np.testing.assert_array_equal(nki.simulate(reorder)(values), expected)


@pytest.mark.simulator
@pytest.mark.parametrize("group", [1, 2, 4])
def test_lifetime_and_capacity(group):
    from neuron_sim.runtime import conv

    cx = conv.Context(group)
    kept, scratch = cx.temp(7, 3), cx.temp(5, 2)
    assert cx.peak == (21 + 10) * 4 * group
    cx.release(scratch)
    assert cx.live == 21 * 4 * group
    assert cx.temp(5, 2).slot == scratch.slot
    with pytest.raises(conv.CapacityError):
        cx.temp(conv.CAPACITY, 1)
    with pytest.raises(ValueError):
        cx.release(kept.rows(0, 1))


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
def test_levels_and_cache(name):
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from neuron_sim.runtime import conv

    model = loader.put_model(fixtures.model(name))
    levels = list(conv.for_levels_down(model))
    np.testing.assert_array_equal(np.sort(np.concatenate(levels)), np.arange(model.nbody))
    for before, after in zip(levels[:-1], levels[1:], strict=True):
        assert set(model.body_parentid[after]) <= set(before)
    assert [tuple(ids) for ids in conv.for_levels_up(model)] == [tuple(ids) for ids in levels[::-1]]
    assert subtree_vel.build(model) is subtree_vel.build(model, 1)
    assert subtree_vel.build(model, 2) is not subtree_vel.build(model)


@pytest.mark.simulator
def test_guard_rejects_reference_fallback():
    from tests.support import kernel_contract_checks

    model, data = kernel_contract_checks.fixture("subtree_vel", "pendula", 1, 0)
    with pytest.raises(AssertionError, match="simulator called the reference"), kernel_contract_checks.simulator_only():
        launcher.run_segment(model, data, "subtree_vel", device="reference")


@pytest.mark.simulator
def test_guard_rejects_noop():
    from tests.support import kernel_contract_checks

    with pytest.raises(AssertionError, match="did not execute"), kernel_contract_checks.simulator_only():
        pass


@pytest.mark.simulator
def test_composite_reports_real_children(monkeypatch):
    from neuron_sim.ops import registry
    from neuron_sim.runtime import conv
    from tests.support import kernel_contract_checks

    key = ("kernel", "test_composite")
    monkeypatch.setitem(registry._PROVIDED, key,
                        SimpleNamespace(build=lambda m, G: conv.Schedule(("subtree_vel",) * 2)))
    model, data = kernel_contract_checks.fixture("subtree_vel", "pendula", 1, 9)
    with kernel_contract_checks.simulator_only():
        result, record = conv.run_segment(model, data, "test_composite")
    expected, single = conv.run_segment(model, data, "subtree_vel")
    assert record["steps"] == [single, single]
    assert record["instructions"]["DMA"] == 2 * single["instructions"]["DMA"]
    np.testing.assert_array_equal(result.subtree_angmom, expected.subtree_angmom)


@pytest.mark.simulator
def test_padding_layout_and_batch_boundary():
    from neuron_sim.rigid.core.subtree_vel import kernel as subtree_vel
    from tests.support import kernel_contract_checks

    model, data = kernel_contract_checks.fixture("subtree_vel", "pendula", 257, 123)
    first, tail = subtree_vel.build(model, 2).batches(data)
    np.testing.assert_array_equal(first[0][125, 1], data.cvel[251])
    np.testing.assert_array_equal(tail[0][0, 0], data.cvel[256])
    np.testing.assert_array_equal(tail[0][0, 1], data.cvel[0])
