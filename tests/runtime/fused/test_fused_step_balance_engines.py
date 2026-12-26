"""Copies and fills of the fused step's plain blocks shared with the GpSimd engine."""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from tests.runtime.fused.test_fused_step import identical, validation
from tests.support import fixtures as testing

MOVED = {'gpsimd_copy': 'copy', 'gpsimd_fill': 'fill'}


def prepare(name, size=7):
    source = validation(name)
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, testing.states(source, size, 14), model, np.float32)


def record(monkeypatch, fused_step):
    """Collect ``(kind, ops)`` of every block of each step that is lowered."""
    lowered = []
    lower = fused_step._lower

    def recording(cx, count, unroll):
        kernel = lower(cx, count, unroll)
        lowered.append(tuple((block[0], block[4]) for block in cx.blocks_list))
        return kernel

    monkeypatch.setattr(fused_step, '_lower', recording)
    return lowered


def moved(blocks):
    return sum(op[0] in MOVED for _kind, ops in blocks for op in ops)


def restored(ops):
    return tuple((MOVED.get(op[0], op[0]), *op[1:]) for op in ops)


def same(left, right):
    """Op tuples equal element by element, with a NaN fill value equal to a NaN (each build makes its own NaN)."""
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(map(same, left, right))
    return bool(left == right) or (left != left and right != right)


@pytest.mark.simulator
@pytest.mark.parametrize('name,K', [('humanoid', 1), ('pendula', 1), ('humanoid', 2)])
def test_balanced_step(monkeypatch, name, K):
    """Results are unchanged and the moved ops are counted on GpSimd instead of Vector."""
    from neuron_sim.runtime.fused import fused_step

    model, data = prepare(name)
    lowered = record(monkeypatch, fused_step)
    plain = fused_step.build(model, K=K)
    plain_blocks = lowered[-1]
    balanced = fused_step.build(model, K=K, balance_engines=True)
    balanced_blocks = lowered[-1]
    count = moved(balanced_blocks)
    assert count > 0 and moved(plain_blocks) == 0
    assert balanced.instructions['Vector'] == plain.instructions['Vector'] - K * count
    assert balanced.instructions['GpSimd'] == plain.instructions['GpSimd'] + K * count
    for engine in set(plain.instructions) - {'Vector', 'GpSimd'}:
        assert balanced.instructions[engine] == plain.instructions[engine], engine
    assert (balanced.reads, balanced.writes, balanced.sbuf_peak) == (plain.reads, plain.writes, plain.sbuf_peak)
    assert len(balanced_blocks) == len(plain_blocks)
    for (kind, ops), (plain_kind, plain_ops) in zip(balanced_blocks, plain_blocks, strict=True):
        if any(op[0] in MOVED for op in ops):
            assert (kind, plain_kind) == ('balanced', 'plain')
            assert same(restored(ops), plain_ops)
        else:
            assert kind == plain_kind != 'balanced'
            assert [op[0] for op in ops] == [op[0] for op in plain_ops]
    identical(vars(plain.simulate(data)), vars(balanced.simulate(data)), plain.writes)


@pytest.mark.simulator
def test_run_plan_route():
    """The setting runs the plan as the balanced fused step and reports it."""
    from neuron_sim.runtime.fused import fused_step

    model, data = prepare('pendula')
    expected = fused_step.build(model, balance_engines=True).simulate(data)
    with plan.fused(), launcher.balance_engines():
        result = launcher.run_plan(model, data, device='sim')
    route = launcher.last_run()
    assert route['path'] == 'step' and route['balance_engines'] is True
    assert route['envs_per_partition'] == 1 and route['convergence_exit'] is False
    identical(vars(expected), vars(result), fused_step.build(model).writes)


@pytest.mark.simulator
@pytest.mark.parametrize('value', [1, 'yes', None])
def test_flag_must_be_boolean(value):
    from neuron_sim.runtime.fused import fused_step

    model, _ = prepare('pendula', 1)
    with pytest.raises(TypeError, match='balance_engines takes a boolean'):
        fused_step.build(model, balance_engines=value)


@pytest.mark.simulator
def test_balance_moves_every_second_copy_or_fill():
    """Only the 2nd, 4th, ... copy or fill moves, operands kept, and the engine counts follow."""
    pytest.importorskip('nki')
    from neuron_sim.runtime.fused import fused_step

    a, b, c = (0, 0, 1, 0, 2), (1, 0, 1, 0, 2), (2, 0, 3, 0, 1)
    ops = (('copy', a, b, None), ('add', a, a, b), ('fill', c, c, 0.), ('copy_if', a, b, c),
           ('copy', b, a, None), ('fill', a, a, 1.5), ('fill', b, b, -2.), ('scale', c, c, 2.))
    counts = {'Vector': 20, 'GpSimd': 3, 'Scalar': 4, 'Tensor': 0, 'DMA': 7}
    result = fused_step._balance(list(ops), counts)
    assert isinstance(result, tuple)
    assert result == (('copy', a, b, None), ('add', a, a, b), ('gpsimd_fill', c, c, 0.), ('copy_if', a, b, c),
                      ('copy', b, a, None), ('gpsimd_fill', a, a, 1.5), ('fill', b, b, -2.), ('scale', c, c, 2.))
    assert counts == {'Vector': 18, 'GpSimd': 5, 'Scalar': 4, 'Tensor': 0, 'DMA': 7}


@pytest.mark.simulator
def test_balance_alternates_copies():
    pytest.importorskip('nki')
    from neuron_sim.runtime.fused import fused_step

    a, b = (0, 0, 1, 0, 2), (1, 0, 1, 0, 2)
    ops = tuple(('copy', a if index % 2 else b, b if index % 2 else a, None) for index in range(5))
    counts = {'Vector': 5, 'GpSimd': 0}
    result = fused_step._balance(ops, counts)
    assert [op[0] for op in result] == ['copy', 'gpsimd_copy', 'copy', 'gpsimd_copy', 'copy']
    assert [op[1:] for op in result] == [op[1:] for op in ops]
    assert counts == {'Vector': 3, 'GpSimd': 2}


@pytest.mark.simulator
@pytest.mark.parametrize('ops', [(), (('copy', (0, 0, 1, 0, 1), (1, 0, 1, 0, 1), None),),
                                 (('add', (0, 0, 1, 0, 1), (0, 0, 1, 0, 1), (1, 0, 1, 0, 1)),)])
def test_balance_leaves_short_blocks(ops):
    """A block with fewer than two copies or fills is returned as it is."""
    pytest.importorskip('nki')
    from neuron_sim.runtime.fused import fused_step

    counts = {'Vector': 1, 'GpSimd': 0}
    assert fused_step._balance(ops, counts) == ops
    assert counts == {'Vector': 1, 'GpSimd': 0}
