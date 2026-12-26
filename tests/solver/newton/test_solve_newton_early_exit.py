"""The batched Newton solve with its convergence loop."""

import inspect
from functools import partial

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader

ROUNDS = 12


def limited(tolerance=1e-6):
    """One slide joint pushed past its limit by different amounts in each environment."""
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option tolerance="{tolerance}" iterations="{ROUNDS}" ls_iterations="3"><flag island="disable"/></option>
        <worldbody><body><joint type="slide" limited="true" range="-.1 .1"/>
        <geom size=".1"/></body></worldbody></mujoco>''')
    frames = []
    for position in (.2, .15, -.3, .05):
        frame = mujoco.MjData(source)
        frame.qpos[0] = position
        mujoco.mj_forward(source, frame)
        frames.append(frame)
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, frames, model, np.float32)


def record(monkeypatch, solve_newton):
    """Collect the op stream of every leaf that is built."""
    streams = []
    leaf = solve_newton._leaf

    def recording(shapes, types, peak, sources, targets, ops):
        streams.append(ops)
        return leaf(shapes, types, peak, sources, targets, ops)

    monkeypatch.setattr(solve_newton, '_leaf', recording)
    return streams


def loops(ops):
    return [op for op in ops if op[0] in ('newton', 'island_loop')]


def body(op):
    return [item[0] for item in op[2]]


@pytest.mark.simulator
def test_emit_signature():
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    parameter = inspect.signature(solve_newton.emit).parameters['early_exit']
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default is False


@pytest.mark.simulator
def test_early_exit_emits_one_loop(monkeypatch):
    """``early_exit`` swaps the fixed-round loop for one convergence loop over the same round body."""
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, _ = limited()
    streams = record(monkeypatch, solve_newton)
    fixed = solve_newton._build(model, 1, None)
    exiting = solve_newton._build(model, 1, None, emitter=partial(solve_newton.emit, early_exit=True))
    assert len(streams) == 2
    (newton,), (island,) = loops(streams[0]), loops(streams[1])
    assert newton[0] == 'newton' and island[0] == 'island_loop'
    assert sum(op[0] == 'island_loop' for op in streams[1]) == 1
    assert not any(op[0] == 'newton' for op in streams[1])
    assert newton[1] == island[1] == ROUNDS
    assert body(island) == body(newton)
    done, flag = island[3]
    assert type(done) is int and type(flag) is int and done != flag
    assert exiting.instructions['Vector'] == fixed.instructions['Vector'] + 2 * ROUNDS
    assert exiting.instructions['GpSimd'] == fixed.instructions['GpSimd'] + ROUNDS
    for engine in ('Tensor', 'Scalar', 'DMA'):
        assert exiting.instructions[engine] == fixed.instructions[engine], engine
    assert (exiting.reads, exiting.writes) == (fixed.reads, fixed.writes)


@pytest.mark.simulator
def test_build_keeps_fixed_rounds(monkeypatch):
    """The public build still emits the fixed-round loop."""
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, _ = limited()
    streams = record(monkeypatch, solve_newton)
    solve_newton.build(model)
    assert len(streams) == 1
    assert [op[0] for op in loops(streams[0])] == ['newton']
    assert not any(op[0] == 'island_loop' for op in streams[0])


@pytest.mark.simulator
def test_early_exit_matches_fixed_rounds():
    """Stopping once every environment has converged gives the fixed-round results, solver_niter included."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, data = limited()
    rows, _ = _conv.run_segment(model, data, 'constraint_assemble')
    expected, _ = _conv.run_segment(model, rows, 'solve_newton')
    kernel = solve_newton._build(model, 1, None, emitter=partial(solve_newton.emit, early_exit=True))
    actual = kernel.simulate(rows)
    assert 'solver_niter' in kernel.output_names
    for name in kernel.output_names:
        left, right = getattr(expected, name), getattr(actual, name)
        assert left.dtype == right.dtype and left.tobytes() == right.tobytes(), name
    assert (actual.solver_niter < ROUNDS).all()
