"""The fused Newton solve stops once every environment of a launch has converged."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader, plan
from tests.runtime.fused.test_fused_step import identical, validation
from tests.support import fixtures as testing

SOLVER_CG = 1
LOOPS = ('newton', 'island_loop')


@pytest.fixture(autouse=True)
def enable_fusion():
    with plan.fused():
        yield


def converging(name, tolerance=1e-6, iterations=20, solver=None):
    """The validation model (islands off) with the given solver budget and its seeded states."""
    source = validation(name)
    source.opt.tolerance, source.opt.iterations, source.opt.ls_iterations = tolerance, iterations, 10
    if solver is not None:
        source.opt.solver = solver
    model = loader.put_model(source).cast(np.float32)
    return model, loader.put_data(source, testing.states(source, 7, 14), model, np.float32)


def limited(tolerance=1e-6, iterations=12):
    """One slide joint pushed past its limit by different amounts in each environment."""
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option tolerance="{tolerance}" iterations="{iterations}" ls_iterations="3"><flag island="disable"/></option>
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


def names(ops):
    """Op names, with the names inside each solver loop body."""
    return tuple((op[0], names(op[2])) if op[0] in LOOPS else op[0] for op in ops)


def loops(blocks):
    return [op[0] for _kind, ops in blocks for op in ops if op[0] in LOOPS]


def as_fixed(blocks):
    """Block kinds and op names, with each early-exit loop named as the fixed-round loop."""
    return [(kind, tuple(('newton', item[1]) if isinstance(item, tuple) and item[0] == 'island_loop' else item
                         for item in names(ops)))
            for kind, ops in blocks]


def segments(model, data):
    from neuron_sim.runtime.fused import fused_step

    expected = data
    for module in fused_step.GROUPS:
        expected = launcher.run_segment(model, expected, module.BINDING.segment, device='sim')
    return expected


@pytest.mark.simulator
@pytest.mark.parametrize('scene', ['humanoid', 'limited'])
def test_exit_matches_fixed_rounds(monkeypatch, scene):
    """The early-exit solve equals the group path and the fixed-round step, solver_niter included."""
    from neuron_sim.runtime.fused import fused_step

    model, data = limited() if scene == 'limited' else converging(scene)
    lowered = record(monkeypatch, fused_step)
    fixed = fused_step.build(model)
    exiting = fused_step.build(model, convergence_exit=True)
    assert len(lowered) == 2
    fixed_loops, exit_loops = loops(lowered[0]), loops(lowered[1])
    assert fixed_loops and set(fixed_loops) == {'newton'}
    assert exit_loops == ['island_loop'] * len(fixed_loops)
    assert as_fixed(lowered[1]) == as_fixed(lowered[0])
    assert fixed.convergence_exit is False and exiting.convergence_exit is True
    assert (exiting.reads, exiting.writes) == (fixed.reads, fixed.writes)
    assert 'solver_niter' in exiting.writes
    result = exiting.simulate(data)
    identical(vars(fixed.simulate(data)), vars(result), fixed.writes)
    identical(vars(segments(model, data)), vars(result), fixed.writes)
    assert (result.solver_niter <= model.opt.iterations).all()


@pytest.mark.simulator
def test_exit_is_taken():
    """Converged environments stop before the round budget."""
    from neuron_sim.runtime.fused import fused_step

    model, data = limited()
    result = fused_step.build(model, convergence_exit=True).simulate(data)
    assert (result.solver_niter < model.opt.iterations).all()


@pytest.mark.simulator
def test_run_plan_route():
    """The setting runs the plan as the early-exit fused step and reports it."""
    from neuron_sim.runtime.fused import fused_step

    model, data = limited()
    expected = fused_step.build(model, convergence_exit=True).simulate(data)
    with launcher.convergence_exit():
        result = launcher.run_plan(model, data, device='sim')
    route = launcher.last_run()
    assert route['path'] == 'step' and route['convergence_exit'] is True
    assert route['envs_per_partition'] == 1 and route['balance_engines'] is False
    identical(vars(expected), vars(result), fused_step.build(model).writes)


@pytest.mark.simulator
@pytest.mark.parametrize('tolerance,iterations', [(0., 3), (1e-6, 1)])
def test_no_exit_without_stopping_test(monkeypatch, tolerance, iterations):
    """With no stopping test or a single round the setting changes nothing."""
    from neuron_sim.runtime.fused import fused_step

    model, data = limited(tolerance, iterations)
    lowered = record(monkeypatch, fused_step)
    plain = fused_step.build(model)
    flagged = fused_step.build(model, convergence_exit=True)
    assert flagged.convergence_exit is False
    assert 'island_loop' not in loops(lowered[1])
    assert [(kind, names(ops)) for kind, ops in lowered[0]] == [(kind, names(ops)) for kind, ops in lowered[1]]
    assert flagged.instructions == plain.instructions and flagged.sbuf_peak == plain.sbuf_peak
    identical(vars(plain.simulate(data)), vars(flagged.simulate(data)), plain.writes)


@pytest.mark.simulator
def test_conjugate_gradient_unchanged(monkeypatch):
    """A model solved with conjugate gradient is built and runs exactly as without the setting."""
    from neuron_sim.runtime.fused import fused_step

    model, data = converging('humanoid', solver=SOLVER_CG)
    lowered = record(monkeypatch, fused_step)
    plain = fused_step.build(model)
    flagged = fused_step.build(model, convergence_exit=True)
    assert flagged.convergence_exit is False
    assert not loops(lowered[1])
    assert [(kind, names(ops)) for kind, ops in lowered[0]] == [(kind, names(ops)) for kind, ops in lowered[1]]
    assert flagged.instructions == plain.instructions
    identical(vars(plain.simulate(data)), vars(flagged.simulate(data)), plain.writes)


@pytest.mark.simulator
@pytest.mark.parametrize('value', [1, 'yes', None])
def test_flag_must_be_boolean(value):
    from neuron_sim.runtime.fused import fused_step

    model, _ = limited()
    with pytest.raises(TypeError, match='convergence_exit takes a boolean'):
        fused_step.build(model, convergence_exit=value)
