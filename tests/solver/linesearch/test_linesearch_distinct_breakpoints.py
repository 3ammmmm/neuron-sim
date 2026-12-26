"""Two unit slides: exit a limit, traverse both friction knees, enter the other limit."""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import make_data_class

EPS = 16 * np.finfo(np.float32).eps
STATE = mujoco.mjtConstraintState
QUAD = STATE.mjCNSTRSTATE_QUADRATIC.value
FREE = STATE.mjCNSTRSTATE_SATISFIED.value
NEG = STATE.mjCNSTRSTATE_LINEARNEG.value
POS = STATE.mjCNSTRSTATE_LINEARPOS.value


@pytest.fixture(scope='module')
def mujoco_checks():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        yield metrics, metrics.Tolerances.load()


def problem(speed, loss, count):
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" solver="Newton" tolerance="0" iterations="8" ls_iterations="6">
        <flag island="disable"/>
      </option>
      <default><joint type="slide" range="-1 1"/><geom mass="1" size=".1" contype="0" conaffinity="0"/></default>
      <worldbody><body><joint name="axis" frictionloss="{loss}"/><geom/></body>
        <body><joint/><geom/></body></worldbody><equality><joint joint1="axis"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    sign = -1 if speed < 0 else 1
    source.qpos[:] = [-1.1, 1.1]
    source.qfrc_applied[:] = 12 * sign
    mujoco.mj_forward(mjm, source)
    np.testing.assert_array_equal(source.efc_J.reshape(4, 2), [[1, 0], [1, 0], [1, 0], [0, -1]])
    np.testing.assert_array_equal(source.M, [1, 1])
    source.efc_D[:] = [1, 2, 4, 8]
    source.efc_R[:] = 1 / source.efc_D
    source.efc_aref[:] = [0, 0, -1.5, -1.5]
    source.efc_frictionloss[:] = source.efc_frictionloss.astype(np.float32)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    layout = layout_constraint.make_constraint_layout(model)
    slots = layout_constraint._destinations(mjm, source, model, layout)
    np.testing.assert_array_equal(np.sort(slots), np.flatnonzero(data.efc_active[0]))
    ctx = init_context(model, data, np.full((count, 2), -2 * sign, np.float32))
    fields = {**vars(data), **vars(ctx)}
    ports = {key: fields[key] for key in line.BINDING.reads}
    ports.update(search=np.full_like(ctx.qacc, speed), alpha=np.zeros_like(ctx.cost),
                 improvement=np.zeros_like(ctx.cost), slope=np.zeros_like(ctx.cost), curve=np.zeros_like(ctx.cost))
    state = make_data_class(ports)(nenv=count, dtype=np.float32, **ports)
    return mjm, source, model, state, slots


def reference(mjm, source, state, alpha):
    direction = state.search[0].astype(np.float64)
    point = state.qacc[0].astype(np.float64) + alpha.astype(np.float64)[:, None] * direction
    jac = source.efc_J.reshape(4, 2)
    residual = point @ jac.T - source.efc_aref
    weight = source.efc_D
    radius = source.efc_frictionloss[1] / weight[1]
    clipped = residual.copy()
    clipped[:, 1] = np.clip(residual[:, 1], -radius, radius)
    clipped[:, 2:] = np.minimum(0, residual[:, 2:])
    gradient = clipped * weight
    rows = .5 * gradient * clipped
    rows[:, 1] += source.efc_frictionloss[1] * np.maximum(0, abs(residual[:, 1]) - radius)
    states = np.full(residual.shape, QUAD)
    states[residual[:, 1] <= -radius, 1] = NEG
    states[residual[:, 1] >= radius, 1] = POS
    states[:, 2:] = np.where(residual[:, 2:] < 0, QUAD, FREE)
    costs = np.empty(len(alpha))
    forces = np.empty_like(gradient)
    branches = np.empty_like(states)
    for index, jar in enumerate(residual):
        mujoco.mj_constraintUpdate(mjm, source, jar, costs[index:index + 1])
        forces[index] = source.efc_force
        branches[index] = source.efc_state
    np.testing.assert_array_equal(branches, states)
    np.testing.assert_array_equal(forces, -gradient)
    np.testing.assert_allclose(costs, rows.sum(axis=1), rtol=1e-14, atol=1e-14)
    offset = point - source.qacc_smooth
    rate = jac @ direction
    total = costs + .5 * np.sum(offset**2, axis=1)
    slope = offset @ direction + (gradient * rate).sum(axis=1)
    curve = direction @ direction + (states == QUAD) @ (weight * rate**2)
    return total - total[0], slope, curve, states


def emit_probe(cx, model, inputs, *, diagnostics=False):
    """Use the wrapper's scalar cost port for a prescribed trial alpha."""
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    arena = line._Arena(cx)
    fields = {name: line._Tile(arena, tile) for name, tile in inputs.items()}
    velocity = arena.own(_matvec.emit_jv(cx, inputs['efc_J'], inputs['search']))
    momentum = arena.own(_matvec.emit_mp(cx, model, inputs['M'], inputs['search']))
    evaluate = line._prepare(arena, model, fields, velocity, momentum)
    _, cost, slope, curve = evaluate(fields['cost'])
    return dict(cost=cost.tile, slope=slope.tile, curve=curve.tile)


def simulate_probe(model, state, alpha):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    with _testing.simulator_only():
        with patch.object(line, 'emit_linesearch', emit_probe):
            kernel = line._build(model, 1)
        return kernel.simulate(state.replace(cost=alpha))


def check_values(actual, expected):
    for field, target in zip(('cost', 'slope', 'curve'), expected, strict=True):
        values = getattr(actual, field)
        assert values.dtype == np.float32
        ratio = abs(values.astype(np.float64) - target) / (EPS * (1 + abs(target)))
        assert ratio.max() <= 1, (field, ratio.argmax(), ratio.max())


@pytest.mark.simulator
@pytest.mark.parametrize('loss', [1.6, 2.])
@pytest.mark.parametrize('speed', [1, -1, 2, -2, 0])
def test_candidates(speed, loss):
    radius = float(np.float32(loss)) / 2
    roots = np.array([.5, 2 - radius, 2 + radius, 3.5]) / max(1, abs(speed))
    width = 1 / (128 * max(1, abs(speed)))
    witnesses = (roots[:, None] + [-width, 0, width]).astype(np.float32)
    alpha = np.unique(np.r_[np.linspace(0, 4 / max(1, abs(speed)), 513, dtype=np.float32), witnesses.ravel()])
    mjm, source, model, state, _ = problem(speed, loss, len(alpha))
    cost, slope, curve, states = reference(mjm, source, state, alpha)
    actual = simulate_probe(model, state, alpha)
    check_values(actual, (cost, slope, curve))
    if not speed:
        np.testing.assert_array_equal(actual.cost, 0)
        np.testing.assert_array_equal(actual.slope, 0)
        return
    left, _, right = np.searchsorted(alpha, witnesses).T
    intervals = [[QUAD, NEG, QUAD, FREE], [QUAD, NEG, FREE, FREE], [QUAD, QUAD, FREE, FREE],
                 [QUAD, POS, FREE, FREE], [QUAD, POS, FREE, QUAD]]
    ordered = intervals[::np.sign(speed)]
    np.testing.assert_array_equal(states[left], ordered[:-1])
    np.testing.assert_array_equal(states[right], ordered[1:])
    np.testing.assert_array_equal(np.unique(curve).size, 4)
    near = (abs(alpha[:, None] - roots) < EPS * (1 + roots)).any(axis=1)
    assert near.sum() <= .01 * len(alpha)

    def limits(side):
        delta = roots - alpha[side]
        return cost[side] + delta * (slope[side] + .5 * delta * curve[side]), slope[side] + curve[side] * delta

    np.testing.assert_allclose(limits(left), limits(right), rtol=1e-14, atol=1e-14)


@pytest.mark.simulator
@pytest.mark.parametrize('loss', [1.6, 2.])
@pytest.mark.parametrize('speed', [1, -1, 0])
def test_selected_step(mujoco_checks, speed, loss):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    metrics, tolerances = mujoco_checks
    mjm, source, model, state, slots = problem(speed, loss, 1)
    with _testing.simulator_only():
        result, info = _conv.run_segment(model, state, line.BINDING.segment)
    assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label('solver_linesearch', 'kernel')
    alpha = result.alpha[0]
    start, direction = state.qacc[0], state.search[0]
    checks = metrics.check_line_search(mjm, source, start, direction, alpha, result.improvement[0],
                                       'solve_newton@training', tolerances, 'float32', model='*')
    checks += metrics.check_line_update(mjm, source, start, direction, alpha, qacc=result.qacc[0],
                                        Ma=result.Ma[0], Ma0=state.Ma[0], Jaref=result.Jaref[0, slots],
                                        Jaref0=state.Jaref[0, slots], level='kernel')
    assert all(item.ok for item in checks), [item.line() for item in checks]
    inactive = ~state.efc_active
    np.testing.assert_array_equal(result.Jaref[inactive], state.Jaref[inactive])
    if speed:
        assert alpha * abs(speed) > 3.5
    else:
        np.testing.assert_array_equal([alpha, result.improvement[0]], [0, 0])


@pytest.mark.simulator
def test_reject_inherited_limits():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.linesearch.solver_linesearch import kernel as line
    alpha = np.array([0, .375, .625], np.float32)
    mjm, source, model, state, _ = problem(1, 2, len(alpha))
    expected = reference(mjm, source, state, alpha)[:3]
    original = line._Tile.op

    def stale_probe(cx, model, inputs, **kwargs):
        def stale(tile, name, other=None):
            if name == 'lt' and tile.tile.shape == (4, 1):
                tile = line._Tile(tile.arena, inputs['Jaref'].rows(2, 4))
            return original(tile, name, other)

        with patch.object(line._Tile, 'op', stale):
            return emit_probe(cx, model, inputs, **kwargs)

    with _testing.simulator_only(), patch.object(line, 'emit_linesearch', stale_probe):
        result = line._build(model, 1).simulate(state.replace(cost=alpha))
    np.testing.assert_array_equal(result.curve[:2], expected[2][:2])
    assert result.curve[2] == result.curve[1] != expected[2][2]
    with pytest.raises(AssertionError, match='cost'):
        check_values(result, expected)
