from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from tests.solver.newton_directions.test_newton_descent_direction_replay import freeze
from tests.solver.core.test_newton_direction_witness import expected_direction, newton_witness
from neuron_sim.runtime.accounting import Recorder
from tests.chip.solver.test_cg_next_direction import compile_probe, metrics
from tests.support.chip_probe import Probe
from tests.solver.newton.test_solver_switch_history_reference import XML

pytestmark = pytest.mark.chip

START = np.zeros(2)
GROUPS = ('base', 'curvature', 'gradient', 'both')
FAULTS = ('previous', 'diagonal')


def _systems(model, gradients, second):
    states = []
    matrices, masses, forces = [], [], []
    for signed, active in zip(gradients, second, strict=True):
        state = mujoco.MjData(model)
        state.eq_active[:] = [True, active]
        state.qfrc_applied[:] = -signed
        mujoco.mj_forward(model, state)
        mass = np.empty((2, 2))
        mujoco.mj_fullM(model, state, mass)
        jac = state.efc_J.reshape(state.nefc, 2)
        weighted = jac.T * state.efc_D
        matrices.append(mass + weighted @ jac)
        forces.append(mass @ START - state.qfrc_smooth + weighted @ (jac @ START - state.efc_aref))
        masses.append(mass)
        states.append(state)
    hessian = np.asarray(matrices, np.float32)
    grad = np.asarray(forces, np.float32)
    np.testing.assert_array_equal(grad, gradients)
    assert np.all(hessian[:, 0, 1] != 0) and np.all(np.linalg.eigvalsh(hessian) > 0)
    return hessian, grad, np.stack(masses), states


def _run(model, hessian, grad):
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    nenv = len(grad)
    group = (nenv + 127) // 128
    kernel = _newton_direction.build(model, G=group)
    # One batch of 128 * group environment rows; partition p holds environments p * group .. p * group +
    # group - 1, the layout _launch expects under envs_per_partition=group. Rows past nenv repeat the start.
    rows = np.arange(128 * group) % nenv
    state = _device.DeviceData(128 * group, np.float32, {}, {}, {}, envs_per_partition=group)
    for name, values in [('h', hessian), ('grad', grad)]:
        state.fields[name] = (values.shape[1:], values.dtype)
        state.tensors[name] = [_device._upload_batch(values[rows], name, None)]
    state.fields['direction'] = ((2,), grad.dtype)
    launches = []
    results = []
    for _ in range(2):
        state.tensors['direction'] = [None]
        _device._launch(model, state, kernel, launches)
        output = _device.read_field(state, 'direction').reshape(-1, 2)[:nenv]
        assert np.isfinite(output).all()
        results.append(output)
    assert len(launches) == 2 and all(item['executed'] == 'chip' for item in launches)
    assert results[0].tobytes() == results[1].tobytes()
    return results[0], [item['seconds'] for item in launches]


def _score(metrics, table, model, state, direction, grad):
    search, gradient = metrics.check_newton_direction(
        model, state, START, 'solve_newton@training', table, 'kernel', search=direction, grad=grad)
    assert gradient.ok, gradient.line()
    assert search.ok, search.line()
    return search.err / search.tol, gradient.err / gradient.tol


def _measure(metrics, table, model, systems, direction, seconds):
    hessian, grad, mass, states = systems
    ratios = [_score(metrics, table, model, state, result, force)
              for state, result, force in zip(states, direction, grad, strict=True)]
    expected = newton_direction(hessian, grad)
    matrix = hessian.astype(float)
    condition = np.linalg.cond(matrix, np.inf)
    assert condition.max() <= 64
    eps = 16 * float(np.finfo(np.float32).eps)
    forward = abs(direction.astype(float) - expected) / (eps * condition[:, None] * (abs(expected) + 1))
    terms = matrix * direction[:, None, :]
    residual = abs(terms.sum(axis=2) + grad) / (eps * (abs(terms).sum(axis=2) + abs(grad) + 1))
    assert forward.max() <= 1 and residual.max() <= 1
    dot = (direction.astype(float) * grad).sum(axis=1)
    nonzero = grad.any(axis=1)
    assert np.all(dot[nonzero] < 0) and np.all(direction[~nonzero] == 0)
    np.testing.assert_array_equal(np.flatnonzero(~nonzero), [3])
    _, mass_only = expected_direction(model, states[0], START)
    assert np.linalg.matrix_rank(np.stack([mass_only, direction[0]])) == 2
    return dict(seconds=seconds, repeated_bitwise=True, checked=len(states),
                max_search_ratio=max(item[0] for item in ratios), max_grad_ratio=max(item[1] for item in ratios),
                max_cond_inf=condition.max(), max_forward_ratio=forward.max(), max_residual_ratio=residual.max(),
                descending=int(nonzero.sum()), zero_rows=np.flatnonzero(~nonzero).tolist(),
                dot_range=[dot.min(), dot[nonzero].max()], mass=mass[0].tolist(), mass_only=mass_only.tolist(),
                samples=[dict(row=index, h=hessian[index].tolist(), grad=grad[index].tolist(),
                              direction=direction[index].tolist(), dot=dot[index])
                         for index in (0, 3, len(grad) - 1)])


def _experiment(nenv):
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'replay.npz'
        freeze(path, nenv)
        with np.load(path) as packet:
            signed = packet['grad']
    model, _ = newton_witness()
    converted = loader.put_model(model)
    second = np.arange(nenv) % 2 == 0
    inputs, outputs, timings = {}, {}, {}
    for name, mask, gradient in [('base', second, signed), ('curvature', ~second, signed),
                                 ('gradient', second, -signed), ('both', ~second, -signed)]:
        systems = _systems(model, gradient, mask)
        inputs[name] = systems
        outputs[name], timings[name] = _run(converted, *systems[:2])
    hessian, grad = inputs['gradient'][:2]
    for fault, wrong in [('previous', inputs['curvature'][0]), ('diagonal', hessian * np.eye(2, dtype='f'))]:
        outputs[fault], timings[fault] = _run(converted, wrong, grad)
    return model, inputs, outputs, timings


def _pairs(inputs, outputs):
    for original, changed in [('base', 'curvature'), ('gradient', 'both')]:
        np.testing.assert_array_equal(inputs[original][2], inputs[changed][2])
        np.testing.assert_array_equal(inputs[original][1], inputs[changed][1])
        assert np.all(inputs[original][0][:, 1, 1] != inputs[changed][0][:, 1, 1])
        assert not np.array_equal(outputs[original][0], outputs[changed][0])
    for original, reversed_group in [('base', 'gradient'), ('curvature', 'both')]:
        np.testing.assert_array_equal(inputs[original][0], inputs[reversed_group][0])
        np.testing.assert_array_equal(outputs[original], -outputs[reversed_group])


def _check(run, name):
    model, inputs, outputs, timings = run
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import metrics

        table = metrics.Tolerances.load()
        if name in GROUPS:
            return _measure(metrics, table, model, inputs[name], outputs[name], timings[name])
        _, grad, _, states = inputs['gradient']
        with pytest.raises(AssertionError, match='newton:search') as failure:
            _score(metrics, table, model, states[0], outputs[name][0], grad[0])
        return dict(seconds=timings[name], rejected_row=0, direction=outputs[name][0].tolist(),
                    diagnostic=str(failure.value).split('[')[0].strip())


@pytest.fixture(scope='module', params=[128, 129])
def run(request):
    return _experiment(request.param)


@pytest.mark.parametrize('group', GROUPS)
def test_direction(run, group):
    _check(run, group)


def test_same_mass_and_reversal(run):
    _pairs(run[1], run[2])


@pytest.mark.parametrize('fault', FAULTS)
def test_rejected(run, fault):
    _check(run, fault)


def _report(size):
    run = _experiment(size)
    _pairs(run[1], run[2])
    return {name: _check(run, name) for name in GROUPS + FAULTS}


SIZES = (1, 128, 129)
POSITIONS = ((.3125, -.296875), (0, 0), (.250244140625, 0), (0, .28125))


def snapshot(size, offset):
    xml = XML.format(solver='Newton', warmstart='disable').replace('axis="0 1 0"', 'axis=".6 .8 0"')
    model = mujoco.MjModel.from_xml_string(xml)
    states, rows, activity = [], [], []
    for lane in range(size):
        index = lane + offset
        state = mujoco.MjData(model)
        state.qpos[:] = POSITIONS[index % 4]
        state.qfrc_applied[:] = (1 + index / 32, -2 - index / 16)
        mujoco.mj_forward(model, state)
        mass = np.empty((2, 2))
        mujoco.mj_fullM(model, state, mass)
        assert mass[0, 1] != 0
        jac = state.efc_J.reshape(-1, 2)
        point = np.array([-4., 1. + offset])
        search = np.array([1., -.5])
        alpha = 2.**-70 if index % 4 == 3 else .5
        start = point - alpha * search
        gradients = []
        for position in (start, point):
            mujoco.mj_constraintUpdate(model, state, jac @ position - state.efc_aref, None)
            gradients.append(mass @ position - state.qfrc_smooth - state.qfrc_constraint)
        old, grad = gradients
        active = state.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        hessian = mass + jac[active].T @ (state.efc_D[active, None] * jac[active])
        activity.append((state.nefc, int(active.sum())))
        rows.append(dict(grad=grad, gradold=old, Mgrad=np.linalg.solve(mass, grad),
                         Mgradold=np.linalg.solve(mass, old), search=search, h=hessian, mass=mass,
                         start=start, point=point, alpha=alpha))
        states.append(state)
    fields = {name: np.asarray([row[name] for row in rows], np.float32) for name in rows[0]}
    if size > 1:
        assert set(activity) == {(2, 2), (0, 0), (1, 0), (1, 1)}
    return SimpleNamespace(model=model, states=states, activity=activity, **fields)


def score(batch, solver, direction, table, fault=False):
    worst = {}
    for lane, state in enumerate(batch.states):
        if solver == 'cg':
            checks = metrics.check_cg_direction(
                batch.model, state, batch.start[lane], batch.search[lane], batch.gradold[lane],
                batch.Mgradold[lane], batch.alpha[lane], 'solve_cg@training', table, 'kernel',
                search=direction[lane], grad=batch.grad[lane], Mgrad=batch.Mgrad[lane])
        else:
            checks = metrics.check_newton_direction(batch.model, state, batch.point[lane], 'solve_newton@training',
                                                     table, 'kernel', search=direction[lane], grad=batch.grad[lane])
        names = {'search', 'grad', 'Mgrad'} if solver == 'cg' else {'search', 'grad'}
        assert {item.field for item in checks} == {f'{solver}:{name}' for name in names}
        failed = {item.field for item in checks if not item.ok}
        expected = {f'{solver}:search'} if fault and lane == 0 else set()
        assert failed == expected, (lane, [item.line() for item in checks])
        for item in checks:
            worst[item.field] = max(worst.get(item.field, 0.), item.err / item.tol)
    return worst


def workspace(probes, batch):
    from neuron_sim.runtime import device as _device

    size = len(batch.states)
    state = _device.DeviceData(size, np.float32, {}, {}, {})
    for probe in probes.values():
        kernel = probe.kernel
        for name, shape in zip((*kernel.reads, *kernel.writes), (*kernel.shapes, *probe.shapes), strict=True):
            if name in state.fields:
                assert name == 'grad' and np.prod(shape[1:]) == 2
                continue
            state.fields[name] = (shape[1:], np.dtype('f'))
            state.tensors[name] = []
            for start in range(0, size, 128):
                tile = np.full(shape, np.nan, np.float32)
                if name in kernel.reads:
                    indices = np.arange(start, start + 128)
                    tile[:] = getattr(batch, name)[np.where(indices < size, indices, 0)].reshape(shape)
                state.tensors[name].append(_device._upload_batch(tile, name, None))
    return state


def overwrite(state, name, values):
    from neuron_sim.runtime import device as _device

    shape, _ = state.fields[name]
    _device.write(state, name, np.arange(len(values)), values.reshape(len(values), *shape), Recorder())


def experiment(probes, size):
    from neuron_sim.runtime import device as _device

    base, other = snapshot(size, 0), snapshot(size, 1)
    table = metrics.Tolerances.load()
    events, ratios = [], {}
    inputs = set().union(*(probe.kernel.reads for probe in probes.values()))

    def run(state, solver, label, batch, fault=None):
        probe = probes[solver]
        kernel = probe.kernel
        before = {name: _device.read_field(state, name) for name in state.fields if name not in kernel.writes}
        for name in inputs:
            expected = getattr(batch, name).copy()
            if fault and name == fault[0]:
                expected[0] = fault[1]
            assert before[name].tobytes() == expected.tobytes(), (label, solver, name)
        launches = []
        _device._launch(probe, state, kernel, launches)
        assert [event['nenv'] for event in launches] == [min(128, size - start) for start in range(0, size, 128)]
        for event in launches:
            assert event['executed'] == 'chip' and event['kernel'] == kernel.segment and event['seconds'] > 0
            events.append(dict(stage=label, solver=solver, valid=event['nenv'], seconds=event['seconds']))
        for name, original in before.items():
            assert _device.read_field(state, name).tobytes() == original.tobytes(), (label, solver, name)
        outputs = tuple(_device.read_field(state, name).reshape(size, -1) for name in kernel.writes)
        assert all(value.dtype == np.float32 and np.isfinite(value).all() for value in outputs)
        return outputs

    independent = {}
    for solver in probes:
        independent[solver] = run(workspace(probes, base), solver, 'alone', base)
        ratios[solver] = score(base, solver, independent[solver][-1], table)
    beta = independent['cg'][0].ravel()
    restart = np.sum(base.search * (base.grad - base.gradold), axis=1) < mujoco.mjMINVAL
    assert np.any(beta[~restart] != 0)
    if size > 1:
        assert restart.any() and np.all(beta[restart] == 0)
        np.testing.assert_array_equal(independent['cg'][1][restart], -base.Mgrad[restart])

    foreign = {}
    for first, second in [('cg', 'newton'), ('newton', 'cg')]:
        state = workspace(probes, base)
        batch = base
        for stage, solver in [('first', first), ('switch', second), ('return', first),
                              ('foreign', first), ('foreign_switch', second), ('restore', first)]:
            if stage in ('foreign', 'restore'):
                batch = other if stage == 'foreign' else base
                for name in inputs:
                    overwrite(state, name, getattr(batch, name))
            result = run(state, solver, stage, batch)
            if batch is other and solver not in foreign:
                ratios['foreign_' + solver] = score(other, solver, result[-1], table)
                assert np.all(np.any(result[-1] != independent[solver][-1], axis=1))
                foreign[solver] = result
            reference = foreign if batch is other else independent
            for actual, expected in zip(result, reference[solver], strict=True):
                assert actual.tobytes() == expected.tobytes(), (stage, solver)

    rejected = {}
    for solver, name, stale in [('cg', 'search', independent['newton'][-1]), ('newton', 'h', base.mass)]:
        state = workspace(probes, base)
        overwrite(state, name, stale[:1])
        wrong = run(state, solver, 'stale_' + name, base, (name, stale[0]))[-1]
        ratios['stale_' + name] = score(base, solver, wrong, table, fault=True)
        rejected[name] = dict(lane=0, correct_input=getattr(base, name)[0].tolist(), stale_input=stale[0].tolist(),
                              correct_direction=independent[solver][-1][0].tolist(),
                              rejected_direction=wrong[0].tolist())
    return dict(nenv=size, launches=events, max_error_over_tol=ratios, restarts=int(restart.sum()),
                row_and_active_counts=sorted(set(base.activity)), rejected=rejected,
                tail={key: value[-1][-1].tolist() for key, value in independent.items()})


def compile_leaves():
    from neuron_sim.solver.newton_directions.newton_direction import kernel as _newton_direction

    return {'cg': compile_probe(1), 'newton': Probe(_newton_direction.build(nv=2))}


@pytest.fixture(scope='module')
def leaves():
    return compile_leaves()


@pytest.fixture(scope='module', params=SIZES)
def report(leaves, request):
    return experiment(leaves, request.param)


@pytest.mark.parametrize('solver', ['cg', 'newton'])
def test_leaf_switch(report, solver):
    for key in (solver, 'foreign_' + solver):
        assert max(report['max_error_over_tol'][key].values()) <= 1


@pytest.mark.parametrize(('solver', 'field'), [('cg', 'search'), ('newton', 'h')])
def test_stale_workspace_rejected(report, solver, field):
    assert report['max_error_over_tol']['stale_' + field][solver + ':search'] > 1
