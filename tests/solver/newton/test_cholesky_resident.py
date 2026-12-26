"""Exercise the actual scoped leaves, including their physical HBM handoff."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.chol import reference as numpy_ref
from neuron_sim.runtime import loader
from tests.constraint.core.test_efc_jac import compile_program
from tests.primitives.test_chol import check_residual
from tests.primitives.test_chol import close
from tests.solver.newton_directions.test_humanoid_first_direction import QUADRATIC, metrics, mjref

TABLE = metrics.Tolerances.load()


def _system(width, mass, limited):
    link = f'''<body><joint type="slide" range="-.1 .1" armature="1"/>
               <geom size=".1" mass="{mass}" contype="0" conaffinity="0"/>'''
    xml = '<mujoco><option solver="Newton"/><worldbody>' + link * width + '</body>' * width + '</worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[0] = .11 if limited else 0.
    mujoco.mj_forward(model, data)
    start = np.arange(width, dtype='f') + np.float32(mass)
    jac = mjref.efc_J_dense(model, data)
    mujoco.mj_constraintUpdate(model, data, jac @ start - data.efc_aref, None)
    assert np.count_nonzero(data.efc_state == QUADRATIC) == int(limited)
    inertia = np.empty((width, width))
    mujoco.mj_fullM(model, data, inertia)
    matrix = inertia + jac.T @ (data.efc_D[:, None] * jac)
    grad = inertia @ start - data.qfrc_smooth - jac.T @ data.efc_force
    return (model, data, start), matrix.astype('f'), grad.astype('f')


def _batch(widths, capacity, mass=1):
    count = len(widths)
    matrix = np.full((count, capacity, capacity), -1234., 'f')
    grad = np.full((count, capacity), 987., 'f')
    cases = []
    for index, width in enumerate(widths):
        if not width:
            cases.append(None)
            continue
        case, block, rhs = _system(width, mass + index % 3, index % 2 == 0)
        matrix[index, :width, :width] = block
        grad[index, :width] = rhs
        cases.append(case)
    return dict(matrix=matrix, grad=grad, ndof=np.asarray(widths, 'i')), cases


def _launch(kernel, inputs, level, folder):
    import nki

    from tests.support import kernel_contract_checks as _testing

    args = tuple(inputs[name].reshape(shape) for name, shape in zip(kernel.reads, kernel.shapes, strict=True))
    if level == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    else:
        folder.mkdir()
        outputs, _, counts = compile_program(kernel, args, folder)
    return dict(zip(kernel.writes, outputs, strict=True))


def _run(plan, fields, level, folder):
    count = len(fields['ndof'])
    batches = []
    for offset in range(0, count, 128):
        indices = offset + np.arange(128)
        indices[indices >= count] = 0
        values = {name: array[indices] for name, array in fields.items()}
        for step in plan.steps:
            args = {port: values[name] for port, name in step.inputs.items()}
            outputs = _launch(step.target, args, level, folder / f'{step.name}_{offset}')
            for port, name in step.outputs.items():
                spec = plan.values[name]
                assert outputs[port].dtype == spec.dtype
                values[name] = outputs[port].reshape(128, *spec.shape)
        batches.append(values)
    return {name: np.concatenate([batch[name] for batch in batches])[:count] for name in plan.values}


def _directions(case, search, mgrad):
    return metrics.check_newton_direction(*case, 'solve_newton@training', TABLE, level='kernel',
                                          search=search, Mgrad=mgrad)


def _verify(fields, cases, actual):
    np.testing.assert_array_equal(actual['not_spd'], 0)
    np.testing.assert_array_equal(actual['search'], -actual['Mgrad'])
    worst_factor = worst_direction = 0.
    for index, width in enumerate(fields['ndof']):
        for name in ('lower', 'inverse', 'Mgrad', 'search'):
            np.testing.assert_array_equal(actual[name][index, width:], 0)
        np.testing.assert_array_equal(np.triu(actual['lower'][index], 1), 0)
        if not width:
            continue
        matrix = fields['matrix'][index:index + 1, :width, :width]
        grad = fields['grad'][index:index + 1, :width]
        lower = actual['lower'][index:index + 1, :width, :width]
        expected, failed = numpy_ref.factor(matrix)
        assert not failed.any()
        close(lower, expected)
        close(actual['inverse'][index, :width], 1 / expected[0].diagonal())
        worst_factor = max(worst_factor, abs(lower - expected).max())
        mgrad = actual['Mgrad'][index:index + 1, :width]
        close(mgrad, numpy_ref.solve(expected, grad))
        check_residual(matrix, mgrad[..., None], grad[..., None], 'kernel')
        results = _directions(cases[index], actual['search'][index, :width], mgrad[0])
        assert len(results) == 2
        for result in results:
            assert result.ok, result.line()
            worst_direction = max(worst_direction, result.err)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_island_direction(count, level, tmp_path):
    from neuron_sim.solver.newton import cholesky_resident

    widths = [3, 1, 2, 0, 3, 2, 1]
    fields, cases = _batch([widths[index % len(widths)] for index in range(count)], 3)
    plan = cholesky_resident.build(nv=3)
    _verify(fields, cases, _run(plan, fields, level, tmp_path))


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 2, 5])
def test_static_capacity_and_empty_reuse(size, tmp_path):
    from neuron_sim.solver.newton import cholesky_resident

    plan = cholesky_resident.build(nv=size)
    for widths in ([size, 0], [0, 0], [0, size]):
        fields, cases = _batch(widths, size)
        _verify(fields, cases, _run(plan, fields, 'nki', tmp_path))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_wrong_island_factor_rejected(level, tmp_path):
    from neuron_sim.solver.newton import cholesky_resident

    fields, cases = _batch([3, 3], 3)
    plan = cholesky_resident.build(nv=3)
    actual = _run(plan, fields, level, tmp_path)
    _verify(fields, cases, actual)
    inputs = {name: np.repeat(array[:1], 128, axis=0) for name, array in fields.items()}
    for name in ('lower', 'inverse'):
        inputs[name] = np.repeat(actual[name][1:2], 128, axis=0)
    wrong = _launch(plan.steps[1].target, inputs, level, tmp_path / 'wrong')
    results = _directions(cases[0], wrong['search'][0], wrong['Mgrad'][0])
    assert len(results) == 2 and all(np.isfinite(item.err) and item.err > item.tol for item in results)


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
def test_bad_pivot_is_local(level, tmp_path):
    from neuron_sim.solver.newton import cholesky_resident

    fields, _ = _batch([1, 0, 1], 3)
    fields['matrix'][0, 0, 0] = -1
    actual = _run(cholesky_resident.build(nv=3), fields, level, tmp_path)
    np.testing.assert_array_equal(actual['not_spd'], [1, 0, 0])
    lower, _ = numpy_ref.factor(fields['matrix'][:1, :1, :1])
    close(actual['lower'][:1, :1, :1], lower)


@pytest.mark.simulator
def test_scoped_workspace_and_rounds(tmp_path):
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.solver.newton import cholesky_resident

    xml = '''<mujoco><worldbody><body><joint type="slide"/><joint/><geom size=".1"/></body>
             <body><joint/><geom size=".1"/></body></worldbody></mujoco>'''
    model = loader.put_model(mujoco.MjModel.from_xml_string(xml))
    child = cholesky_resident.build(model)
    stages, values, inputs = [], {}, {}
    for scope, matrix, grad, ndof in [('left', 'xpos', 'qvel', 'ncon'), ('right', 'xipos', 'qacc', 'solver_niter'),
                                      ('next_round', 'subtree_com', 'qfrc_smooth', 'flags')]:
        sources = dict(matrix=matrix, grad=grad, ndof=ndof)
        inputs.update({name: name for name in sources.values()})
        exports = {port: f'{scope}_{port}' for port in child.outputs}
        values.update({name: child.values[port] for port, name in exports.items()})
        stages.append(resident.Stage(scope, cholesky_resident.build(model), sources, exports))
    root = resident.Plan(inputs, values, tuple(stages), {})
    program = resident.build(model, root)
    assert len(set(program.slots.values())) == len(program.slots)
    assert len({id(step.kernel) for step in program.steps}) == 2
    storage = {}
    for repeat in range(2):
        program = resident.build(model, root)
        for index, stage in enumerate(stages):
            fields, cases = _batch([[3, 2, 0][(index + repeat) % 3]], 3, mass=2 + index + repeat)
            for port, name in stage.inputs.items():
                storage[name] = np.repeat(fields[port], 128, axis=0)
            factor, solve = program.steps[2 * index:2 * index + 2]
            for step in (factor, solve):
                args = {port: storage[program.slots.get(name, name)] for port, name in step.inputs.items()}
                outputs = _launch(step.kernel, args, 'nki', tmp_path)
                for port, name in step.outputs.items():
                    slot = program.slots[name]
                    storage.setdefault(slot, np.empty_like(outputs[port]))[:] = outputs[port]
            actual = {port: storage[program.slots[name]].reshape(128, *program.specs[name].shape)[:1]
                      for step in (factor, solve) for port, name in step.outputs.items()}
            _verify(fields, cases, actual)
    bad = replace(child.steps[1], inputs={**child.steps[1].inputs, 'lower': 'left/lower'})
    broken = replace(child, steps=(child.steps[0], bad))
    with pytest.raises(ValueError, match='undefined read'):
        resident.build(model, replace(root, steps=(stages[0], replace(stages[1], target=broken), stages[2])))
