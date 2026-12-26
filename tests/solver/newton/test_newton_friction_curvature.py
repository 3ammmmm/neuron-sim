"""Replay two trial accelerations against one immutable friction-loss row."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import ConstraintType, make_data_class
from tests.support import fixtures as testing

MODULE = 'tests.solver.newton.test_newton_friction_curvature'


@pytest.fixture(params=[np.float32, np.float64])
def friction_problem(request):
    dtype = request.param
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
      <geom size=".1"/></body></worldbody><tendon><fixed frictionloss="6144">
      <joint joint="x" coef="2"/><joint joint="y" coef="-1"/></fixed></tendon></mujoco>''')
    model = loader.put_model(mjm).cast(dtype)
    sources = testing.staged(mjm, testing.states(mjm, 2), 'mj_forward')
    data = loader.put_data(mjm, sources, model, dtype)
    assert data.efc_active.shape == (2, 1) and data.efc_active.all()
    return model, data.replace(efc_D=np.array([[2048], [12288]], dtype=dtype), efc_aref=np.zeros_like(data.efc_aref))


@pytest.mark.parametrize('fraction', [pytest.param(0.75, id='quadratic'), pytest.param(1.5, id='positive'),
                                      pytest.param(-1.5, id='negative'), pytest.param((-0.5, -3), id='mixed')])
@pytest.mark.parametrize('axis', [0, 1])
def test_reference_force_difference(friction_problem, fraction, axis):
    model, data = friction_problem
    jacobian = data.efc_J[:, 0]
    weight, loss = data.efc_D[:, 0], data.efc_frictionloss[:, 0]
    bound = loss / weight
    fraction = np.broadcast_to(np.asarray(fraction, dtype=weight.dtype), bound.shape)
    quadratic = np.abs(fraction) < 1
    center = np.zeros_like(jacobian)
    center[:, 0] = fraction * bound / jacobian[:, 0]
    residual = (jacobian * center).sum(axis=1)
    curvature = friction_curvature(jacobian, weight, loss, residual)
    offset = np.zeros_like(center)
    offset[:, axis] = 1 / 32
    lower, upper = center - offset, center + offset
    before = init_context(model, data, lower)
    after = init_context(model, data, upper)
    for endpoint in (before, after):
        jar = endpoint.Jaref[:, 0]
        assert (np.abs(jar[quadratic]) < bound[quadratic]).all()
        assert (np.sign(fraction[~quadratic]) * jar[~quadratic] > bound[~quadratic]).all()
    difference = after.qfrc_constraint - before.qfrc_constraint
    np.testing.assert_array_equal(after.qfrc_constraint[~quadratic], before.qfrc_constraint[~quadratic])
    predicted = -np.einsum('eij,ej->ei', curvature, upper - lower)
    assert (difference[quadratic, 1 - axis] != 0).all()
    np.testing.assert_array_equal(np.sign(predicted[quadratic]), np.sign(difference[quadratic]))
    testing.assert_fields({'qfrc_constraint': predicted}, {'qfrc_constraint': difference},
                          'solve_newton@training', dtype=jacobian.dtype)


def actual_matrix(kernel, inputs, level, folder):
    from tests.support import kernel_contract_checks as _testing
    if level == 1:
        with _testing.simulator_only():
            return kernel.simulate(inputs).curvature
    from tests.support import compiled as compiled_support

    compiler = compiled_support.fresh()
    batch, = kernel.batches(inputs)
    neff, result = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    return result.reshape(-1, *inputs.curvature.shape[1:])[:inputs.nenv]


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('fractions,count,group', [((.75,), 7, 1), ((1.5,), 1, 1), ((-1.5,), 7, 1),
                                                   ((-.5, -3, .75), 129, 2)],
                         ids=['quadratic', 'positive', 'negative', 'mixed'])
def test_kernel_force_difference(fractions, count, group, level, tmp_path):
    from neuron_sim.solver.newton.newton_friction_curvature import kernel as curvature

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
      <geom size=".1"/></body></worldbody><tendon><fixed frictionloss="6144">
      <joint joint="x" coef="2"/><joint joint="y" coef="-1"/></fixed></tendon></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, count), 'mj_forward'), model, np.float32)
    assert data.efc_active.shape == (count, 1) and data.efc_active.all()
    weight = np.resize(np.array([2048, 12288], np.float32), count)
    data = data.replace(efc_D=weight[:, None], efc_aref=np.zeros_like(data.efc_aref))
    jac = data.efc_J[:, 0]
    loss = data.efc_frictionloss[:, 0]
    bound = loss / weight
    fraction = np.resize(np.asarray(fractions, np.float32), count)
    quadratic = np.abs(fraction) < 1
    center = np.zeros_like(jac)
    center[:, 0] = fraction * bound / jac[:, 0]
    state = init_context(model, data, center)
    np.testing.assert_array_equal(state.active[:, 0], quadratic)
    fields = dict(efc_J=jac, efc_D=weight, quadratic=state.active[:, 0],
                  curvature=np.zeros((count, model.nv, model.nv), np.float32))
    inputs = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    actual = actual_matrix(curvature.build(model, group), inputs, level, tmp_path)
    for axis in (0, 1):
        offset = np.zeros_like(center)
        offset[:, axis] = 1 / 32
        lower, upper = center - offset, center + offset
        before, after = (init_context(model, data, point) for point in (lower, upper))
        for endpoint in (before, after):
            residual = endpoint.Jaref[:, 0]
            assert (np.abs(residual[quadratic]) < bound[quadratic]).all()
            assert (np.sign(fraction[~quadratic]) * residual[~quadratic] > bound[~quadratic]).all()
        difference = after.qfrc_constraint - before.qfrc_constraint
        np.testing.assert_array_equal(after.qfrc_constraint[~quadratic], before.qfrc_constraint[~quadratic])
        predicted = -np.einsum('eij,ej->ei', actual, upper - lower)
        testing.assert_fields({'qfrc_constraint': predicted}, {'qfrc_constraint': difference},
                              'solve_newton@training', dtype=np.float32)
        assert (difference[quadratic, 1 - axis] != 0).all()
        np.testing.assert_array_equal(np.sign(predicted[quadratic]), np.sign(difference[quadratic]))
    expected = friction_curvature(jac, weight, loss, state.Jaref[:, 0])
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
def test_public_build():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton.newton_friction_curvature import kernel as curvature

    name = curvature.BINDING.segment
    peak = _testing.check_capacity(name, 'pendula', 1)
    assert 0 < peak * 2 == _testing.check_capacity(name, 'pendula', 2)
    assert _testing.check_compiles(name, 'pendula') > 0


def freeze(path, nenv):
    import mujoco

    from neuron_sim.runtime import loader
    from neuron_sim.solver.newton.newton_friction_curvature.reference import friction_curvature
    from neuron_sim.solver.core.solver_common.reference import init_context

    if nenv < 1:
        raise ValueError('nenv must be positive')
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
      <geom size=".1"/></body></worldbody><tendon><fixed frictionloss="6144">
      <joint joint="x" coef="2"/><joint joint="y" coef="-1"/></fixed></tendon></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.staged(mjm, testing.states(mjm, nenv), 'mj_forward')
    data = loader.put_data(mjm, sources, model, np.float32)
    weight = np.resize(np.array([2048, 12288], np.float32), nenv)
    assert data.efc_active.shape == (nenv, 1) and data.efc_active.all()
    jac, loss = data.efc_J[:, 0], data.efc_frictionloss[:, 0]
    bound = loss / weight
    data = data.replace(efc_D=weight[:, None], efc_aref=2 * bound[:, None])
    transitions = np.array([[.75, 1.5], [-1.5, -.75], [.5, -1.5]], np.float32)
    fractions = transitions[np.arange(nenv) % len(transitions)].T
    trials = np.zeros((2, nenv, model.nv), np.float32)
    trials[:, :, 0] = (fractions * bound + data.efc_aref[:, 0]) / jac[:, 0]
    offsets = np.eye(model.nv, dtype=np.float32) / 32
    matrices, differences = [], []
    for trial, fraction in zip(trials, fractions, strict=True):
        center = init_context(model, data, trial)
        quadratic = np.abs(fraction) < 1
        np.testing.assert_array_equal(center.active[:, 0], quadratic)
        matrices.append(friction_curvature(jac, weight, loss, center.Jaref[:, 0]))
        forces = []
        for axis, offset in enumerate(offsets):
            lower, upper = (init_context(model, data, point) for point in (trial - offset, trial + offset))
            for state in (lower, upper):
                residual = state.Jaref[:, 0]
                assert (np.abs(residual[quadratic]) < bound[quadratic]).all()
                assert (np.sign(fraction[~quadratic]) * residual[~quadratic] > bound[~quadratic]).all()
            np.testing.assert_array_equal(lower.qfrc_constraint[~quadratic], upper.qfrc_constraint[~quadratic])
            difference = upper.qfrc_constraint - lower.qfrc_constraint
            assert (difference[quadratic, 1 - axis] != 0).all()
            forces.append(difference)
        differences.append(forces)
    np.savez(path, efc_type=data.efc_type[:, 0], efc_id=data.efc_id[:, 0],
             efc_J=jac, efc_D=weight, efc_active=data.efc_active[:, 0], efc_aref=data.efc_aref[:, 0],
             efc_frictionloss=loss, qacc=trials, offsets=offsets, expected=matrices, force_difference=differences)


def check_force(matrix, trial, offsets, differences):
    for offset, difference in zip(offsets, differences, strict=True):
        delta = (trial + offset) - (trial - offset)
        predicted = -np.einsum('eij,ej->ei', matrix, delta)
        testing.assert_fields({'qfrc_constraint': predicted}, {'qfrc_constraint': difference},
                              'solve_newton@training', dtype=np.float32)
        np.testing.assert_array_equal(np.sign(predicted), np.sign(difference))


def replay(path, level, records):
    from neuron_sim.solver.newton.newton_friction_curvature import kernel as curvature

    with np.load(path, allow_pickle=False) as packet:
        jac, weight = packet['efc_J'], packet['efc_D']
        nenv, dofs = jac.shape
        np.testing.assert_array_equal(packet['efc_type'], ConstraintType.FRICTION_TENDON)
        np.testing.assert_array_equal(packet['efc_id'], 0)
        program = curvature.build(SimpleNamespace(nv=dofs), (nenv + 127) // 128)
        for index, trial in enumerate(packet['qacc']):
            residual = np.einsum('ev,ev->e', jac, trial) - packet['efc_aref']
            quadratic = packet['efc_active'] & (np.abs(residual) < packet['efc_frictionloss'] / weight)
            fields = dict(efc_J=jac, efc_D=weight, quadratic=quadratic,
                          curvature=np.zeros((nenv, dofs, dofs), np.float32))
            inputs = make_data_class(fields)(nenv=nenv, dtype=np.float32, **fields)
            folder = records / level / str(index)
            folder.mkdir(parents=True, exist_ok=True)
            matrix = actual_matrix(program, inputs, 1 if level == 'nki' else 2, folder)
            np.save(folder / 'curvature.npy', matrix, allow_pickle=False)
            check_force(matrix, trial, packet['offsets'], packet['force_difference'][index])
            np.testing.assert_array_equal(matrix, packet['expected'][index], strict=True)


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_frozen_replay(tmp_path, nenv, level):
    path = tmp_path / 'row.npz'
    freeze(path, nenv)
    path.chmod(0o444)
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    result = subprocess.run([sys.executable, '-c', command, str(path), level, str(tmp_path)],
                            cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    previous = np.load(tmp_path / level / '0' / 'curvature.npy', allow_pickle=False)
    with np.load(path, allow_pickle=False) as packet, pytest.raises(AssertionError, match=r'qfrc_constraint: .* > '):
        check_force(previous, packet['qacc'][1], packet['offsets'], packet['force_difference'][1])
