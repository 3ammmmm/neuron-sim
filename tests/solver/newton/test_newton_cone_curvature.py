"""Replay the cone curvature kernel from its five input ports; only the parent grades the result."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_newton_cone_cross_term import DIRECTIONS, JAREF, rebuild_cone
from tests.support import fixtures as testing

MODULE = 'tests.solver.newton.test_newton_cone_curvature'
SEGMENT = 'solve_newton@training'


def freeze(path, nenv):
    from tests.solver.core.test_newton_cone_cross_term import rebuild_cone

    if nenv < 1:
        raise ValueError('nenv must be positive')
    _, source, _, data, ctx = rebuild_cone(np.float32)
    assert (source.ncon, source.nefc) == (1, 3) and data.efc_active.all()
    base = ctx.Jaref.repeat(nenv, axis=0)
    base[1::2, 2] *= -1
    reflected = base.copy()
    reflected[:, 1] *= -.5
    np.savez(path, efc_J=data.efc_J.repeat(nenv, axis=0), efc_D=data.efc_D.repeat(nenv, axis=0),
             efc_active=data.efc_active.repeat(nenv, axis=0), fri=ctx.fri[:, 0, :3].repeat(nenv, axis=0),
             Jaref=np.stack((base, reflected)))


def replay(path, level, records):
    from neuron_sim.solver.newton import newton_cone_curvature as curvature
    from neuron_sim.types import make_data_class
    from tests.constraint.core.test_efc_jac import compile_program
    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == set(curvature.BINDING.reads)
        fields = dict(packet)
    trials = fields.pop('Jaref')
    nenv, dim, dofs = fields['efc_J'].shape
    group = (nenv + 127) // 128
    kernel = curvature._build(dofs, group, dim)
    records.mkdir(parents=True, exist_ok=True)
    matrices = []
    for index, trial in enumerate(trials):
        ports = dict(fields, Jaref=trial, cone_curvature=np.zeros((nenv, dofs, dofs), np.float32))
        data = make_data_class(ports)(nenv=nenv, dtype=np.float32, **ports)
        if level == 'nki':
            with _testing.simulator_only():
                matrix = kernel.simulate(data).cone_curvature
        elif level == 'compiled':
            args, = kernel.batches(data)
            folder = records / str(index)
            folder.mkdir()
            actual, seconds, counts = compile_program(kernel, args, folder)
            assert actual.shape == (128, group, dofs, dofs)
            matrix = actual.reshape(-1, dofs, dofs)[:nenv]
        else:
            raise ValueError(level)
        assert matrix.shape == (nenv, dofs, dofs) and matrix.dtype == np.float32
        matrices.append(matrix)
    np.save(records / 'curvature.npy', np.stack(matrices), allow_pickle=False)


def references(trial, fixture):
    import mujoco

    from neuron_sim.solver.core.solver_common import reference as _solver
    from tests.solver.core.test_newton_cone_cross_term import DIRECTIONS
    from tests.support import fixtures as testing

    mjm, source, model, data, ctx = fixture
    center = _solver.update_constraint(model, data, replace(ctx, Jaref=trial[None]))
    block = center.h[0, 0, :3, :3]
    assert not center.active.any()
    jac = data.efc_J[0]
    slopes = []
    for direction in DIRECTIONS:
        forces = []
        for sign in (-1, 1):
            residual = trial + sign * np.asarray(direction) / 32
            mujoco.mj_constraintUpdate(mjm, source, residual, None)
            np.testing.assert_array_equal(source.efc_state, mujoco.mjtConstraintState.mjCNSTRSTATE_CONE.value)
            state = _solver.update_constraint(model, data, replace(ctx, Jaref=residual[None].astype(np.float32)))
            testing.assert_fields({'efc_force': state.efc_force}, {'efc_force': source.efc_force[None]},
                                  SEGMENT, dtype=np.float32)
            forces.append(source.efc_force.copy())
        slopes.append((forces[1] - forces[0]) * 16)
    return jac.T @ block @ jac, np.asarray(slopes, dtype=np.float32)


def compare(field, actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(SEGMENT, '*', {field: actual}, {field: expected})


def grade(matrix, trial, jac, fixture):
    centers, indices = np.unique(trial, axis=0, return_inverse=True)
    expected, slopes = map(np.stack, zip(*(references(center, fixture) for center in centers), strict=True))
    expected = expected[indices]
    slopes = slopes[indices]
    translation = jac[:, :, :3]
    row_matrix = translation @ matrix[:, :3, :3] @ translation.transpose(0, 2, 1)
    predicted = -row_matrix.transpose(0, 2, 1)[:, 1:]
    compare('efc_force', predicted, slopes)
    assert (predicted[:, :, 0] * slopes[:, :, 0] > 0).all()
    for axis in range(matrix.shape[-1]):
        compare('qfrc_constraint', -matrix[:, :, axis], -expected[:, :, axis])
        compare('efc_force', -(translation @ matrix[:, :3, axis, None])[..., 0],
                -(translation @ expected[:, :3, axis, None])[..., 0])
    np.testing.assert_array_equal(matrix[expected == 0], 0.)
    return predicted[:, 0, 0]


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
def test_frozen_pair(tmp_path, nenv, level):
    from tests.solver.core.test_newton_cone_cross_term import rebuild_cone

    path = tmp_path / 'contact.npz'
    freeze(path, nenv)
    path.chmod(0o444)
    records = tmp_path / level
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    result = subprocess.run([sys.executable, '-c', command, str(path), level, str(records)],
                            cwd=Path(__file__).resolve().parents[3], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    matrices = np.load(records / 'curvature.npy', allow_pickle=False)
    with np.load(path, allow_pickle=False) as packet:
        trials, jac = packet['Jaref'], packet['efc_J']
    np.testing.assert_array_equal(trials[0, :, [0, 2]], trials[1, :, [0, 2]])
    assert (trials[0, :, 1] != trials[1, :, 1]).all()
    fixture = rebuild_cone(np.float32)
    first, second = [grade(matrix, trial, jac, fixture) for matrix, trial in zip(matrices, trials, strict=True)]
    assert (first * second < 0).all()

    normal = jac[:, 0] != 0
    assert (normal.sum(axis=1) == 1).all() and not (normal[:, None] * jac[:, 1:]).any()
    uncoupled = np.where(normal[:, :, None] != normal[:, None, :], 0, matrices[0])
    with pytest.raises(AssertionError, match=r'efc_force: .* > '):
        grade(uncoupled, trials[0], jac, fixture)


def run(model, data, ctx, group, level, folder):
    from neuron_sim.solver.newton import newton_cone_curvature as curvature
    from tests.support import kernel_contract_checks as _testing

    count, dim, dofs = data.efc_J.shape
    fields = dict(efc_active=data.efc_active, efc_D=data.efc_D, Jaref=ctx.Jaref,
                  fri=ctx.fri[:, 0, :dim], efc_J=data.efc_J, cone_curvature=np.zeros((count, dofs, dofs), np.float32))
    packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    kernel = curvature.build(model, group, dim=dim)
    if level == 'sim':
        with _testing.simulator_only():
            return kernel.simulate(packet).cone_curvature
    chunks = []
    for index, args in enumerate(kernel.batches(packet)):
        path = folder / str(index)
        path.mkdir()
        output, seconds, counts = compile_program(kernel, args, path)
        chunks.append(output.reshape(-1, dofs, dofs))
    return np.concatenate(chunks)[:count]


@pytest.mark.parametrize('level', [pytest.param('sim', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
def test_contact_response(level, count, group, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm, source, model, base, base_ctx = rebuild_cone(np.float32)
    data = layout._select(base, np.zeros(count, int), count)
    cases = np.arange(count) % 9
    residual = np.array([JAREF, (6, 3, -2), (-6, 3, -2), JAREF, (-1, 0, 0), (0, 0, 0), (1, -2, 3),
                         (5, 3, -2), (-5, 3, -2)], np.float32)[cases]
    data.efc_active[cases == 3] = False
    ctx = _solver.init_context(model, data.replace(efc_aref=-residual), data.qacc)
    matrix = run(model, data, ctx, group, level, tmp_path)
    jac = data.efc_J
    block = ctx.h[:, 0, :3, :3].copy()
    for axis in range(3):
        block[:, axis, axis] += ctx.active[:, axis] * data.efc_D[:, axis]
    expected = jac.transpose(0, 2, 1) @ block @ jac
    np.testing.assert_array_equal(matrix[np.isin(cases, (1, 3, 5, 7))], 0.)

    translation = jac[:, :, :3]
    for direction in DIRECTIONS:
        for sign in (1, -1):
            delta = sign * np.array(direction, np.float32)
            velocity = translation.transpose(0, 2, 1) @ delta
            predicted = -(translation @ matrix[:, :3, :3] @ velocity[..., None])[..., 0]
            target = -(block @ delta)
            _testing.assert_kernel_fields('solve_newton@training', '*', {'efc_force': predicted}, {'efc_force': target})
            forces = []
            step = 1/32
            for side in (-1, 1):
                trial = np.asarray(JAREF) + side * step * delta.astype(np.float64)
                mujoco.mj_constraintUpdate(mjm, source, trial, None)
                perturbed = _solver.update_constraint(model, base,
                                                      replace(base_ctx, Jaref=trial[None].astype(np.float32)))
                from_c = source.efc_force[None].copy()
                testing.assert_fields({'efc_force': perturbed.efc_force}, {'efc_force': from_c},
                                      'solve_newton@training', dtype=np.float32)
                forces.append(from_c)
            slope = ((forces[1] - forces[0]) / (2 * step)).astype(np.float32)
            assert predicted[0, 0] * slope[0, 0] > 0
            _testing.assert_kernel_fields('solve_newton@training', '*', {'efc_force': predicted[:1]},
                                          {'efc_force': slope})
    for axis in range(model.nv):
        row_action = -(translation @ matrix[:, :3, axis, None])[..., 0]
        row_target = -(block @ jac[:, :, axis, None])[..., 0]
        _testing.assert_kernel_fields('solve_newton@training', '*', {'efc_force': row_action},
                                      {'efc_force': row_target})
        _testing.assert_kernel_fields('solve_newton@training', '*', {'qfrc_constraint': -matrix[:, :, axis]},
                                      {'qfrc_constraint': -expected[:, :, axis]})
    np.testing.assert_array_equal(matrix[expected == 0], 0.)


@pytest.mark.parametrize('level', [pytest.param('sim', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('dim', [4, 6])
def test_anisotropic_contact(dim, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm, *_ = rebuild_cone()
    mjm.pair_dim[:] = dim
    mjm.opt.impratio = 4
    mjm.pair_friction[:] = [.75, 1.1, .3, .25, .2]
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    residual = np.array([1, 3, -2, -4, 1, 2], np.float32)[:dim]
    jac = np.eye(dim, model.nv, dtype=np.float32)[None]
    data = data.replace(efc_J=jac, efc_aref=-residual[None])
    ctx = _solver.init_context(model, data, np.zeros_like(data.qacc))
    matrix = run(model, data, ctx, 1, level, tmp_path)
    for axis in range(dim):
        delta = jac[0, axis, :dim]
        forces = []
        for sign in (-1, 1):
            mujoco.mj_constraintUpdate(mjm, source, (residual + sign*delta/128).astype(np.float64), None)
            forces.append(source.efc_force.copy())
        slope = ((forces[1] - forces[0])*64).astype(np.float32)
        _testing.assert_kernel_fields('solve_newton@training', '*', {'efc_force': -matrix[0, :dim, axis]},
                                      {'efc_force': slope})


@pytest.mark.simulator
def test_caller_ownership():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_cone_curvature as curvature

    context = _conv.Context(2)
    inputs = [context.temp(8, width) for width in (1, 1, 1, 1, 5)]
    before = context.live
    result = curvature.emit(context, *(tile.rows(1, 6) for tile in inputs))
    assert result.shape == (5, 5) and not context.instructions['DMA']
    context.release(result)
    assert context.live == before and all(tile.slot not in context.free for tile in inputs)


@pytest.mark.simulator
@pytest.mark.compiled
def test_build_contract():
    from neuron_sim.solver.newton import newton_cone_curvature as curvature
    from tests.support import kernel_contract_checks as _testing

    name = curvature.BINDING.segment
    peak = _testing.check_capacity(name, 'humanoid', 1)
    assert _testing.check_capacity(name, 'humanoid', 4) == 4 * peak
    _testing.check_compiles(name, 'humanoid')
