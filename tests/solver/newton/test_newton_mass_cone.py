from copy import copy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.newton.newton_mass_elliptic import mass_elliptic
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.newton import test_newton_mass_elliptic as reference
from tests.solver.core.test_newton_cone_cross_term import JAREF
from tests.solver.newton.test_newton_mass_base import product
from tests.support import fixtures as testing

contact = reference.contact


def c_columns(mjm, state, residual, enabled):
    jac = state.efc_J.reshape(3, mjm.nv)
    step = 2.**-16
    mass = np.column_stack([product(mjm, state, basis) for basis in np.eye(mjm.nv)])
    slope = np.zeros_like(jac)
    if enabled:
        for axis, delta in enumerate(jac.T):
            forces = []
            for offset in (-step, step):
                mujoco.mj_constraintUpdate(mjm, state, residual + offset * delta, None)
                forces.append(state.efc_force.copy())
            slope[:, axis] = (forces[1] - forces[0]) / (2 * step)
    return mass, slope


@pytest.mark.parametrize('level', [pytest.param('sim', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
def test_full_block(contact, level, count, group, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_mass_cone as kernel

    mjm, source = contact
    model = loader.put_model(mjm).cast(np.float32)
    changed = copy(source)
    address = mjm.M_rowadr[4]
    assert mjm.M_colind[address] == 0 and changed.M[address] != 0
    changed.M[address] *= -1
    cases = np.arange(count) % 6
    states = [changed if case == 2 else source for case in cases]
    residual = np.array([JAREF, (1, -3, -2), JAREF, (1, 0, 0), JAREF, (-1, 0, 0)], np.float32)[cases]
    data = loader.put_data(mjm, states, model, np.float32)
    data.efc_active[cases == 4] = False
    ctx = _solver.init_context(model, data, data.qacc)
    ctx = _solver.update_constraint(model, data, replace(ctx, Jaref=residual))
    expected = mass_elliptic(model, data, ctx)
    fields = dict(M=data.M, efc_active=data.efc_active, efc_D=data.efc_D, Jaref=residual, fri=ctx.fri[:, 0, :3],
                  efc_J=data.efc_J, mass_cone=np.full_like(expected, np.nan))
    packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    program = kernel.build(model, group)
    if level == 'sim':
        with _testing.simulator_only():
            actual = program.simulate(packet).mass_cone
        padded, valid = layout.pad(packet, group)
        padded.M[~valid] = np.nan
        padded.efc_J[~valid] = np.nan
        np.testing.assert_array_equal(program.simulate(padded).mass_cone[valid], actual)
    else:
        args, = program.batches(packet)
        output, _, counts = compile_program(program, args, tmp_path)
        actual = output.reshape(-1, model.nv, model.nv)[:count]
    _testing.assert_kernel_fields('crb', '*', {'M': actual}, {'M': expected})

    samples = [c_columns(mjm, states[index], residual[index], data.efc_active[index].any())
               for index in np.unique(cases)]
    mass, slopes = (np.stack(values)[cases] for values in zip(*samples, strict=True))
    jac = data.efc_J
    full = mass - jac.transpose(0, 2, 1) @ slopes
    testing.assert_fields({'M': actual}, {'M': full}, 'crb', dtype=np.float32)
    predicted = -jac[:, :, :3] @ (actual - mass.astype(np.float32))[:, :3, :]
    _testing.assert_kernel_fields('solve_newton@training', '*', {'efc_force': predicted},
                                  {'efc_force': slopes.astype(np.float32)})
    off = np.isin(cases, (3, 4))
    np.testing.assert_array_equal(actual[off], mass[off].astype(np.float32))
    assert mass[0, 4, 0] != 0 and full[0, 4, 0] != mass[0, 4, 0] and slopes[0, 0, 0] != 0
    if count > 1:
        assert mass[0, 4, 0] == -mass[2, 4, 0] and slopes[0, 0, 1] * slopes[1, 0, 1] < 0


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_mass_cone as kernel

    _testing.check_capacity(kernel.BINDING.segment, 'humanoid', group)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_mass_cone as kernel

    assert _testing.check_compiles(kernel.BINDING.segment, 'pendula') > 0


@pytest.mark.simulator
def test_inline_ownership(contact):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_mass_cone as kernel

    model = loader.put_model(contact[0])
    cx = _conv.Context(1)
    matrix = cx.temp(model.nC, 1)
    fields = [cx.temp(7, width) for width in (1, 1, 1, 1, model.nv)]
    before = cx.live
    result = kernel.emit(cx, model, matrix, *(field.rows(2, 3) for field in fields))
    assert result.shape == (model.nv, model.nv) and not cx.instructions['DMA']
    cx.release(result)
    assert cx.live == before and all(field.slot not in cx.free for field in (matrix, *fields))
