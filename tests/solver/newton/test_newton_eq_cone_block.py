from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.newton.newton_eq_cone_block.reference import eq_cone_block
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.core.test_newton_cone_cross_term import JAREF
from tests.solver.newton.test_newton_mass_base import product


def reference_blocks(mjm, source, jar):
    """Reconstruct each column independently from C mass products and contact forces."""
    start = source.contact.efc_address[0]
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    equality = sum(weight * np.outer(row, row) for weight, row in zip(source.efc_D[:start], jac[:start], strict=True))
    mass, contact = [], []
    step = 2.**-16
    for axis in np.eye(mjm.nv):
        mass.append(product(mjm, source, axis))
        forces = []
        for delta in (-step, step):
            mujoco.mj_constraintUpdate(mjm, source, jar + delta * (jac @ axis), None)
            np.testing.assert_array_equal(source.efc_state[start:], mujoco.mjtConstraintState.mjCNSTRSTATE_CONE.value)
            forces.append(source.efc_force[start:].copy())
        contact.append(jac[start:].T @ ((forces[0] - forces[1]) / (2 * step)))
    return np.column_stack(mass), equality, np.column_stack(contact)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('masks', [[(True, True)], [(True, False), (False, True), (True, True), (False, False)]],
                         ids=['mixed', 'ablations'])
def test_shared_block(dtype, masks):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="elliptic" solver="Newton" impratio="1"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .125"/>
        <body name="ball" pos="0 0 .15625"><freejoint/>
          <geom name="sphere" pos="0 0 -.0625" size=".125" mass="1"/></body>
      </worldbody><contact><pair geom1="floor" geom2="sphere" condim="3" friction="1 2 .01 .01 .01"/></contact>
      <equality><connect body1="ball" anchor="0 0 .25"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert (source.ncon, source.contact.efc_address[0], source.nefc) == (1, 3, 6)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source] * len(masks), model, dtype)
    raw = data.M.copy()
    jar = np.array([.25, -.5, 1., *JAREF], dtype=dtype)
    residuals = np.tile(jar, (len(masks), 1))
    for env, (eq_on, cone_on) in enumerate(masks):
        data.efc_active[env, :3] = eq_on
        data.efc_active[env, 3:] = cone_on
    ctx = _solver.init_context(model, data, data.qacc)
    ctx = _solver.update_constraint(model, data, replace(ctx, Jaref=residuals))
    actual = eq_cone_block(model, data, ctx)
    mujoco.mj_constraintUpdate(mjm, source, jar.astype(np.float64), None)
    force = np.stack([np.r_[source.efc_force[:3] * eq_on, source.efc_force[3:] * cone_on] for eq_on, cone_on in masks])
    testing.assert_fields({'efc_force': ctx.efc_force}, {'efc_force': force}, 'solve_newton@training', dtype=dtype)
    mass, equality, contact = reference_blocks(mjm, source, jar.astype(np.float64))
    assert np.any(np.triu((mass != 0) & (equality != 0) & (contact != 0), k=1))
    expected = np.stack([mass + eq_on * equality + cone_on * contact for eq_on, cone_on in masks])
    assert actual.shape == expected.shape and actual.dtype == dtype
    testing.assert_fields({'M': actual}, {'M': expected}, 'crb', dtype=dtype)
    np.testing.assert_array_equal(data.M, raw)


@pytest.fixture(scope='module')
def shared_dofs():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <option cone="elliptic" solver="Newton" impratio="1"/>
      <worldbody><geom name="floor" type="plane" size="1 1 .125"/>
        <body name="ball" pos="0 0 .15625"><freejoint/>
          <geom name="sphere" pos="0 0 -.0625" size=".125" mass="1"/></body>
      </worldbody><contact><pair geom1="floor" geom2="sphere" condim="3" friction="1 2 .01 .01 .01"/></contact>
      <equality><connect body1="ball" anchor="0 0 .25"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    jar = np.array([.25, -.5, 1., *JAREF], np.float32)
    blocks = reference_blocks(mjm, source, jar.astype(np.float64))
    assert all(block[0, 4] != 0 for block in blocks)
    return mjm, source, loader.put_model(mjm).cast(np.float32), jar, blocks


@pytest.mark.parametrize('level', [pytest.param('sim', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,count,group', [(0, 1, 1), (1, 7, 1), (2, 7, 1), (3, 129, 2)],
                         ids=['mass', 'equality', 'cone', 'mixed'])
def test_curvature(shared_dofs, level, mode, count, group, tmp_path):
    from neuron_sim.solver.newton.newton_eq_cone_block import kernel
    from tests.support import kernel_contract_checks as _testing

    mjm, source, model, jar, (mass, equality, contact) = shared_dofs
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    modes = (mode + np.arange(count)) % 4 if mode == 3 else np.full(count, mode)
    eq_on, cone_on = (modes & 1) != 0, (modes & 2) != 0
    data.efc_active[:, :3] = eq_on[:, None]
    data.efc_active[:, 3:] = cone_on[:, None]
    ctx = _solver.init_context(model, data, data.qacc)
    ctx = _solver.update_constraint(model, data, replace(ctx, Jaref=np.tile(jar, (count, 1))))
    numpy_ref = eq_cone_block(model, data, ctx)
    expected = mass + eq_on[:, None, None] * equality + cone_on[:, None, None] * contact
    fields = dict(M=data.M, efc_J=data.efc_J, efc_D=data.efc_D, active=ctx.active, efc_active=data.efc_active,
                  Jaref=ctx.Jaref, fri=ctx.fri[:, 0, :3], curvature=np.full_like(numpy_ref, np.nan))
    packet = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    program = kernel.build(model, group)
    if level == 'sim':
        with _testing.simulator_only():
            actual = program.simulate(packet).curvature
    else:
        args, = program.batches(packet)
        output, _, counts = compile_program(program, args, tmp_path)
        actual = output.reshape(-1, model.nv, model.nv)[:count]
    _testing.assert_kernel_fields('crb', '*', {'M': actual}, {'M': numpy_ref})
    testing.assert_fields({'M': actual}, {'M': expected}, 'crb', dtype=np.float32)


@pytest.mark.simulator
def test_caller_owns_block(shared_dofs):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.newton_eq_cone_block import kernel

    model = shared_dofs[2]
    program = kernel.build(model)
    cx = _conv.Context(1)
    fields = [cx.temp(shape[2], shape[3] if len(shape) == 4 else 1, dtype)
              for shape, dtype in zip(program.shapes, program.dtypes, strict=True)]
    before = cx.live
    block = kernel.emit(cx, model, *fields)
    assert block.shape == (model.nv, model.nv) and cx.instructions['DMA'] == 0
    cx.release(block)
    assert cx.live == before and all(field.slot not in cx.free for field in fields)
