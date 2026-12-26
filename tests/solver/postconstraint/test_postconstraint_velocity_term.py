"""Local velocity product checked against the reference and MuJoCo C cacc, simulated, compiled and in NumPy.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_data, put_model
from tests.support.fixtures import assert_fields, staged
from neuron_sim.rigid.core.com_vel import reference as com_vel
from neuron_sim.solver.postconstraint.postconstraint_velocity_term.reference import postconstraint_velocity_term


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint.postconstraint_velocity_term import kernel as _postconstraint_velocity_term

    cx = _conv.Context(group)
    direction, speed = cx.temp(model.nv, 6), cx.temp(model.nv, 1)
    local = _postconstraint_velocity_term.emit(cx, model, direction, speed)
    assert cx.live == 4 * group * (7 * model.nv + 6 * model.nbody)
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0
    shapes, ops, dst = tuple(cx.shapes), tuple(cx.ops), local.slot

    @nki.jit
    def kernel(cdof_dot, qvel):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=cdof_dot)
        nisa.dma_copy(dst=slots[1], src=qvel.reshape(shapes[1]))
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return kernel, cx


def _samples(nenv):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><default><geom size=".1"/></default><worldbody>
        <body><joint axis="0 0 1"/><joint type="slide" axis="1 0 0"/><geom/>
          <body pos=".3 0 .2"><geom/><body pos="0 .4 0"><joint axis="0 1 0"/>
            <joint axis="1 0 0"/><geom/></body></body></body></worldbody></mujoco>''')
    directions, speeds, accelerations = [], [], []
    for lane in range(nenv):
        case = lane % (3 + mjm.nv)
        state = mujoco.MjData(mjm)
        state.qpos[:] = [.3, -.2, .4, -.5]
        state.qvel[:] = [2.5, -1.25, .75, -2.]
        if case == 0:
            state.qvel[:] = 0
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_comVel(mjm, state)
        if case == 2:
            state.qvel[1] += 1.5
        elif case >= 3:
            state.cdof_dot[case - 3] += np.array([1, -2, 3, -4, 5, -6]) * (1 + lane / nenv)
        state.qacc[:] = 0
        mujoco.mj_rnePostConstraint(mjm, state)
        directions.append(state.cdof_dot.copy())
        speeds.append(state.qvel.copy())
        accelerations.append(state.cacc.copy())
    return put_model(mjm), np.float32(directions), np.float32(speeds), np.stack(accelerations)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_velocity_term(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model, cdof_dot, qvel, cacc = _samples(nenv)
    expected = postconstraint_velocity_term(model, cdof_dot, qvel)
    group = (nenv + 127) // 128
    kernel, cx = _wrapper(model, group)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in (cdof_dot, qvel)]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    assert output.shape == (128, group, model.nbody, 6) and output.dtype == np.float32
    actual = output.reshape(-1, model.nbody, 6)[:nenv]
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cacc': actual}, {'cacc': expected})
    reconstructed = cacc[:, model.body_parentid].astype(np.float32) + actual
    assert_fields({'cacc': reconstructed}, {'cacc': cacc}, 'rne_postconstraint', dtype=np.float32)


def _cacc(mjm, sources):
    states = staged(mjm, sources, 'mj_comVel')
    for state in states:
        state.qacc.fill(0)
        mujoco.mj_rnePostConstraint(mjm, state)
    return np.stack([state.cacc for state in states])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('speeds', [(0,), (1,), (-0.5, 0, 1.5)], ids=['rest', 'moving', 'mixed'])
def test_reconstruct_cacc(dtype, speeds):
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><default><geom size=".1" contype="0" conaffinity="0"/></default>
        <worldbody><body><joint axis="0 0 1"/><joint type="slide" axis="1 0 0"/><geom/>
          <body pos=".3 0 .2"><joint axis="0 1 0"/><joint axis="1 0 0"/><geom/>
            <body pos="0 .4 0"><geom/></body>
          </body>
        </body></worldbody></mujoco>''')
    moving, resting = [], []
    for env, speed in enumerate(speeds):
        state = mujoco.MjData(mjm)
        state.qpos[:] = [0.3 + 0.1 * env, -0.2, 0.4, -0.5]
        state.qvel[:] = speed * np.array([2.5, -1.25, 0.75, -2.0])
        rest = mujoco.MjData(mjm)
        rest.qpos[:] = state.qpos
        moving.append(state)
        resting.append(rest)

    positioned = staged(mjm, moving, 'mj_fwdPosition')
    model = put_model(mjm).cast(dtype)
    velocity = com_vel.run(model, put_data(mjm, positioned, model, dtype))
    local = postconstraint_velocity_term(model, velocity.cdof_dot, velocity.qvel)
    assert local.shape == (len(speeds), mjm.nbody, 6) and local.dtype == dtype

    expected = _cacc(mjm, positioned)
    baseline = _cacc(mjm, staged(mjm, resting, 'mj_fwdPosition'))
    parent_delta = (expected - baseline)[:, mjm.body_parentid]
    reconstructed = baseline.astype(dtype) + parent_delta.astype(dtype) + local
    assert_fields({'cacc': reconstructed}, {'cacc': expected}, 'rne_postconstraint', dtype=dtype)
