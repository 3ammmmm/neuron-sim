"""Connect and weld equality body wrenches checked against the reference and MuJoCo C, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force


def _wrapper(model, group, sizes):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_equality_force as _postconstraint_equality_force

    cx = _conv.Context(group)
    inputs = [cx.temp(*size) for size in sizes]
    result = _postconstraint_equality_force.emit(cx, model, *inputs)
    assert cx.live == 4 * group * (sum(rows * cols for rows, cols in sizes) + model.nbody * 6)
    assert cx.instructions['DMA'] == 0
    shapes, ops, dst = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(efc_force, xpos, xquat, subtree_com):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, value in enumerate((efc_force, xpos, xquat, subtree_com)):
            nisa.dma_copy(dst=slots[index], src=value)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return kernel, cx


def _fixture(sites, nenv):
    weld = ('site1="near" site2="end"' if sites else
            'body1="child" body2="right" anchor=".5 -.25 0" relpose=".25 .5 -.125 .5 -.5 .5 .5"')
    connect = ('site1="near" site2="end"' if sites else 'body1="child" body2="right" anchor=".25 -.5 1"')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom size=".25" mass="1" contype="0" conaffinity="0"/>
        </default><worldbody><body><freejoint/><geom/><body name="child" pos="1 0 0">
        <joint name="slide" type="slide"/><geom/><site name="near" pos=".25 -.5 1" quat="0 1 0 0"/>
        </body></body><body name="right" pos="-1 .5 0"><freejoint/><geom/>
        <site name="end" pos=".5 .25 -.25" quat=".5 .5 -.5 .5"/></body></worldbody>
        <equality><weld {weld} torquescale="2.5"/><connect {connect}/>
        <connect body1="child" body2="right" anchor="-.5 .75 .125"/><connect body1="right" anchor="1 .5 0"/>
        <joint joint1="slide"/></equality></mujoco>''')
    states = []
    for lane in range(nenv):
        case = lane % 7 if nenv > 1 else 5
        state = mujoco.MjData(mjm)
        state.qpos[3:7] = (0, 0, 0, 1) if case in (2, 4) else (.5, .5, .5, -.5)
        state.qpos[-4:] = (0, 0, 1, 0)
        state.eq_active[2] = case in (1, 5)
        mujoco.mj_forward(mjm, state)
        state.efc_force[:] = 0
        linear = np.array([2, -3, 5]) * (1 + lane // 7)
        if case in (0, 1, 2, 5):
            state.efc_force[state.efc_id == (2 if case == 1 else 1)] = linear
        if case in (3, 4, 5):
            state.efc_force[state.efc_id == 0] = [*(linear if case == 5 else (0, 0, 0)), 3, -1, 4]
        if case == 5:
            state.efc_force[state.efc_id == 3] = [-1, 2, 3]
        state.efc_force[state.efc_id == 4] = 19
        mujoco.mj_rnePostConstraint(mjm, state)
        states.append(state)
    model = put_model(mjm)
    data = put_data(mjm, states, model, np.float32)
    fields = data.efc_force, data.xpos, data.xquat, data.subtree_com
    return model, fields, np.stack([state.cfrc_ext for state in states])


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('sites,nenv', [(False, 1), (False, 7), (True, 129)])
def test_equality_wrenches(sites, nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model, fields, c_reference = _fixture(sites, nenv)
    expected = equality_body_force(model, *fields)
    if nenv >= 7:
        for other in (1, 2):
            np.testing.assert_array_equal(expected[0, :, 3:], expected[other, :, 3:])
            assert not np.array_equal(expected[0, :, :3], expected[other, :, :3])
        np.testing.assert_array_equal(expected[3:5, :, 3:], 0.)
        assert expected[3, :, :3].any() and not np.array_equal(expected[3], expected[4])
        np.testing.assert_array_equal(expected[6], 0.)
    group = (nenv + 127) // 128
    sizes = [(field.shape[1], field.shape[2] if field.ndim == 3 else 1) for field in fields]
    kernel, cx = _wrapper(model, group, sizes)
    lanes = np.minimum(np.arange(128 * group), nenv - 1)
    args = [field[lanes].reshape(128, group, *size) for field, size in zip(fields, sizes, strict=True)]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    assert output.shape == (128, group, model.nbody, 6)
    actual = output.reshape(-1, model.nbody, 6)[:nenv]
    got = {'cfrc_ext': actual}
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_ext': expected})
    testing.assert_fields(got, {'cfrc_ext': c_reference}, 'rne_postconstraint', dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)
