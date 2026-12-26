from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled as compiled_support
from neuron_sim.runtime.loader import put_model
from tests.support.fixtures import assert_fields
from neuron_sim.solver.postconstraint.postconstraint_fixed_child_acc import postconstraint_fixed_child_acc


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postacc_fixed_child as _postacc_fixed_child

    cx = _conv.Context(group)
    given = cx.temp(model.nbody, 6)
    result = _postacc_fixed_child.emit(cx, model, given)
    assert result.slot != given.slot and cx.instructions['DMA'] == 0
    assert cx.peak == 48 * group * model.nbody <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    src, dst = given.slot, result.slot

    @nki.jit
    def kernel(cacc):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[src], src=cacc)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return kernel


def _fixture(mode, nenv):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><compiler fusestatic="false"/>
      <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><body name="base"><freejoint/><geom/>
        <body name="mount"><body name="branch"><joint name="hinge"/>
          <joint name="slide" type="slide" axis="1 2 3"/><geom/>
          <body name="leaf" pos="1 0 0"/></body></body>
        <body name="fixed" pos="1 2 0" euler="0 30 45"><body name="tip" pos="0 -1 0"/></body>
        <body name="sibling" pos="0 2 0"/></body><body name="anchored"/></worldbody></mujoco>''')
    if mode != 'mixed':
        mjm.opt.gravity[:] = 0
    model = put_model(mjm)
    for child, parent in [('mount', 'base'), ('leaf', 'branch'), ('fixed', 'base'), ('tip', 'fixed'),
                          ('sibling', 'base'), ('anchored', 'world')]:
        child_id = mjm.body(child).id
        assert model.body_dofnum[child_id] == 0 and model.body_parentid[child_id] == mjm.body(parent).id
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    expected = np.empty((nenv, model.nbody, 6))
    rng = np.random.default_rng(143)
    for lane in range(nenv):
        state.qacc[:] = rng.normal(size=mjm.nv)
        if mode == 'angular':
            state.qacc[:3] = 0
            state.qacc[mjm.joint('slide').dofadr] = 0
        elif mode == 'linear':
            state.qacc[3:6] = 0
            state.qacc[mjm.joint('hinge').dofadr] = 0
        mujoco.mj_rnePostConstraint(mjm, state)
        expected[lane] = state.cacc
    base = expected[:, mjm.body('base').id]
    if nenv > 1:
        assert np.all(np.any(base[1:] != base[:-1], axis=-1))
    branch = expected[:, mjm.body('branch').id]
    if mode != 'linear':
        assert np.all(np.any(branch[:, :3] != base[:, :3], axis=-1))
    if mode != 'angular':
        assert np.all(np.any(branch[:, 3:] != base[:, 3:], axis=-1))
    if mode != 'mixed':
        angular, linear = np.split(base, 2, axis=-1)
        assert np.all(angular != 0) if mode == 'angular' else np.all(angular == 0)
        assert np.all(linear == 0) if mode == 'angular' else np.all(linear != 0)
    given = expected.astype(np.float32)
    given[:, (model.body_dofnum == 0) & (np.arange(model.nbody) != 0)] = np.nan
    return model, given, expected


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('mode,nenv', [('angular', 1), ('linear', 7), ('mixed', 129)])
def test_fixed_child(mode, nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model, given, reference = _fixture(mode, nenv)
    numpy_ref = postconstraint_fixed_child_acc(model, given)
    group = (nenv + 127) // 128
    kernel = _wrapper(model, group)
    lanes = np.arange(128 * group)
    lanes[nenv:] = 0
    argument = given[lanes].reshape(128, group, model.nbody, 6)
    if compiled:
        compiler = compiled_support.fresh()
        neff, output = compiler.compile_trn2(kernel, argument, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(argument)
    assert output.shape == argument.shape
    actual = output.reshape(-1, model.nbody, 6)[:nenv]
    _testing.assert_kernel_fields('rne_postconstraint', '*', {'cacc': actual}, {'cacc': numpy_ref})
    assert_fields({'cacc': actual}, {'cacc': reference}, 'rne_postconstraint', dtype=np.float32)
    np.testing.assert_array_equal(actual, reference.astype(np.float32))
