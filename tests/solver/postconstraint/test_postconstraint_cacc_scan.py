"""Forward cacc scan checked against the reference replay and MuJoCo C, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc
from tests.support.cases.postconstraint_acc_cases import make_cases, prepare_case, replay

_TREE = '''<mujoco><compiler fusestatic="false"/><option gravity="2 -4 -9"/>
  <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
  <worldbody><body name="base"><joint axis="0 1 0"/><geom pos=".1 0 -.2"/>
    <body name="left" pos="0 0 -.5"><joint axis="1 0 0"/><geom/>
      <body name="tip" pos=".2 .1 0"/></body>
    <body name="right" pos="0 .4 0"><joint type="slide" axis="1 0 1"/><geom/></body>
  </body></worldbody></mujoco>'''


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postconstraint_cacc_scan as _postconstraint_cacc_scan

    cx = _conv.Context(group)
    world = cx.temp(1, 6)
    local = cx.temp(model.nbody, 6)
    result = _postconstraint_cacc_scan.emit(cx, model, world, local)
    assert result.slot not in (local.slot, world.slot) and cx.instructions['DMA'] == 0
    assert cx.peak == 24 * group * (1 + 2 * model.nbody) <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    root, own, dst = world.slot, local.slot, result.slot

    @nki.jit
    def kernel(seed, contributions):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[root], src=seed)
        nisa.dma_copy(dst=slots[own], src=contributions)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return kernel


def _pack(values, order, group):
    packed = np.full((128 * group, *values.shape[1:]), np.nan, np.float32)
    packed[:len(order)] = values[order]
    return packed.reshape(128, group, *values.shape[1:])


def _physics(mjm):
    model = put_model(mjm)
    source, = testing.states(mjm, 1, seed=128)
    cases = make_cases(mjm, source, mjm.joint(0).dofadr.item(), 3.)
    prepared = [prepare_case(mjm, case) for case in cases]
    inputs = [np.stack([getattr(state, field) for state in prepared], dtype=np.float32)
              for field in ('cdof', 'cdof_dot', 'qvel', 'qacc')]
    local = postconstraint_dof_acc(model, *inputs)
    local[:, 0] = np.nan
    world = np.zeros((len(cases), 1, 6), np.float32)
    world[:, 0, 3:] = -mjm.opt.gravity
    reference = np.stack([case.cacc for case in cases])
    base, left, tip, right = [mjm.body(name).id for name in ('base', 'left', 'tip', 'right')]
    np.testing.assert_array_equal(reference[:, tip], reference[:, left])
    assert np.any(reference[0, tip] != reference[1, tip])
    assert np.any(reference[:, left] != reference[:, base]) and np.any(local[:, right] != 0)
    return world, local, replay(mjm, cases, np.float32)['cacc'], reference


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_cacc_scan(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(_TREE)
    model = put_model(mjm)
    oblique = _physics(mjm)
    mjm.opt.gravity[:] = 0
    weightless = _physics(mjm)
    world, local, numpy_ref, reference = (np.concatenate(pair) for pair in zip(oblique, weightless, strict=True))
    order = np.random.default_rng(128).permutation(np.arange(nenv) % len(world))
    group = (nenv + 127) // 128
    args = _pack(world, order, group), _pack(local, order, group)
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(_wrapper(model, group), *args, artifacts_dir=str(tmp_path),
                                             simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(_wrapper(model, group))(*args)
    assert output.shape == args[1].shape
    got = {'cacc': output.reshape(-1, model.nbody, 6)[:nenv]}
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cacc': numpy_ref[order]})
    testing.assert_fields(got, {'cacc': reference[order]}, 'rne_postconstraint', dtype=np.float32)
