"""Backward force pass checked against scalar sums, the reference and MuJoCo C, simulated and compiled.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.loader import put_model
from neuron_sim.solver.postconstraint.postconstraint_force_scan.reference import postconstraint_force_scan
from tests.support.fixtures import assert_fields


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint.postconstraint_force_scan import kernel as _postconstraint_force_scan

    cx = _conv.Context(group)
    source = cx.temp(model.nbody, 6)
    result = _postconstraint_force_scan.emit(cx, model, source)
    assert result.slot != source.slot and cx.instructions['DMA'] == 0
    shapes, ops, dst = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(net_force):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=net_force)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return kernel


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('case,nenv', [('world', 1), ('leaf', 1), ('siblings', 7), ('chain', 7), ('tail', 129)])
def test_force_scan(case, nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    bodies = '' if case == 'world' else '''<body><geom/><body><geom/><body><geom/></body>
        <body><geom/></body></body></body><body><geom/></body>'''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option gravity="0 0 0"/>
        <default><geom size=".1" contype="0" conaffinity="0"/></default>
        <worldbody>{bodies}</worldbody></mujoco>''')
    model = put_model(mjm)
    group = (nenv + 127) // 128
    packed = np.full((128 * group, model.nbody, 6), -777., np.float32)
    loads = packed[:nenv]
    loads.fill(0.)
    loads[:, 0] = 73.
    wrench = np.array([1, -3, 5, 7, -9, 11], np.float32)
    if case == 'leaf':
        loads[:, 3] = wrench
    elif case == 'siblings':
        loads[:, 3] = np.arange(1, nenv + 1)[:, None] * wrench
        loads[:, 4] = wrench[::-1]
    elif case == 'chain':
        loads[:, 1:4] = np.array([2., -1., 3.])[:, None] * wrench
        loads[:, 5] = -wrench
    elif case == 'tail':
        loads[-1, 4] = wrench

    expected = postconstraint_force_scan(model, loads)
    state = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, state)
    c_reference = np.empty_like(loads)
    for lane, load in enumerate(loads):
        state.xfrc_applied[1:, :3] = -load[1:, 3:]
        state.xfrc_applied[1:, 3:] = -load[1:, :3]
        mujoco.mj_rnePostConstraint(mjm, state)
        c_reference[lane] = state.cfrc_int

    kernel = _wrapper(model, group)
    argument = packed.reshape(128, group, model.nbody, 6)
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, argument, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(argument)
    assert output.shape == argument.shape
    actual = output.reshape(packed.shape)[:nenv]
    got = {'cfrc_int': actual}
    _testing.assert_kernel_fields('rne_postconstraint', '*', got, {'cfrc_int': expected})
    assert_fields(got, {'cfrc_int': c_reference}, 'rne_postconstraint', dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('parents', [(0,), (0, 0, 1, 2, 3), (0, 0, 1, 2, 1, 0, 5)],
                         ids=['world', 'chain', 'fork-and-second-root'])
@pytest.mark.parametrize(('nenv', 'dtype'), [(1, np.float64), (7, np.float32)])
def test_scalar_ancestor_sum(parents, nenv, dtype):
    model = SimpleNamespace(nbody=len(parents), body_parentid=np.array(parents))
    loads = np.random.default_rng(32).integers(-40, 41, (nenv, model.nbody, 6)).astype(dtype)
    loads.setflags(write=False)
    expected = np.zeros_like(loads)
    for env in range(nenv):
        for body in range(1, model.nbody):
            for component in range(6):
                ancestor = body
                while True:
                    expected[env, ancestor, component] += loads[env, body, component]
                    if ancestor == 0:
                        break
                    ancestor = parents[ancestor]

    actual = postconstraint_force_scan(model, loads)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_static_external_wrenches_against_c(dtype):
    mjm = mujoco.MjModel.from_xml_string('''
      <mujoco><option gravity="0 0 0"/><default><geom size=".1" mass="1"/></default>
        <worldbody><body pos="2 1 0"><joint/><geom pos="0 .5 0"/>
          <body pos="1 2 -1"><joint/><geom pos=".5 0 0"/></body></body>
          <body pos="-2 0 1"><joint/><geom/></body>
        </worldbody></mujoco>''')
    net, reference = [], []
    for scale in (0, 1, -3):
        data = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, data)
        assert data.nefc == 0 and not data.qvel.any() and not data.qacc.any()
        data.xfrc_applied[1:] = scale * np.array([[2, 0, 1, 1, -3, 4], [-1, 3, 2, 5, 0, -2],
                                                  [0, -1, 2, 3, 1, 0]])
        force, torque = np.split(data.xfrc_applied, 2, axis=1)
        offset = data.xipos - data.subtree_com[mjm.body_rootid]
        net.append(-np.concatenate((torque + np.cross(offset, force), force), axis=1))
        mujoco.mj_rnePostConstraint(mjm, data)
        reference.append(data.cfrc_int.copy())

    actual = postconstraint_force_scan(put_model(mjm), np.asarray(net, dtype=dtype))
    expected = np.stack(reference)
    assert_fields({'cfrc_int': actual}, {'cfrc_int': expected}, 'rne_postconstraint', dtype=dtype)
    np.testing.assert_array_equal(actual, expected.astype(dtype), strict=True)
