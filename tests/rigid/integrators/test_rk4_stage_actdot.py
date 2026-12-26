"""Exercise the resident derivative chain, without running an RK4 step."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support import compiled as compiled_support
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from neuron_sim.actuation.core.actuation import reference as actuation


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_stage_actdot as _rk4_stage_actdot
    cx = _conv.Context(group)
    act = cx.temp(model.na, 1)
    first = cx.temp(model.na, 1)
    ctrl = cx.temp(model.nu, 1)
    fields = cx.fields
    fields['ctrl'] = ctrl
    rate = first
    destinations = []
    for weight in (0.5, 0.5, 1.):
        rate = _rk4_stage_actdot.emit(cx, model, act, rate, weight * model.opt.timestep)
        destinations.append(rate.slot)
    zero = cx.binary('fill', first, 0.)
    destinations.append(_rk4_stage_actdot.emit(cx, model, act, zero, model.opt.timestep / 2).slot)
    assert cx.fields is fields and cx.fields == {'ctrl': ctrl}
    assert cx.live == 4 * group * (model.nu + 7 * model.na)
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(activation, derivative, control):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for slot, arg in enumerate((activation, derivative, control)):
            nisa.dma_copy(dst=slots[slot], src=arg)
        _conv.execute_ops(slots, ops)
        outputs = []
        for slot in destinations:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            outputs.append(out)
        return tuple(outputs)

    return kernel, cx


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('name,nenv', [('filter', 1), ('filter', 7), ('actuator/general_dyntype.xml', 129),
                                       ('actuator/arm21.xml', 7)])
def test_stage_rates(name, nenv, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing
    if name == 'filter':
        mjm = mujoco.MjModel.from_xml_string('''<mujoco><option integrator="RK4" timestep="0.0625"/>
          <worldbody><body><joint name="j"/><geom size="0.1"/></body></worldbody>
          <actuator><general joint="j" dyntype="filter" dynprm="0.125"/></actuator></mujoco>''')
    else:
        mjm = testing.model(name)
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.states(mjm, nenv, seed=161)
    for env, data in enumerate(states):
        data.act[:] = np.where((env + np.arange(model.na)) % 2, .75, .25)
        data.ctrl[:] = .5 if name == 'filter' else .35 + (env % 5 + np.arange(model.nu)) * .0625
        mujoco.mj_fwdPosition(mjm, data)
        mujoco.mj_fwdVelocity(mjm, data)
        mujoco.mj_fwdActuation(mjm, data)
    initial = loader.put_data(mjm, states, model, dtype=np.float32)
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    args = [array[lanes].reshape(128, group, -1, 1) for array in (initial.act, initial.act_dot, initial.ctrl)]
    kernel, cx = _wrapper(model, group)
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)

    rates = [initial.act_dot]
    errors = []
    for stage, output in zip((1, 2, 3, None), outputs, strict=True):
        selected = rates if stage is not None else [np.zeros_like(initial.act_dot)]
        derivatives = [(initial.qvel, initial.qacc, rate) for rate in selected]
        stage_state = _rk4_stage_state.run(model, initial, derivatives, stage or 1)
        expected = actuation.run(model, stage_state).act_dot
        rates.append(expected)
        assert output.shape == (128, group, model.na, 1)
        got = output.reshape(-1, model.na)[:nenv]
        _testing.assert_kernel_fields('actuation', name, {'act_dot': got}, {'act_dot': expected})
        errors.append(float(abs(got - expected).max()))
