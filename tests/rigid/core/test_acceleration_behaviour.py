"""Unconstrained acceleration consumes the resident, current actuator force."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.acceleration import static as acceleration
from neuron_sim.actuation.core.actuation import static as actuation
from neuron_sim.rigid.core.acceleration import reference as reference_acceleration
from neuron_sim.actuation.core.actuation import reference as reference_actuation
from tests.constraint.core.test_efc_jac import compile_program

ACTUATOR = 'qfrc_actuator'
OUTPUTS = (ACTUATOR, *acceleration.BINDING.writes)
INPUTS = (*actuation.BINDING.reads[:-1], *(name for name in acceleration.BINDING.reads if name != ACTUATOR))


def fused(model, data, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from neuron_sim.actuation.core.actuation import kernel as actuation

    cx = _conv.Context(group)
    for name in (*INPUTS, *actuation.BINDING.writes, *acceleration.BINDING.writes):
        rows, *width = getattr(data, name).shape[1:]
        cx.fields[name] = cx.temp(rows, width[0] if width else 1)
    actuation.emit(cx, model)
    acceleration.emit(cx, model)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(cx.fields[name].slot for name in OUTPUTS)

    @nki.jit
    def kernel(ctrl, act, length, velocity, moment, gravcomp, passive, bias, applied, wrench,
               position, com, cdof, factors, inverse):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        sources = (ctrl, act, length, velocity, moment, gravcomp, passive, bias, applied, wrench,
                   position, com, cdof, factors, inverse)
        for index, source in enumerate(sources):
            nisa.dma_copy(dst=slots[index], src=source.reshape(shapes[index]))
        _conv.execute_ops(slots, ops)
        results = []
        for index in destinations:
            result = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=result, src=slots[index])
            results.append(result)
        return tuple(results)

    cx.instructions['DMA'] += len(INPUTS) + len(OUTPUTS)
    return _conv.Kernel('acceleration_behaviour', INPUTS, OUTPUTS, group, cx.instructions, cx.peak, kernel,
                        shapes[:len(INPUTS)])


@pytest.mark.parametrize('route', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('mode,nenv', [('baseline', 1), ('control', 129), ('disabled', 7)])
def test_current_force(mode, nenv, route, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('actuator/general_dyntype.xml')
    mjm.dof_damping[:] = 0.25
    states = testing.staged(mjm, testing.states(mjm, nenv, seed=90), 'mj_fwdPosition', 'mj_fwdVelocity',
                            'mj_fwdActuation')
    if mode == 'disabled':
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    elif mode == 'control':
        for index, state in enumerate(states):
            state.ctrl[0] += 1 + index / 128
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, states, model, np.float32)
    expected = reference_acceleration.run(model, reference_actuation.run(model, data))
    reference = testing.staged(mjm, states, 'mj_fwdActuation', 'mj_fwdAcceleration')
    if mode != 'baseline':
        stale = reference_acceleration.run(model, data)
        for name in acceleration.BINDING.writes:
            with pytest.raises(AssertionError, match=f'{name}:'):
                _testing.assert_kernel_fields('acceleration', 'actuator', {name: getattr(stale, name)},
                                              {name: getattr(expected, name)})

    program = fused(model, data, (nenv + 127) // 128)
    args, = program.batches(data)
    if route == 'nki':
        with _testing.simulator_only():
            tiles = program.simulate_batch(*args)
    else:
        tiles, _, counts = compile_program(program, args, tmp_path)
    for name, tile in zip(OUTPUTS, tiles, strict=True):
        actual = tile.reshape(128 * program.G, model.nv)[:nenv]
        numpy_ref = getattr(expected, name)
        golden = np.stack([getattr(state, name) for state in reference])
        segment = 'actuation' if name == ACTUATOR else 'acceleration'
        _testing.assert_kernel_fields(segment, 'actuator', {name: actual}, {name: numpy_ref})
        testing.assert_fields({name: actual}, {name: golden}, segment, 'actuator', np.float32)
