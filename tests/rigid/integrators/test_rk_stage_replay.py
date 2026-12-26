"""Freeze or replay stages X[1] and X[2]."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from tests.support import compiled
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_stage_state import reference as numpy_ref

MODEL = 'actuator/general_dyntype.xml'
FIELDS = ('qpos', 'qvel', 'act', 'time')
RATES = ('position_rate', 'qacc', 'act_dot')


def _model(xml, timestep):
    mjm = mujoco.MjModel.from_xml_string(xml)
    mjm.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    mjm.opt.timestep = timestep
    return mjm, loader.put_model(mjm).cast(np.float32)


def freeze(path, nenv):
    xml = neuron_sim.asset(MODEL).read_text()
    mjm, model = _model(xml, 0.125)
    initial = loader.put_data(mjm, testing.states(mjm, nenv, seed=4), model, np.float32)
    rng = np.random.default_rng(404)
    derivatives = [(initial.qvel, rng.uniform(1, 3, initial.qvel.shape).astype(np.float32),
                    rng.uniform(-3, -1, initial.act.shape).astype(np.float32)),
                   (-initial.qvel, rng.uniform(-3, -1, initial.qvel.shape).astype(np.float32),
                    rng.uniform(1, 3, initial.act.shape).astype(np.float32))]
    arrays = {name: getattr(initial, name) for name in FIELDS}
    for stage, rates in enumerate(derivatives, start=1):
        arrays.update({f'{name}_{stage}': value for name, value in zip(RATES, rates, strict=True)})
        expected = numpy_ref.run(model, initial, derivatives, stage)
        arrays.update({f'expected_{stage}_{name}': getattr(expected, name) for name in FIELDS})
    np.savez_compressed(path, xml=xml, timestep=mjm.opt.timestep, **arrays)


def _kernel(model, group, fault):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state

    cx = _conv.Context(group)
    initial = tuple(cx.temp(1, width) for width in (model.nq, model.nv, model.na, 1))
    rates = tuple(cx.temp(2, width) for width in (model.nv, model.nv, model.na))
    outputs = []
    for row in (0, 1):
        source = outputs if row and fault == 'chained_state' else initial
        index = 0 if fault == 'reused_rates' else row
        outputs.extend(_rk4_stage_state.emit(cx, model, *source, *(rate.rows(index, 1) for rate in rates),
                                             model.opt.timestep / 2))
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    inputs = tuple(tile.slot for tile in (*initial, *rates))
    destinations = tuple(tile.slot for tile in outputs)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(qpos, qvel, act, time, position_rate, qacc, act_dot):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        args = (qpos, qvel, act, time, position_rate, qacc, act_dot)
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _conv.execute_ops(slots, ops)
        result = []
        for slot in destinations:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return kernel


def replay(path, artifacts=None, fault=None):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        _, model = _model(packet['xml'].item(), packet['timestep'].item())
        nenv = len(packet['time'])
        group = (nenv + 127) // 128
        lanes = np.arange(128 * group) % nenv
        arrays = [packet[name].reshape(nenv, 1, -1) for name in FIELDS]
        arrays.extend(np.stack([packet[f'{name}_{stage}'] for stage in (1, 2)], axis=1) for name in RATES)
        args = [array[lanes].reshape(128, group, *array.shape[1:]) for array in arrays]
        if artifacts is None:
            with _testing.simulator_only():
                outputs = nki.simulate(_kernel(model, group, fault))(*args)
        else:
            compiler = compiled.fresh()
            neff, outputs = compiler.compile_trn2(_kernel(model, group, fault), *args, artifacts_dir=str(artifacts),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        assert len(outputs) == 2 * len(FIELDS)
        for stage in (1, 2):
            want = {name: packet[f'expected_{stage}_{name}'] for name in FIELDS}
            got = {}
            for index, name in enumerate(FIELDS):
                out = outputs[(stage - 1) * len(FIELDS) + index]
                assert out.shape == (128, group, 1, arrays[index].shape[-1])
                got[name] = out.reshape(128 * group, -1)[:nenv].reshape(packet[name].shape)
            testing.assert_fields(got, want, 'integrate_rk4', MODEL, np.float32)


@pytest.fixture(scope='module', params=(1, 7, 129))
def packet(request, tmp_path_factory):
    path = tmp_path_factory.mktemp('rk_stages') / 'input.npz'
    freeze(path, request.param)
    return path


@pytest.mark.simulator
def test_independent_replay(packet):
    command = ('import sys; from pathlib import Path; '
               'from tests.rigid.integrators.test_rk_stage_replay import replay; '
               'replay(Path(sys.argv[1]))')
    subprocess.run([sys.executable, '-c', command, packet], check=True)


@pytest.mark.compiled
def test_compiled_replay(packet, tmp_path):
    replay(packet, artifacts=tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['reused_rates', 'chained_state'])
def test_reject_wrong_second_stage(packet, fault):
    with pytest.raises(AssertionError, match=r'^qpos: .* > '):
        replay(packet, fault=fault)
