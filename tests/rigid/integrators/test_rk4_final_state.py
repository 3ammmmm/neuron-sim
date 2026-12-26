"""Replay one combined writeback from its six frozen input fields."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled
from tests.support import fixtures as testing
from tests.rigid.integrators.test_rk4_finish_state import FIELDS, _wrapper
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state

RATES = ('position_rate', 'qacc', 'act_dot')


@pytest.fixture(scope='module', params=[(1, 'base'), (7, 'base'), (129, 'base'),
                                        (129, 'other-start'), (129, 'other-act-dot')],
                ids=lambda case: f'{case[1]}-{case[0]}')
def packet(request, tmp_path_factory):
    from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state

    nenv, variant = request.param
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option integrator="RK4" timestep="0.125"/>
        <worldbody><body><joint type="ball" name="ball"/><geom size="0.1"/></body></worldbody>
        <actuator><general joint="ball" dyntype="integrator"/></actuator></mujoco>''')
    lane = np.arange(nenv, dtype=np.float32)
    scale = (1 + lane / 256) * np.where(lane % 2 == 0, np.float32(1), np.float32(-1))
    start = scale if variant != 'other-start' else -scale
    angle = start / 3
    zeros = np.zeros_like(angle)
    qpos = np.column_stack((np.cos(angle), zeros, np.sin(angle), zeros))
    qvel = start[:, None] * np.array([0.75, -0.5, 0.25], dtype=np.float32)
    act = start[:, None] / 2
    stages = scale[:, None, None] * np.array([1, -0.5, 2, 4], dtype=np.float32)[None, :, None]
    position_rate = stages * np.array([0.5, 0, -0.25], dtype=np.float32)
    qacc = stages * np.array([-1, 0.75, 0.5], dtype=np.float32)
    act_dot = stages * (-0.5 if variant == 'other-act-dot' else 0.5)

    folder = tmp_path_factory.mktemp(f'{variant}-{nenv}')
    mjb = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=mjb)
    np.savez(folder / 'inputs.npz', mjb=mjb, qpos=qpos, qvel=qvel, act=act,
             position_rate=position_rate, qacc=qacc, act_dot=act_dot)
    model = loader.put_model(mjm).cast(np.float32)
    initial = loader.make_data(model, nenv, np.float32).replace(qpos=qpos, qvel=qvel, act=act)
    derivatives = zip(*(rate.swapaxes(0, 1) for rate in (position_rate, qacc, act_dot)), strict=True)
    reference = _rk4_final_state.run(model, initial, derivatives)
    np.savez(folder / 'reference.npz', **{name: getattr(reference, name) for name in FIELDS})
    return folder


def replay(path, backend, folder):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(path, allow_pickle=False) as packet:
        assert set(packet.files) == {'mjb', *FIELDS, *RATES}
        mjm = mujoco.MjModel.from_binary_path('model.mjb', {'model.mjb': packet['mjb'].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        nenv = len(packet['qpos'])
        group = (nenv + 127) // 128
        lanes = np.arange(128 * group) % nenv
        args = []
        widths = (model.nq, model.nv, model.na, model.nv, model.nv, model.na)
        for name, width in zip((*FIELDS, *RATES), widths, strict=True):
            array = packet[name]
            tail = (width,) if name in FIELDS else (4, width)
            assert array.shape == (nenv, *tail) and array.dtype == np.float32
            args.append(array[lanes].reshape(128, group, -1, width))

    kernel, context = _wrapper(model, group)
    if backend == 'nki':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    elif backend == 'compiled':
        compiler = compiled.namespace()
        neff, outputs = compiler['compile_trn2'](kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)

    actual = {}
    for name, width, output in zip(FIELDS, widths[:3], outputs, strict=True):
        assert output.shape == (128, group, 1, width) and output.dtype == np.float32
        actual[name] = output.reshape(-1, width)[:nenv]
    np.savez(folder / 'actual.npz', **actual)


@pytest.mark.simulator
@pytest.mark.parametrize('backend', ['nki', pytest.param('compiled', marks=pytest.mark.compiled)])
def test_replay(packet, backend, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    command = ('import sys; from pathlib import Path; '
               'from tests.rigid.integrators.test_rk4_final_state import replay; '
               'replay(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))')
    subprocess.run([sys.executable, '-c', command,
                    str(packet / 'inputs.npz'), backend, str(tmp_path)],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    with np.load(packet / 'reference.npz') as expected, np.load(tmp_path / 'actual.npz') as actual:
        _testing.assert_kernel_fields('integrate_rk4', 'ball', actual, expected)


_FIELDS = ("qpos", "qvel", "act")


def _reference(mjm, original, stages):
    weights = (1 / 6, 1 / 3, 1 / 3, 1 / 6)
    position_rate, qacc, act_dot = (
        sum(weight * rate.astype(np.float64) for weight, rate in zip(weights, field, strict=True))
        for field in zip(*stages, strict=True)
    )
    timestep = mjm.opt.timestep
    qpos = original["qpos"].astype(np.float64)
    for position, rate in zip(qpos, position_rate, strict=True):
        mujoco.mj_integratePos(mjm, position, rate, timestep)
    return dict(qpos=qpos, qvel=original["qvel"].astype(np.float64) + timestep * qacc,
                act=np.clip(original["act"].astype(np.float64) + timestep * act_dot, -1, 1))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv,actuated", [(1, True), (7, True), (7, False)])
def test_finish_from_step_start(nenv, actuated, dtype):
    actuator = ('<actuator><general joint="ball" dyntype="integrator" actrange="-1 1"/></actuator>'
                if actuated else '')
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco><option integrator="RK4" timestep="0.125"/>
      <worldbody><body><joint type="ball" name="ball"/><geom size="0.1"/></body></worldbody>
      {actuator}</mujoco>""")
    model = loader.put_model(mjm).cast(dtype)
    initial = loader.put_data(mjm, testing.states(mjm, nenv, seed=56), model, dtype=dtype)
    original = {field: getattr(initial, field).copy() for field in _FIELDS}
    rng = np.random.default_rng(560)
    stages = [(initial.qvel if stage == 0 else rng.normal(size=initial.qvel.shape).astype(dtype),
               rng.normal(size=initial.qvel.shape).astype(dtype),
               rng.uniform(1, 3, initial.act.shape).astype(dtype)) for stage in range(4)]
    saved = [tuple(rate.copy() for rate in stage) for stage in stages]
    trial = _rk4_stage_state.run(model, initial, stages, 3)
    for field in _FIELDS:
        if original[field].size:
            assert np.any(original[field])
            assert not np.array_equal(getattr(trial, field), original[field])

    expected = _reference(mjm, original, saved)
    result = _rk4_final_state.run(model, initial, stages)
    testing.assert_fields({field: getattr(result, field) for field in _FIELDS}, expected, "integrate_rk4", dtype=dtype)
    for field in _FIELDS:
        np.testing.assert_array_equal(getattr(initial, field), original[field])
    for before, after in zip(saved, stages, strict=True):
        for snapshot, rate in zip(before, after, strict=True):
            np.testing.assert_array_equal(rate, snapshot)
