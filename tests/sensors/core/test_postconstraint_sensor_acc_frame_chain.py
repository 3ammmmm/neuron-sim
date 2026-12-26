"""Exercise the two production kernels at the second boxstack CG exit."""

from copy import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from tests.rigid.core.test_postconstraint_force_handoff_behaviour import _instrumented
from tests.runtime.test_boxstack_cg_step import CG, RECIPE, mjref, segments
from tests.runtime.test_layout_constraint_cases import kernel_compare
from tests.constraint.core.test_efc_jac import compile_program


POST = 'rne_postconstraint'
FRAME = 'sensor_acc_frame'
FIELDS = ('cacc', 'cfrc_ext', 'cfrc_int')
TARGETS = ('box0', 'box1')


@pytest.fixture(scope='module')
def frames():
    original, start = _instrumented(np.float32)
    spec = mujoco.MjSpec.from_file(str(neuron_sim.asset(RECIPE.xml)))
    spec.option.solver = original.opt.solver
    spec.option.integrator = original.opt.integrator
    spec.add_sensor(type=mujoco.mjtSensor.mjSENS_CLOCK)
    for name in TARGETS:
        site = spec.body(name).add_site(name=f'probe_{name}', pos=[.08, -.04, .03], euler=[20, 30, -15])
        for kind in ('ACCELEROMETER', 'FRAMELINACC', 'FRAMEANGACC', 'FORCE', 'TORQUE'):
            spec.add_sensor(type=getattr(mujoco.mjtSensor, 'mjSENS_' + kind),
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site.name)
        spec.add_sensor(type=mujoco.mjtSensor.mjSENS_CLOCK)
    mjm = mjref.round_model_f32(mjref.with_options(spec.compile(), CG.variants['validation']))
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state_vector = np.empty(mujoco.mj_stateSize(original, signature))
    assert state_vector.size == mujoco.mj_stateSize(mjm, signature)
    mujoco.mj_getState(original, start, state_vector, signature)
    current = mujoco.MjData(mjm)
    mujoco.mj_setState(mjm, current, state_vector, signature)
    mujoco.mj_step(mjm, current)
    previous = {name: getattr(current, name).copy() for name in FIELDS}
    mujoco.mj_forward(mjm, current)
    assert current.nefc > 0 and current.efc_force.any() and not current.warning.number.any()
    mjref.round_data_f32(current)
    loaded = copy(current)
    loaded.xfrc_applied[mjm.body(TARGETS[0]).id] += (3, -2, 1, -1, 2, 4)
    for state in (current, loaded):
        mujoco.mj_rnePostConstraint(mjm, state)
        mujoco.mj_sensorAcc(mjm, state)
        assert state.flg_rnepost and not state.warning.number.any()
    for kind in (mujoco.mjtSensor.mjSENS_ACCELEROMETER, mujoco.mjtSensor.mjSENS_FORCE):
        first, second = mjm.sensor_adr[mjm.sensor_type == kind]
        assert not np.array_equal(current.sensordata[first:first + 3], current.sensordata[second:second + 3])
    return mjm, loader.put_model(mjm).cast(np.float32), previous, current, loaded


def _execute(module, model, data, backend, folder, record_property):
    from neuron_sim.runtime import conv as _conv

    batches = (data.nenv + 127) // 128
    launches = []

    def compiled(kernel, *args):
        assert kernel is program
        outputs, _, counts = compile_program(kernel, args, folder / f'{kernel.segment}-{len(launches)}')
        launches.append(counts)
        return outputs

    with pytest.MonkeyPatch.context() as patch, kernel_compare.SimWatch(Path(__file__).resolve().parents[3]) as watch:
        program = module.build(model, G=1)
        if backend == 'trn2':
            patch.setattr(_conv.Kernel, 'simulate_batch', compiled)
        result = program.simulate(data)
    assert not watch.reference_hits, watch.reference_hits
    if backend == 'nki':
        for check in watch.verdict():
            assert check.ok, check.line()
        assert watch.sim_calls == len(watch.kernels) == batches
        for kernel, _, _ in watch.kernels:
            assert Path(kernel.func.__code__.co_filename).resolve() == Path(module.__file__).resolve()
    else:
        assert watch.sim_calls == 0 and len(launches) == batches
        record_property(program.segment, str(launches))
    return result


def _readings(actual, expected, indices):
    testing.assert_fields({'sensordata': actual[:, indices]}, {'sensordata': expected[:, indices]},
                          FRAME, 'boxstack', np.float32)


def _guard(actual, guard, clocks):
    np.testing.assert_array_equal(actual[:, clocks], guard[:, clocks], err_msg='adjacent clock')


def _replay_c(mjm, sources, post, indices):
    readings = []
    for env, source in enumerate(sources):
        replay = copy(source)
        assert replay.flg_rnepost
        for name in FIELDS:
            getattr(replay, name)[:] = getattr(post, name)[env]
        replay.sensordata[indices] = np.nan
        mujoco.mj_sensorAcc(mjm, replay)
        for name in FIELDS:
            np.testing.assert_array_equal(getattr(replay, name), getattr(post, name)[env])
        readings.append(replay.sensordata.copy())
    return np.stack(readings)


def _case(frames, nenv):
    mjm, model, previous, current, loaded = frames
    sources = [current] * nenv
    if nenv > 1:
        sources[-1] = loaded
    entry = loader.put_data(mjm, sources, model, np.float32)
    guard = -np.arange(1, 1 + nenv * mjm.nsensordata, dtype=np.float32).reshape(nenv, -1)
    entry.sensordata[:] = guard
    for name in FIELDS:
        getattr(entry, name)[:] = previous[name]
    indices = segments.get(FRAME).index(mjm)['sensordata']
    clocks = mjm.sensor_adr[mjm.sensor_type == mujoco.mjtSensor.mjSENS_CLOCK]
    assert len(clocks) == 3 and len(indices) == mjm.nsensordata - len(clocks)
    return mjm, model, sources, entry, guard, indices, clocks


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('backend', ['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_second_frame(frames, backend, nenv, tmp_path, record_property):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame

    mjm, model, sources, entry, guard, indices, clocks = _case(frames, nenv)
    post = _execute(rne_postconstraint, model, entry, backend, tmp_path, record_property)
    numpy_ref = run_segment(model, entry, POST, device='reference')
    for name in FIELDS:
        actual = getattr(post, name)
        expected = np.stack([getattr(source, name) for source in sources])
        record_property(name, float(np.max(abs(actual - expected))))
        testing.assert_fields({name: actual}, {name: expected}, POST, 'boxstack', np.float32)
        _testing.assert_kernel_fields(POST, 'boxstack', {name: actual}, {name: getattr(numpy_ref, name)})
    _guard(post.sensordata, guard, clocks)
    result = _execute(sensor_acc_frame, model, post, backend, tmp_path, record_property)
    actual = result.sensordata
    _guard(actual, guard, clocks)
    replay = run_segment(model, post, FRAME, device='reference').sensordata
    _testing.assert_kernel_fields(FRAME, 'boxstack', {'sensordata': actual[:, indices]},
                                  {'sensordata': replay[:, indices]})
    replay_c = _replay_c(mjm, sources, post, indices)
    _readings(actual, replay_c, indices)
    expected = np.stack([source.sensordata for source in sources])
    record_property('sensor_replay', float(np.max(abs(actual[:, indices] - replay[:, indices]))))
    record_property('sensor_replay_c', float(np.max(abs(actual[:, indices] - replay_c[:, indices]))))
    record_property('sensor_chain', float(np.max(abs(actual[:, indices] - expected[:, indices]))))
    _readings(actual, expected, indices)
    if nenv > 1:
        assert not np.array_equal(actual[0, indices], actual[-1, indices])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['previous', 'swapped', 'overrun'])
def test_reject_bad_handoff(frames, fault, tmp_path, record_property):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame

    mjm, model, sources, entry, guard, indices, clocks = _case(frames, 1)
    post = _execute(rne_postconstraint, model, entry, 'nki', tmp_path, record_property)
    clean = _execute(sensor_acc_frame, model, post, 'nki', tmp_path, record_property)
    expected = sources[0].sensordata[None]
    _readings(clean.sensordata, expected, indices)
    _guard(clean.sensordata, guard, clocks)
    if fault == 'overrun':
        overrun = clean.sensordata.copy()
        overrun[:, clocks[1]] = 0
        with pytest.raises(AssertionError, match='adjacent clock'):
            _guard(overrun, guard, clocks)
        return
    bodies = [mjm.body(name).id for name in TARGETS]
    for name in ('cacc', 'cfrc_int'):
        wrong = getattr(entry, name).copy()
        if fault == 'swapped':
            wrong = getattr(post, name).copy()
            wrong[:, bodies] = wrong[:, bodies[::-1]]
        faulty = post.replace(**{name: wrong})
        bad = _execute(sensor_acc_frame, model, faulty, 'nki', tmp_path, record_property)
        with pytest.raises(AssertionError, match='^sensordata:'):
            _readings(bad.sensordata, expected, indices)
