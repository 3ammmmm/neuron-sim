"""Step-entry replay of a loaded, instrumented vertical slide."""

import json
from copy import copy

import mujoco
import numpy as np

from neuron_sim.sim import Sim
from tests.support.frame_scoring import CONTACT, STATE
from tests.support.extension_case_runner import EPS, digest, measure, warm_up
from tests.support.segment_chip_measure import harness_path, metrics, mjref

XML = '''<mujoco>
  <option gravity="0 0 0" timestep=".015625" solver="CG" iterations="2" ls_iterations="4">
    <flag island="disable"/>
  </option>
  <default><geom condim="1" solref=".125 1" solimp=".875 .875 .001"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .125"/>
    <body name="slider" pos=".25 -.125 .125">
      <joint name="rail" type="slide" axis="0 0 1"/>
      <geom name="ball" size=".125" mass="1"/>
      <site name="mount" pos="-.25 .375 .125" quat=".5 .5 -.5 .5"/>
    </body>
  </worldbody>
  <sensor>
    <jointpos joint="rail"/>
    <force name="load" site="mount"/>
    <contact name="pad" geom1="floor" geom2="ball" num="1" data="found force dist pos normal" reduce="maxforce"/>
    <torque name="moment" site="mount"/>
  </sensor>
</mujoco>'''

NENV = 7
REQUIRED = ('contact_assemble', 'solve_cg', 'rne_postconstraint', 'sensor_acc_frame', 'sensor_contact',
            'integrate_euler')
CHANNELS = {'load': slice(1, 4), 'pad': slice(4, 15), 'moment': slice(15, 18)}
FRAMES = 4


def inputs():
    return dict(qpos=(np.arange(NENV, dtype=np.float32)[:, None] - 3.5) / 128,
                qvel=np.full((NENV, 1), -.25, np.float32))


def drive(frame):
    wrench = np.zeros((NENV, 2, 6), np.float32)
    wrench[:, 1, 0] = np.arange(NENV) / 8 + frame + 1
    wrench[:, 1, 1] = 2 - frame * 2
    wrench[:, 1, 3:] = np.cross([.125, -.25, .5], wrench[:, 1, :3])
    return dict(xfrc_applied=wrench, qfrc_applied=np.full((NENV, 1), (-2, -4, 128, 8)[frame], np.float32))


def scene(dtype):
    model = mujoco.MjModel.from_xml_string(XML)
    kinds = mujoco.mjtSensor
    np.testing.assert_array_equal(model.sensor_type, [kinds.mjSENS_JOINTPOS, kinds.mjSENS_FORCE,
                                                      kinds.mjSENS_CONTACT, kinds.mjSENS_TORQUE])
    np.testing.assert_array_equal(model.sensor_needstage, [1, 3, 3, 3])
    for name, columns in CHANNELS.items():
        index = model.sensor(name).id
        assert model.sensor_adr[index] == columns.start and model.sensor_dim[index] == columns.stop - columns.start
        if name != 'pad':
            assert model.sensor_objid[index] == model.site('mount').id
    return mjref.round_model_f32(model) if dtype == np.float32 else model


def replay(model, entry):
    states = []
    for env in range(NENV):
        data = mujoco.MjData(model)
        for name, values in entry.items():
            setattr(data, name, values[env])
        mujoco.mj_step(model, data)
        assert not data.warning.number.any()
        states.append(data)
    return states


def check_contacts(model, states, actual, table, dtype):
    if dtype == np.float32:
        states = [copy(data) for data in states]
        for data in states:
            data.geom_xpos[:] = data.geom_xpos.astype(dtype)
            data.geom_xmat[:] = data.geom_xmat.astype(dtype)
            mujoco.mj_collision(model, data)
    records = [mjref.contacts(model, data) for data in states]
    sources = [metrics.replay32_source(model, data.geom_xpos, data.geom_xmat, record)
               for data, record in zip(states, records, strict=True)]
    with harness_path():
        match = metrics.match_contacts(model, records, actual, 'contact_assemble', table, dtype.__name__, dtype,
                                       params=True, replay=sources if dtype == np.float32 else None)
    assert match.results and not match.dropped
    for result in match.results:
        assert result.ok, result
    np.testing.assert_array_equal(actual['ncon'], [data.ncon for data in states])
    return dict(count=match.count, replay=match.replay, fields=[result.field for result in match.results])


def checked(table, segment, field, got, want):
    limits = table.lookup(segment, field, got.dtype.name)
    result = metrics.check_array(field, got, want, *limits, got.dtype)
    assert result.ok, (segment, result)
    return result.err / result.tol if result.tol else 0.


def check_sensor(table, name, readings, expected):
    columns = CHANNELS[name]
    got, want = readings[:, columns], expected[:, columns]
    segment = 'sensor_acc' if name == 'pad' else 'sensor_acc_frame'
    ratio = checked(table, segment, 'sensordata', got, want)
    if name == 'pad':
        np.testing.assert_array_equal(got[:, 0], want[:, 0])
        np.testing.assert_array_equal(got[want[:, 0] == 0], 0)
        if got.dtype == np.float32:
            bound = float(metrics.scaled(got, want, 1).max() / EPS)
            assert bound <= 1, bound
            ratio = max(ratio, bound)
    return ratio


def run(sim, level, table):
    dtype = np.float64 if level == 'reference' else np.float32
    model = scene(dtype)
    previous = {name: value.astype(dtype) for name, value in inputs().items()}
    sim.reset(**previous)
    previous.update(time=np.zeros(NENV, dtype), qacc_warmstart=np.zeros((NENV, 1), dtype))
    frames = []
    for index in range(FRAMES):
        loads = {name: value.astype(dtype) for name, value in drive(index).items()}
        sim.write(**loads)
        entry = sim.read(*STATE, *loads)
        for name, value in (previous | loads).items():
            assert entry[name].tobytes() == value.tobytes(), (index, name)
        states = replay(model, entry)
        if level == 'reference':
            sim.step()
            sample = {}
        else:
            sample = measure(sim, NENV, REQUIRED)
        actual = sim.read(*STATE, *CONTACT, 'ncon', 'sensordata')
        previous = {name: actual[name] for name in STATE}
        contacts = check_contacts(model, states, actual, table, dtype)
        expected = np.stack([data.sensordata for data in states])
        readings = actual['sensordata']
        np.testing.assert_array_equal(readings[:, :1], entry['qpos'])
        ratios = {name: check_sensor(table, name, readings, expected) for name in CHANNELS}
        for name, value in previous.items():
            segment, field = ('forward', 'qacc') if name == 'qacc_warmstart' else ('step', name)
            ratios[name] = checked(table, segment, field, value, np.stack([getattr(data, name) for data in states]))
        sample.update(frame=index, contacts=contacts, ratios=ratios, sensordata=readings.tolist(),
                      reference=expected.tolist(), entry_sha256={name: digest(value) for name, value in entry.items()},
                      actual_sha256={name: digest(value) for name, value in actual.items()})
        frames.append(sample)
    return dict(level=level, nenv=NENV, frames=frames)


def tolerances():
    with harness_path():
        return metrics.Tolerances.load().for_model('*')


def chip_runs():
    sim, allocations = warm_up(dict(source=XML, nenv=NENV, inputs=inputs() | drive(0)))
    for level in ('3', '4'):
        yield run(sim, level, tolerances()) | dict(device='trn', warmup_allocations=allocations,
                                                  case='eccentric_slide', segments=REQUIRED,
                                                  model=dict(nq=1, nv=1, nu=0, ngeom=2, nsensor=4, nsensordata=18))


def archive(folder):
    for report in chip_runs():
        path = folder / f"sensors_l{report['level']}.json"
        path.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
        yield path


def reference_run():
    return run(Sim(XML, nenv=NENV, dtype=np.float64), 'reference', tolerances())
