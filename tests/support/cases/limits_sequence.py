"""Independent sliders and a differential fixed tendon."""

import json
from functools import cache

import mujoco
import numpy as np

from tests.support import extension_case_runner as gate
from tests.support.segment_chip_measure import harness_path, metrics, mjref

SOURCE = '''<mujoco>
  <option gravity="0 0 0" timestep=".015625" jacobian="dense" solver="Newton"
          iterations="4" ls_iterations="5"><flag island="disable"/></option>
  <default><joint type="slide" solreflimit=".0625 1"/>
    <geom mass="1" size=".1" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body><joint range="-.5 .5" frictionloss=".25"/><geom/></body>
    <body><joint name="left"/><geom/></body>
    <body><joint name="right"/><geom/></body>
  </worldbody>
  <tendon><fixed range="-.5 .5" solreflimit=".0625 1" frictionloss=".125">
    <joint joint="left" coef="1"/><joint joint="right" coef="-1"/>
  </fixed></tendon>
</mujoco>'''
NENV = 7
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
SOLVE = ('qacc', 'qfrc_constraint', 'efc_force')
ROWS = ('efc_J', 'efc_pos', 'efc_D', 'efc_aref', 'efc_frictionloss')
OUTPUTS = (*STATE, *SOLVE, *ROWS, 'efc_type', 'efc_id', 'efc_active', 'ten_length', 'ten_J', 'ten_velocity')
REQUIRED = ('tendon', 'constraint_assemble', 'solve_newton', 'integrate_euler')


def initial():
    qpos = np.zeros((NENV, 3), np.float32)
    qpos[:2, 0] = .53125, -.53125
    qpos[2:4, 1:] = [[.265625, -.265625], [-.265625, .265625]]
    qpos[6] = .5, .25, -.25
    qvel = np.zeros_like(qpos)
    qvel[4] = .375, .1875, -.1875
    qvel[5] = -qvel[4]
    qvel[6] = .25, .125, -.125
    return dict(qpos=qpos, qvel=qvel)


def drive(frame):
    force = np.zeros((NENV, 3), np.float32)
    if frame == 1:
        force[4] = -48, -24, 24
        force[5] = -force[4]
    return force


@cache
def tolerances():
    return metrics.Tolerances.load()


def compare(scores, segment, field, actual, expected):
    assert np.shape(actual) == np.shape(expected), (field, np.shape(actual), np.shape(expected))
    row = 'qacc' if (segment, field) == ('forward', 'qacc_warmstart') else field
    floor, tolerance = tolerances().lookup(segment, row, 'float32')
    delta = abs(np.asarray(actual, float) - expected)
    ratio = float(np.max(delta / (abs(expected) + floor), initial=0)) / tolerance
    key = f'{segment}:{field}'
    assert np.isfinite(ratio) and 0 <= ratio <= 1, (key, ratio, actual, expected)
    scores[key] = max(scores.get(key, 0), ratio)


def state(model, values, env):
    data = mujoco.MjData(model)
    for name, value in values.items():
        setattr(data, name, value[env])
    return data


def match_rows(data, actual):
    slots = np.flatnonzero(actual['efc_active'])
    keys = list(zip(actual['efc_type'][slots], actual['efc_id'][slots], strict=True))
    expected = list(zip(data.efc_type, data.efc_id, strict=True))
    assert sorted(keys) == sorted(expected), ('active rows', keys, expected)
    np.testing.assert_array_equal(actual['efc_force'][~actual['efc_active']], 0)
    return slots[[keys.index(key) for key in expected]]


def replay(model, entry, actual, scores):
    for env in range(NENV):
        data = state(model, entry, env)
        got = {name: value[env] for name, value in actual.items()}
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        mujoco.mj_fwdActuation(model, data)
        mujoco.mj_fwdAcceleration(model, data)
        slots = match_rows(data, got)
        for name in ('ten_length', 'ten_J', 'ten_velocity'):
            segment = 'velocity' if name == 'ten_velocity' else 'tendon'
            compare(scores, segment, name, got[name], mjref.dense(model, data, name))
        for name in ROWS:
            values = got[name][slots]
            compare(scores, 'constraint_assemble', name, values, getattr(data, name).reshape(values.shape))
        mjref.round_data_f32(data)
        results = metrics.check_solve(model, data, 'solve_newton@validation', tolerances(),
                                      qacc=got['qacc'], qfrc_constraint=got['qfrc_constraint'],
                                      efc_force=got['efc_force'][slots])
        for result in results:
            assert result.ok, (env, result.line())
            scores[result.field] = max(scores.get(result.field, 0), result.err / result.tol)
        data.qacc[:] = got['qacc']
        mujoco.mj_Euler(model, data)
        for name in STATE:
            compare(scores, 'integrate_euler', name, got[name], getattr(data, name))


def trajectory(model, states, applied, actual, scores):
    for env, data in enumerate(states):
        data.qfrc_applied[:] = applied[env]
        mujoco.mj_step(model, data)
        got = {name: value[env] for name, value in actual.items()}
        slots = match_rows(data, got)
        for name in (*STATE, *SOLVE):
            segment = 'step' if name in ('qpos', 'qvel', 'time') else 'forward'
            value = got[name][slots] if name == 'efc_force' else got[name]
            compare(scores, segment, name, value, getattr(data, name))


def run(level, directory):
    model = mjref.round_model_f32(mujoco.MjModel.from_xml_string(SOURCE))
    inputs = initial()
    states = [state(model, inputs, env) for env in range(NENV)]
    sim, allocations = gate.warm_up(dict(source=SOURCE, nenv=NENV, inputs=inputs))
    sim.reset(**inputs)
    previous = dict(**inputs, time=np.zeros(NENV, np.float32), qacc_warmstart=np.zeros_like(inputs['qvel']))
    samples, frames = [], []
    for frame in range(4):
        applied = drive(frame)
        sim.write(qfrc_applied=applied)
        entry = sim.read(*STATE, 'qfrc_applied')
        for name, value in (previous | dict(qfrc_applied=applied)).items():
            assert entry[name].dtype == np.float32 and entry[name].tobytes() == value.tobytes()
        sample = gate.measure(sim, NENV, REQUIRED)
        actual = sim.read(*OUTPUTS)
        previous = {name: actual[name] for name in STATE}
        scores = {}
        with harness_path():
            replay(model, entry, actual, scores)
            trajectory(model, states, applied, actual, scores)
        sample.update(max_ratios=scores, entry={name: gate.digest(value) for name, value in entry.items()},
                      outputs={name: gate.digest(value) for name, value in actual.items()},
                      active=actual['efc_active'].tolist(), forces=actual['efc_force'].tolist())
        samples.append(sample)
        frames.append((entry, actual))
    report = dict(level=level, nenv=NENV, source=SOURCE, warmup_allocations=allocations, frames=samples)
    path = directory / f'limits_l{level}.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    return frames
