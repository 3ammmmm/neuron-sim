"""Disjoint equality sources in one continuous resident Euler trajectory."""

import json

import mujoco
import numpy as np

from neuron_sim.runtime import launcher
from tests.support import extension_case_runner as gate
from tests.support.segment_chip_measure import harness_path, metrics, mjref

NENV = 7
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
SOLVE = ('qacc', 'efc_force', 'qfrc_constraint')
ROWS = ('efc_active', 'efc_type', 'efc_id', 'efc_J', 'efc_pos', 'efc_aref', 'efc_D')
REQUIRED = ('tendon', 'constraint_assemble', 'acceleration', 'solve_newton', 'integrate_euler')
TABLE = metrics.Tolerances.load()
SOURCE = '''<mujoco>
  <option gravity="0 0 0" timestep=".00390625" solver="Newton" jacobian="dense"
          iterations="3" ls_iterations="4"><flag island="disable"/></option>
  <default><joint type="slide" axis="1 0 0"/><geom size=".5" mass="1" contype="0" conaffinity="0"/>
    <equality solref=".0625 1" solimp=".75 .75 .001"/></default>
  <worldbody>
    <body name="pin"><joint/><geom/></body>
    <body name="lock"><joint type="hinge" axis="0 0 1"/><geom mass="10"/></body>
    <body><joint name="a"/><geom/></body><body><joint name="b"/><geom/></body>
    <body><joint name="c"/><geom/></body><body><joint name="d"/><geom/></body>
  </worldbody>
  <tendon><fixed name="left"><joint joint="c" coef="2"/></fixed>
    <fixed name="right"><joint joint="d" coef="1"/></fixed></tendon>
  <equality>
    <tendon name="tendon" tendon1="left" tendon2="right" polycoef="0 -1 0 0 0"/>
    <connect name="connect" body1="pin" anchor="0 0 0"/>
    <joint name="joint" joint1="a" joint2="b" polycoef="0 .5 0 0 0"/>
    <weld name="weld" body1="lock"/>
  </equality>
</mujoco>'''


def initial():
    scale = np.arange(3, 3 + NENV, dtype=np.float32)[:, None] / 1024
    return dict(qpos=scale * np.array([2, -4, 3, -2, -1, -3], np.float32))


def snapshot(sim, fields):
    values = sim.read(*fields)
    for name, value in values.items():
        if name not in ROWS[:3]:
            assert value.dtype == np.float32 and np.isfinite(value).all()
    return {name: value.tolist() for name, value in values.items()}


def collect(level):
    model = mujoco.MjModel.from_xml_string(SOURCE)
    try:
        sim, allocations = gate.warm_up(dict(source=model, nenv=NENV, inputs=initial()))
        sim.reset(**initial())
        frames = []
        for number in range(3):
            entry = snapshot(sim, STATE)
            sample = gate.measure(sim, NENV, REQUIRED)
            actual = snapshot(sim, STATE + SOLVE + ROWS)
            frames.append(dict(number=number, entry=entry, sample=sample, actual=actual))
        return dict(level=level, source=SOURCE, nenv=NENV, required=REQUIRED,
                    warmup_allocations=allocations, frames=frames)
    finally:
        launcher.set_recorder(None)


def write(report, directory):
    report['max_ratios'] = validate(report, report['level'])
    if report['level'] == 4:
        report['env_per_second'] = throughput(report)
    path = directory / f"equality_l{report['level']}.json"
    path.write_text(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + '\n')
    return path


def throughput(report):
    frames = report['frames']
    return report['nenv'] * len(frames) / sum(frame['sample']['wall_seconds'] for frame in frames)


def _check(ratios, segment, field, actual, expected, label=None):
    floor, tolerance = TABLE.lookup(segment, field, 'float32')
    assert np.shape(actual) == np.shape(expected)
    ratio = float(np.max(metrics.scaled(actual, expected, floor)) / tolerance)
    assert ratio <= 1, (segment, field, ratio)
    key = f'{segment}.{label or field}'
    ratios[key] = max(ratios.get(key, 0), ratio)


def _state(model, values, env):
    data = mujoco.MjData(model)
    for name in STATE:
        setattr(data, name, values[name][env])
    return data


def replay(model, entry, actual, env, independent_model, independent, ratios):
    data = _state(model, entry, env)
    mujoco.mj_fwdPosition(model, data)
    mujoco.mj_fwdVelocity(model, data)
    mujoco.mj_fwdActuation(model, data)
    mujoco.mj_fwdAcceleration(model, data)
    mjref.round_data_f32(data)
    order = np.argsort(model.eq_type[data.efc_id], kind='stable')
    assert data.nefc == data.ne == len(actual['efc_active']) and actual['efc_active'].all()
    for name in ('efc_type', 'efc_id'):
        np.testing.assert_array_equal(actual[name], getattr(data, name)[order], err_msg=name)
    for name in ('efc_J', 'efc_pos', 'efc_aref', 'efc_D'):
        reference = getattr(data, name).reshape(actual[name].shape)
        _check(ratios, 'constraint_assemble', name, actual[name], reference[order])
        reference[order] = actual[name]
    with harness_path():
        results = metrics.check_solve(model, data, 'solve_newton@validation', TABLE, rows=order,
                                      **{name: actual[name] for name in SOLVE})
    assert len(results) == len(SOLVE)
    for result in results:
        assert result.ok, result.line()
        ratios[result.field] = max(ratios.get(result.field, 0), result.err / result.tol)
    data.qacc[:] = actual['qacc']
    mujoco.mj_Euler(model, data)
    for name in STATE:
        _check(ratios, 'integrate_euler', name, actual[name], getattr(data, name))
    np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
    mujoco.mj_step(independent_model, independent)
    assert not independent.warning.number.any()
    for name in STATE + SOLVE:
        segment = 'step' if name in ('qpos', 'qvel', 'time') else 'forward'
        field = 'qacc' if name == 'qacc_warmstart' else name
        reference = getattr(independent, name)
        if name == 'efc_force':
            reference = reference[order]
        _check(ratios, segment, field, actual[name], reference, name)


def validate(report, level):
    assert report['level'] == level and level in (3, 4) and report['source'] == SOURCE and report['nenv'] == NENV
    assert tuple(report['required']) == REQUIRED and len(report['frames']) == 3
    assert min(report['warmup_allocations'].values()) > 0
    independent_model = mujoco.MjModel.from_xml_string(SOURCE)
    model = mjref.round_model_f32(mujoco.MjModel.from_xml_string(SOURCE))
    previous = initial() | dict(qvel=np.zeros((NENV, model.nv)), time=np.zeros(NENV),
                                qacc_warmstart=np.zeros((NENV, model.nv)))
    independent = [_state(independent_model, previous, env) for env in range(NENV)]
    ratios = {}
    for number, frame in enumerate(report['frames']):
        assert frame['number'] == number
        gate.check_step(frame['sample'], NENV, REQUIRED)
        names = [step['segment'] for step in frame['sample']['plan']['steps']]
        assert tuple(name for name in names if name in REQUIRED) == REQUIRED
        entry = frame['entry']
        for name in STATE:
            np.testing.assert_array_equal(entry[name], previous[name], err_msg=name)
        assert frame['actual'].keys() == set(STATE + SOLVE + ROWS)
        previous = {key: np.asarray(value, dtype=np.float32 if key not in ROWS[:3] else None)
                    for key, value in frame['actual'].items()}
        for env, trajectory in enumerate(independent):
            actual = {name: value[env] for name, value in previous.items()}
            replay(model, entry, actual, env, independent_model, trajectory, ratios)
    return ratios
