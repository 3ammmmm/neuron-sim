"""One damped spring and velocity servo, with only the integrator switched."""

from copy import copy

import mujoco as mj
import numpy as np

from neuron_sim.runtime import launcher, loader
from tests.support.segment_chip_measure import metrics

XML = '''<mujoco>
  <option gravity="0 0 0" timestep=".0625"/>
  <worldbody><body>
    <joint name="rail" type="slide" damping="2" stiffness="3"/>
    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
  </body></worldbody>
  <actuator><velocity joint="rail" kv="2"/></actuator>
</mujoco>'''
MODES = {'IMPLICITFAST': 'integrate_implicit', 'RK4': 'integrate_rk4'}
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
FORWARD = ('qfrc_passive', 'qfrc_actuator', 'qfrc_smooth', 'qacc_smooth')
OUTPUTS = (*STATE, 'qacc', *FORWARD)
NENV = 7
RULES = metrics.Tolerances.load().for_model('integrators')


def model(mode):
    source = mj.MjModel.from_xml_string(XML)
    source.opt.integrator = getattr(mj.mjtIntegrator, 'mjINT_' + mode)
    return source


def initial():
    rows = np.arange(NENV, dtype=np.float32) - 3
    return dict(qpos=rows[:, None] / 4, qvel=rows[::-1, None].copy() / 2, time=(rows + 3) / 8)


def controls():
    scale = 1 + np.arange(NENV, dtype=np.float32)[:, None] / 8
    for value in (1, -2, 0, .5):
        yield scale * value


def c_rows(source, entry):
    rows = [mj.MjData(source) for _ in range(NENV)]
    for index, row in enumerate(rows):
        for name, values in entry.items():
            setattr(row, name, values[index])
    return rows


def advance(source, rows, ctrl):
    """Public force buffers retain F0; RK4's last internal forward is private."""
    forward = []
    for row, drive in zip(rows, ctrl, strict=True):
        row.ctrl[:] = drive
        snapshot = copy(row)
        mj.mj_forward(source, snapshot)
        forward.append(snapshot)
        mj.mj_step(source, row)
    return {name: np.stack([getattr(row, name) for row in (forward if name in FORWARD else rows)])
            for name in OUTPUTS}


def replay(model, entry, segment):
    data = loader.make_data(model, NENV, np.float32).replace(**entry)
    start = launcher.run_plan(model, data, device='reference', nstep=0)
    result = launcher.run_segment(model, start, segment, device='reference')
    return {name: getattr(start if name in FORWARD else result, name) for name in OUTPUTS}


def ratios(actual, expected, segment='step', *, numpy_ref=False):
    scores = {}
    for name in OUTPUTS:
        key, field = segment, name
        if name in FORWARD or name == 'qacc':
            key = 'forward'
        if name == 'qacc_warmstart' and segment != 'integrate_implicit':
            key, field = 'forward', 'qacc'
        level = 'chip' if numpy_ref else 'float32'
        if key == 'integrate_rk4' and name == 'qvel':
            level = 'float32'
        floor, limit = RULES.lookup(key, field, level)
        check = metrics.check_array(name, actual[name], expected[name].astype(np.float64), floor, limit, np.float32)
        assert np.isfinite(check.err) and (segment == 'step' or check.ok), (key, check.line())
        scores[name] = float(check.err / limit)
    return scores
