"""Post-step inverse dynamics and repeated world points on two moving mechanisms."""

import mujoco
import numpy as np

from tests.support.cases.dynamics_query_capability import XML
from tests.support import extension_case_runner as gate
from tests.support.segment_chip_measure import metrics

NENV = 7
STEPS = 4
HINGES = XML.replace('armature=', 'stiffness=".21" damping=".08" armature=')
MODELS = dict(hinges=HINGES, branch=HINGES.replace('</body></worldbody>', '''
  <body pos=".2 .1 -.13"><joint type="slide" axis="1 0 0"/><geom/></body>
</body></worldbody>'''))
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')
FORCES = ('qacc', 'qfrc_bias', 'qfrc_passive', 'qfrc_smooth', 'qfrc_constraint')
TOLS = metrics.Tolerances.load()


def trajectory(model):
    rng = np.random.default_rng(202 + model.nv)
    shape = (NENV, model.nv)
    inputs = {name: rng.uniform(-.8, .8, shape).astype(np.float32) for name in ('qpos', 'qvel')}
    inputs['qpos'][0] = inputs['qvel'][0] = 0
    env = np.repeat(np.arange(NENV)[::-1], 3)
    bodies = np.tile([2, 2, model.nbody - 1 if model.nbody > 3 else 1], NENV)
    frames = []
    for index in range(STEPS):
        points = rng.uniform(-.6, .6, (len(env), 3)).astype(np.float32)
        accel = rng.uniform(-4, 4, shape).astype(np.float32)
        accel[index] = 0
        frames.append(frames[0] if index == 1 else (accel, dict(env_ids=env, points=points, body_ids=bodies)))
    return inputs, frames


def states(model, entry):
    rows = []
    for lane in range(NENV):
        data = mujoco.MjData(model)
        for name in STATE:
            if name in entry:
                setattr(data, name, entry[name][lane])
        rows.append(data)
    return rows


def advance(model, rows):
    for data in rows:
        mujoco.mj_step(model, data)
    return {name: np.stack([getattr(data, name) for data in rows]) for name in (*STATE, *FORCES)}


def grade(segment, name, actual, expected, *, independent=False, level='float32'):
    field = 'qacc' if segment == 'forward' and name == 'qacc_warmstart' else name
    floor, tol = TOLS.lookup(segment, field, level)
    result = metrics.check_array(name, actual, expected, floor, tol, np.float32)
    ratio = result.err / tol
    assert np.isfinite(ratio) and (independent or result.ok), result.as_json()
    return dict(segment=segment, field=field, level=level, ratio=ratio, actual=gate.digest(actual),
                reference=gate.digest(expected))


def step_checks(actual, expected, *, independent=False, level='float32'):
    return {name: grade('step' if name in STATE[:3] else 'forward', name, actual[name], value,
                        independent=independent, level=level) for name, value in expected.items()}


def integration_checks(model, entry, actual):
    rows = states(model, entry)
    for lane, data in enumerate(rows):
        mujoco.mj_fwdPosition(model, data)
        for name in ('qacc', 'qfrc_smooth', 'qfrc_constraint', 'M'):
            getattr(data, name)[:] = actual[name][lane]
        mujoco.mj_Euler(model, data)
    return {name: grade('integrate_euler', name, actual[name], np.stack([getattr(row, name) for row in rows]))
            for name in STATE}


def inverse_reference(model, entry, accel):
    rows = states(model, entry)
    for data, target in zip(rows, accel, strict=True):
        data.qacc[:] = target
        mujoco.mj_inverse(model, data)
    return np.stack([data.qfrc_inverse for data in rows]), np.stack([data.qfrc_passive for data in rows])


def query_checks(actual, expected, bias):
    ratios = {}
    for name, value in actual._asdict().items():
        target = getattr(expected, name)
        assert value.shape == target.shape and value.dtype == np.float32
        scale = abs(bias) + abs(expected.gravity) if name == 'coriolis' else abs(target)
        ratios[name] = gate.ratio(value.astype(float) - target, gate.EPS * (scale + 1), name)
    return ratios


def balance(force, query, accel, passive):
    indices = np.arange(0, len(query.mass), 3)[::-1]
    products = query.mass[indices].astype(float) * accel[:, None, :]
    gravity, coriolis = query.gravity[indices], query.coriolis[indices]
    residual = products.sum(axis=2) + gravity + coriolis - passive - force
    scale = abs(products).sum(axis=2) + abs(gravity) + abs(coriolis) + abs(passive) + abs(force)
    return gate.ratio(residual, gate.EPS * (scale + 1), 'force balance')
