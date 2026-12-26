"""Public-step protocol cases for the unit-mass slider, also loadable outside pytest."""

from functools import partial
from types import ModuleType

import mujoco
import numpy as np

from neuron_sim import ops
from tests.runtime.test_step_extension_behaviour import ADVANCE, XML, _build
from tests.support.score_merge import SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics

CAPABILITY = 'extension_protocol'
KERNEL = ops.label(ADVANCE.binding.segment, 'kernel')


def _motion(entry):
    delta = entry['qfrc_applied'] * .5
    velocity = entry['qvel'] + delta
    displacement = velocity * .5
    expected = dict(qpos=entry['qpos'] + displacement, qvel=velocity, time=entry['time'] + .5,
                    qacc_warmstart=entry['qfrc_applied'])
    rules = dict(qpos=dict(kind='sum', terms=[entry['qpos'], displacement], rounds=1),
                 qvel=dict(kind='sum', terms=[entry['qvel'], delta], rounds=1),
                 time=dict(kind='exact'), qacc_warmstart=dict(kind='exact'))
    return expected, rules


def history_reference(entry):
    expected, rules = _motion(entry)
    expected['memory'] = entry['memory'] + expected['qvel']
    rules['memory'] = dict(kind='sum', terms=[entry['memory'], expected['qvel']], rounds=1)
    return expected, rules


def score(*, level, frame, entry, actual):
    model = mujoco.MjModel.from_xml_string(XML)
    with harness_path():
        table = metrics.Tolerances.load()
        for env, time in enumerate(entry['time']):
            data = mujoco.MjData(model)
            data.time = time
            for field in ('qpos', 'qvel', 'qacc_warmstart', 'qfrc_applied'):
                getattr(data, field)[:] = entry[field][env]
            mujoco.mj_fwdPosition(model, data)
            mujoco.mj_fwdVelocity(model, data)
            mujoco.mj_fwdActuation(model, data)
            mujoco.mj_fwdAcceleration(model, data)
            rows = metrics.check_solve(model, data, 'solve_newton@validation', table, level='float32',
                                       qacc=actual['qacc'][env], qfrc_constraint=actual['qfrc_constraint'][env])
            yield SpecialtyResult(level, frame, SOLVER, rows, env)


def cases(capability, seed):
    if capability != CAPABILITY:
        raise ValueError('expected extension_protocol')
    module = ModuleType(KERNEL)
    module.BINDING = ADVANCE.binding
    module.build = partial(_build, ADVANCE)
    ops.provide(ADVANCE.binding.segment, 'kernel', module)

    rng = np.random.default_rng(seed)
    lane = np.arange(7, dtype=np.float32)[:, None]
    inputs = dict(qpos=rng.integers(-8, 9, lane.shape).astype(np.float32) / 4,
                  qvel=lane / 4, time=np.arange(len(lane), dtype=np.float32) / 2)
    memory = rng.permutation(lane) + 4
    motion = ['qpos', 'qvel', 'time', 'qacc_warmstart']
    yield dict(name='history', capability=capability, source=XML, nenv=len(lane), inputs=inputs,
               segments=[ADVANCE.binding.segment], models={}, extensions=(ADVANCE,), initial=dict(memory=memory),
               frames=[dict(qfrc_applied=2 + lane / 2), dict(qfrc_applied=-1 - lane / 4), {}],
               read_inputs=['qacc_warmstart'], outputs=[*motion, 'memory', 'qacc', 'qfrc_constraint'],
               reference=history_reference, specialty={SOLVER: ('qacc', 'qfrc_constraint')}, score=score)
    yield dict(name='legacy', capability=capability, source=XML, nenv=1, segments=['check_state'], models={},
               inputs=dict(qpos=inputs['qpos'][:1].copy(), qvel=np.ones((1, 1), np.float32),
                           time=np.zeros(1, np.float32), qfrc_applied=np.full((1, 1), 2, np.float32)),
               outputs=motion, reference=_motion)
