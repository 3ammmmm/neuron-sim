"""One-step runner inputs and continuous JointBackend control intervals."""

import numpy as np

from tests.support.cases.joint_backend_scenarios import DT, FRAME, MODEL
from tests.support.extension_case_runner import EPS, compare

FIELDS = (*FRAME, 'ctrl')


def _reference(inputs):
    delta = DT * inputs['ctrl']
    velocity = inputs['qvel'] + delta
    advance = DT * velocity
    state = dict(time=inputs['time'] + DT, qpos=inputs['qpos'] + advance, qvel=velocity, ctrl=inputs['ctrl'].copy())
    rules = dict(time=dict(kind='float'), ctrl=dict(kind='exact'),
                 qvel=dict(kind='sum', terms=[inputs['qvel'], delta], rounds=1),
                 qpos=dict(kind='sum', terms=[inputs['qpos'], advance], rounds=1))
    return state, rules


def cases(capability, seed):
    """The runner sees the first physics step; sequence consumers replay all three cycles."""
    rng = np.random.default_rng(seed)
    for nenv in (128, 129):
        for period in (2, 4):
            rows = np.arange(nenv)
            still = rows % 11 == 3
            scale = (rng.permutation(nenv)[:, None].astype(np.float32) + 1) / 64
            velocity = scale / 4
            velocity[still] = 0
            actions = np.stack([scale, -2 * scale, 3 * scale])
            actions[:, still] = 0
            inputs = dict(qpos=-scale, qvel=velocity, time=np.zeros(nenv, np.float32), ctrl=actions[0].copy())
            ids = np.array([nenv - 1, 0, 126])
            reset = dict(env_ids=ids, qpos=2 * scale[ids], qvel=-scale[ids])
            yield dict(name=f'joint_backend_{nenv}_d{period}', capability=capability, nenv=nenv, source=MODEL,
                       segments=('actuation', 'integrate_euler'), models=dict(actuation='arm', integrate_euler='arm'),
                       inputs=inputs, outputs=FIELDS, reference=_reference, period=period, actions=actions,
                       reset_tick=period + period // 2, reset=reset)


def initial_scene(case):
    """Rebuild the scene before the first control submission."""
    return {name: case['inputs'][name].copy() for name in FRAME}


def action_holds(case):
    """Physics tick by environment: action index, or -1 until the next submission."""
    period = case['period']
    cycles = np.arange(len(case['actions']) * period) // period
    owners = np.broadcast_to(cycles[:, None], (len(cycles), case['nenv'])).copy()
    start = case['reset_tick']
    owners[start:(start // period + 1) * period, case['reset']['env_ids']] = -1
    return owners


def _restart(scene, reset):
    ids = reset['env_ids']
    scene['time'][ids] = 0
    for name in ('qpos', 'qvel'):
        scene[name][ids] = reset[name]


def sequence_frames(case):
    """Yield independent pre-step inputs, post-step state and boundary-only observations."""
    scene = initial_scene(case)
    rows = np.arange(case['nenv'])
    for tick, owners in enumerate(action_holds(case)):
        if tick == case['reset_tick']:
            _restart(scene, case['reset'])
        ctrl = case['actions'][owners, rows]
        ctrl[owners < 0] = 0
        inputs = dict(scene, ctrl=ctrl)
        state, _ = _reference(inputs)
        scene = {name: state[name].copy() for name in FRAME}
        observation = {name: scene[name].copy() for name in FRAME} if (tick + 1) % case['period'] == 0 else None
        yield inputs, state, observation


def _check(actual, expected, phase):
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values, strict=True, err_msg=f'{phase}: {name}')


def _published(backend):
    return dict(time=backend.time, qpos=backend.joint_pos, qvel=backend.joint_vel)


def check_sequence(case, backend):
    """Drive a fresh backend, checking continuity and replaying each actual entry."""
    previous = initial_scene(case)
    backend.sim.write(**previous)
    backend.refresh()
    published = previous.copy()
    frames = sequence_frames(case)
    tick = 0
    max_step = max_chain = 0.0
    backend.set_control(case['actions'][0])
    for cycle in range(len(case['actions'])):
        backend.write_data_to_sim()
        pending = case['actions'][(cycle + 1) % len(case['actions'])]
        backend.set_control(pending)
        for substep in range(case['period']):
            inputs, state, observation = next(frames)
            phase = f'tick {tick}'
            if tick == case['reset_tick']:
                backend.sim.reset(**case['reset'])
                _restart(previous, case['reset'])
            entry = backend.sim.read(*FIELDS)
            _check(entry, dict(previous, ctrl=inputs['ctrl']), f'{phase} entry')
            _check(_published(backend), published, f'{phase} before')
            backend.step()
            live = backend.sim.read(*FIELDS)
            _check(live, dict(time=entry['time'] + DT, ctrl=inputs['ctrl']), f'{phase} live')
            _check(dict(ctrl=backend.ctrl), dict(ctrl=pending), f'{phase} staged')
            _check(_published(backend), published, f'{phase} before refresh')
            expected, rules = _reference(entry)
            checks = compare(live, expected, rules, case['nenv'])
            for name in FRAME:
                max_step = max(max_step, checks[name]['max_ratio'])
                target = state[name].astype(float)
                ratio = abs(live[name] - target) / (EPS * (abs(target) + 1))
                max_chain = max(max_chain, float(ratio.max()))
            previous = {name: live[name] for name in FRAME}
            if substep == case['period'] - 1:
                assert observation is not None
                backend.refresh()
                published = previous.copy()
                _check(_published(backend), published, f'{phase} refresh')
                _check(backend.sim.read(*FIELDS), live, f'{phase} after refresh')
                _check(dict(ctrl=backend.ctrl), dict(ctrl=pending), f'{phase} staged after refresh')
            else:
                assert observation is None
            tick += 1
    assert next(frames, None) is None
    return dict(step=max_step, chain=max_chain)
