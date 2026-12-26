"""Public sleep checkpoint branches. Frame numbers count completed Sim steps."""

import numpy as np

from neuron_sim.solver.sleep import step_sleep
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.sim import Sim

XML = '''<mujoco><option timestep="0.125" gravity="0 0 0"/>
<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
DT = 1 / 8
DURATION = 7 / 16
CUTS = {'accumulating': 2, 'asleep': 4, 'before_event': 6}
EVENT = 7
LAST = 10
EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 4]], np.int32)


def make_sim(nenv, dtype, device='reference'):
    sim = Sim(XML, nenv, device, dtype)
    shape = (nenv, 6)
    velocity = np.zeros((*shape, 6), dtype)
    velocity[..., 2] = 1 / 32
    quiet = np.zeros(shape, dtype)
    quiet[:, :3] = DT
    step_sleep.enable(
        sim, nbody=6, nedge=len(EDGES), linear_threshold=1 / 16, angular_threshold=1 / 8,
        sleep_duration=DURATION, quiet_time=quiet, qvel=velocity,
        xpos=np.arange(nenv * 18, dtype=dtype).reshape(*shape, 3) / 16,
        inv_mass=np.full(shape, .5, dtype), inv_inertia=np.broadcast_to(np.eye(3, dtype=dtype), (*shape, 3, 3)),
        edges=np.broadcast_to(EDGES, (nenv, *EDGES.shape)), valid=np.tile([True, True, False, True], (nenv, 1)))
    return sim


def inputs(step, rows, dtype):
    """Sparse writes in destination order; never clear a spent event from the host."""
    if step == 5:
        return dict(valid=np.tile([True, False, True, True], (len(rows), 1)))
    if step == EVENT:
        force = np.zeros((len(rows), 6, 6), dtype)
        force[:, 4, 0] = 8 * (1 + rows % 3)
        request = np.zeros((len(rows), 6), bool)
        request[:, 5] = True
        return dict(xfrc_applied=force, wake_request=request)
    return {}


def expected(step, nenv, dtype):
    """Closed form: slow drift until sleep, then a single semi-implicit impulse."""
    shape = (nenv, 6)
    sleep_at = np.array([3, 3, 3, 4, 4, 4])
    quiet = np.broadcast_to(np.minimum((step + 4 - sleep_at) * DT, DURATION), shape).astype(dtype)
    wake = np.zeros(shape, bool)
    wake[:, 2:] = step == EVENT
    if step >= EVENT:
        quiet[:, 2:5] = 0
        quiet[:, 5] = (step - EVENT) * DT
    velocity = np.zeros((*shape, 6), dtype)
    velocity[..., 2] = (step < sleep_at) / 32
    acceleration = np.zeros_like(velocity)
    acceleration[:, 4, 0] = 4 * (1 + np.arange(nenv) % 3)
    if step >= EVENT:
        velocity += acceleration * DT
    position = np.arange(nenv * 18, dtype=dtype).reshape(*shape, 3) / 16
    position[..., 2] += np.minimum(step, sleep_at - 1) * DT / 32
    position[..., 0] += velocity[..., 0] * max(0, step - EVENT + 1) * DT
    quat = np.zeros((*shape, 4), dtype)
    quat[..., 0] = 1
    labels = [0, 0, 0, 1, 1, 2] if step < 5 else [0, 0, 1, 1, 1, 2]
    return dict(time=np.full(nenv, step * DT, dtype), flags=np.zeros(nenv, np.int32),
                nisland=np.full(nenv, 3, np.int32), body_island=np.tile(np.array(labels, np.int32), (nenv, 1)),
                quiet_time=quiet, sleeping=quiet == DURATION, active=quiet < DURATION, wake=wake, first_awake=wake,
                xpos=position, xquat=quat, qvel=velocity, qacc_warmstart=acceleration * (step == EVENT),
                solver_seed=acceleration * (step == EVENT + 1), wake_request=np.zeros(shape, bool),
                xfrc_applied=np.zeros_like(velocity))


def check_frame(actual, step, nenv, dtype):
    for name, value in expected(step, nenv, dtype).items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=f'step {step}: {name}')


def _snapshot(sim, order):
    state = step_sleep.read(sim) | sim.read('time')
    return {name: value[order] for name, value in state.items()}


def _advance(sim, rows, step, dtype):
    changes = inputs(step, rows, dtype)
    if changes:
        step_sleep.write(sim, **changes)
    sim.step(1)


def fork(path, cut, nenv, dtype, device='reference'):
    """Return independent snapshots indexed by absolute step, in original row order."""
    if cut not in CUTS.values():
        raise ValueError('unknown sleep checkpoint')
    rows = np.arange(nenv)
    ids = 101 + 7 * rows
    live = make_sim(nenv, dtype, device)
    original = {}
    for step in range(1, LAST + 1):
        _advance(live, rows, step, dtype)
        original[step] = _snapshot(live, rows)
        if step == cut:
            save_state(live, path, env_ids=ids)
    replay = make_sim(nenv, dtype, device)
    restore_state(replay, path, env_ids=ids[::-1])
    resumed = {cut: _snapshot(replay, rows[::-1])}
    for step in range(cut + 1, LAST + 1):
        _advance(replay, rows[::-1], step, dtype)
        resumed[step] = _snapshot(replay, rows[::-1])
    return original, resumed


def check_fork(original, resumed, cut, nenv, dtype):
    assert set(original) == set(range(1, LAST + 1))
    assert set(resumed) == set(range(cut, LAST + 1))
    for step, frame in original.items():
        check_frame(frame, step, nenv, dtype)
        if step >= cut:
            check_frame(resumed[step], step, nenv, dtype)
            for name, value in frame.items():
                np.testing.assert_array_equal(resumed[step][name], value, strict=True, err_msg=f'step {step}: {name}')
