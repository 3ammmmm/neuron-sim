"""Staged replay: independent C solve pairs and component clocks."""

from copy import copy, deepcopy
from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.solver.sleep.sleep_after_noslip import static as ports
from neuron_sim.solver.sleep.sleep_step import static as sleep_step
from tests.support.cases import noslip_step_reference as contact
from tests.solver.sleep.test_sleep_after_noslip import Frame, _scene

SOLVE = ('efc_active', 'efc_force', 'qfrc_constraint', 'qacc', 'qvel')
COMMIT = sleep_step.BINDING.writes
GROUPS = ((0, 1), (2, 3), (4,))


@dataclass
class Sample:
    index: int
    enabled: bool
    control: object
    solve: object
    inputs: object
    reference: dict

    def entry(self, plain):
        """Bind the measured Newton output to this frame's sleep inputs."""
        state = self.inputs
        history = {name: getattr(state, name) for name in sleep_step.BINDING.reads + COMMIT}
        mapped = np.zeros_like(state.sleeping)
        mapped[:, 0] = True
        jacobian = np.zeros((*mapped.shape, 6, 3), state.dtype)
        jacobian[:, 0, :3] = np.eye(3)
        workspace = {'solve_' + name: getattr(plain, name) for name in ports.SOLVE_READS}
        return Frame(state.nenv, state.dtype, **history, **workspace, mapped=mapped, body_jacobian=jacobian)

    def check(self, *, before, after, decision, commit):
        """Check snapshots, not iteration counts or inferred intermediate values."""
        maximum = 0.0
        actual = dict(before=before, after=after, decision=decision, commit=commit)
        for stage, expected in self.reference.items():
            for name, want in expected.items():
                key = f'frame {self.index} {stage}.{name}'
                assert name in actual[stage], key
                got = np.asarray(actual[stage][name])
                assert got.shape == want.shape and got.dtype == want.dtype, key
                if name not in ('qvel', 'xpos', 'qacc', 'efc_force', 'qfrc_constraint'):
                    assert got.tobytes() == want.tobytes(), key
                    continue
                bound = 16 * np.finfo(want.dtype).eps * (1 + np.abs(want.astype(float)))
                ratio = np.max(np.abs(got.astype(float) - want) / bound)
                assert ratio <= 1, f'{key}: error/bound={ratio}'
                maximum = max(maximum, float(ratio))
                if stage in ('before', 'after'):
                    held = ~expected['efc_active'].any(axis=1)
                    if stage == 'after' and not self.enabled:
                        assert got.tobytes() == before[name].tobytes(), key
                else:
                    held = np.ones_like(self.inputs.sleeping)
                    held[:, 0] = self.inputs.sleeping[:, 0]
                    if stage == 'commit':
                        held |= expected['sleeping']
                assert got[held].tobytes() == want[held].tobytes(), key
        return maximum


def _exit(model, solved, dtype):
    result = {name: np.array([getattr(row, name) for row in solved], dtype=dtype)
              for name in ('qfrc_constraint', 'qacc')}
    force = np.zeros((len(solved), 3), dtype)
    active = np.zeros_like(force, bool)
    for lane, row in enumerate(solved):
        active[lane, :row.nefc] = True
        force[lane, :row.nefc] = row.efc_force
        mujoco.mj_Euler(model, row)
    return dict(result, efc_active=active, efc_force=force, qvel=np.array([row.qvel for row in solved], dtype))


def _advance(control, state, after):
    motion = state.qvel.copy()
    motion[:, 0, :3] = after['qvel']
    motion[state.sleeping] = 0
    speed = np.linalg.norm(motion[..., :3].astype(float), axis=-1)
    limit = control.linear_threshold
    assert np.all(abs(speed - limit) > 16 * np.finfo(state.dtype).eps * (1 + limit))
    labels = np.empty_like(state.body_island)
    wake = np.zeros_like(state.sleeping)
    timers = np.empty_like(state.quiet_time)
    for label, members in enumerate(GROUPS):
        labels[:, members] = label
        pulse = state.xfrc_applied[:, members].any(axis=(1, 2))
        wake[:, members] = pulse[:, None]
        elapsed = state.quiet_time[:, members].min(axis=1) + control.dt
        elapsed[pulse | (speed[:, members].max(axis=1) > limit)] = 0
        timers[:, members] = np.minimum(elapsed, control.sleep_duration)[:, None]
    active = timers < control.sleep_duration
    decision = dict(qvel=motion, body_island=labels, wake=wake, active=active, quiet_time=timers)
    velocity = motion + control.dt * state.xfrc_applied
    velocity[~active] = 0
    seed = np.where((active & ~wake)[..., None], state.qacc_warmstart, 0)
    updated = state.replace(
        qvel=velocity, xpos=state.xpos + control.dt * velocity[..., :3], sleeping=~active,
        first_awake=state.sleeping & active, active=active, wake=wake, quiet_time=timers,
        body_island=labels, nisland=np.full_like(state.nisland, len(GROUPS)), solver_seed=seed,
        qacc_warmstart=state.xfrc_applied.copy(), xfrc_applied=np.zeros_like(state.xfrc_applied))
    return decision, updated


def frames(enabled, *, dtype=np.float32, nenv=7, seed=0):
    """Yield 14 frames. send(checked_result) replays the actual exit; next() advances C alone."""
    model, control, state = _scene(dtype, nenv, int(enabled))
    post = copy(model)
    post.opt.noslip_iterations = int(enabled)
    lanes = np.arange(nenv)
    speeds = np.array([.14, -.32, 0., 7 / 48 - 1 / 8192, 7 / 48 + 1 / 8192, -.14, .14])
    state.qvel[:, 0, 0] = speeds[lanes % len(speeds)]
    state.quiet_time[::7, :2] = 3 * control.dt
    state.quiet_time[:, 2] = control.dt
    state.xpos[:, 0, 2] = -.02734375
    state.xpos[6::7, 0, 2] = .25
    pulse = np.random.default_rng(seed).choice([-1.5, 1.5], nenv)
    warm = np.zeros((nenv, 3), dtype)
    for index in range(14):
        if index == 7:
            loaded = (lanes % 7 != 6) & (lanes % 7 != 2)
            state.xfrc_applied[loaded, 0, 0] = pulse[loaded]
        sources, plain, corrected = [], [], []
        for lane in lanes:
            initial = mujoco.MjData(model)
            initial.qpos[:] = state.xpos[lane, 0]
            initial.qvel[:] = state.qvel[lane, 0, :3]
            initial.qacc_warmstart[:] = warm[lane]
            initial.time = index * control.dt
            if state.sleeping[lane, 0] or lane % 7 == 6:
                initial.qpos[2] = .25
                initial.qfrc_applied[2] = -model.opt.gravity[2]
            source, baseline = contact.c_reference(model, initial, dtype)
            sources.append(source)
            plain.append(baseline)
            corrected.append(contact.c_reference(post, initial, dtype)[1] if enabled else copy(baseline))
        solve = loader.put_data(model, sources, control.solve, dtype)
        before = _exit(model, plain, dtype)
        after = _exit(post, corrected, dtype)
        decision, updated = _advance(control, state, after)
        commit = {name: getattr(updated, name).copy() for name in COMMIT}
        reference = dict(before=before, after=after, decision=decision, commit=commit)
        previous = yield Sample(index, enabled, control, solve, deepcopy(state), deepcopy(reference))
        acceleration = after['qacc'] if previous is None else previous.solve_qacc
        if previous is not None:
            updated = state.replace(**{name: getattr(previous, name).copy() for name in COMMIT})
        warm = np.where((updated.active[:, 0] & ~state.sleeping[:, 0])[:, None], acceleration, 0)
        state = updated
