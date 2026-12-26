"""Follow physical CG starts, trial derivatives and RK4 history separately."""

from copy import copy
from dataclasses import dataclass, replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4.static import BINDING
from neuron_sim.types import Data
from tests.solver.newton import test_rk4_stage_warmstart_lineage as lineage
from tests.runtime.test_launcher_behaviour import metrics, mjref
from tests.rigid.integrators.test_rk4_branch_commit import _exact, _fields

CASES = [(1, 'AB'), (7, 'BA'), (129, 'AB')]
PREPARE = ('mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation', 'mj_fwdAcceleration')


def _reference(mjm, source, force):
    final = copy(source)
    final.qfrc_applied[:] = force
    points = []

    def observe(model, data):
        points.append(_fields(data, lineage.STATE + ('qacc_warmstart', 'qfrc_applied')))

    previous = mujoco.get_mjcb_control()
    try:
        mujoco.set_mjcb_control(observe)
        mujoco.mj_RungeKutta(mjm, final, 4)
    finally:
        mujoco.set_mjcb_control(previous)
    assert len(points) == 3 and not final.warning.number.any()
    return points, final


def _prepare(mjm, data):
    states = []
    for lane in range(data.nenv):
        state = mujoco.MjData(mjm)
        state.time = float(data.time[lane])
        for key in ('qpos', 'qvel', 'qfrc_applied', 'qacc_warmstart'):
            getattr(state, key)[:] = getattr(data, key)[lane]
        for stage in PREPARE:
            getattr(mujoco, stage)(mjm, state)
        state.efc_b.fill(0)
        state.efc_force.fill(0)
        mjref.round_data_f32(state)
        states.append(state)
    return states


@dataclass
class Frame:
    entry: Data
    start: np.ndarray
    result: Data


@dataclass
class Branch:
    frames: tuple[Frame, ...]
    committed: Data


class Trials:
    def __init__(self, enabled, launch):
        from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
        from neuron_sim.solver.cg.solve_cg import kernel as solve_cg

        self.enabled = enabled
        self.launch = launch
        self.mjm, self.sources, _, _ = lineage._scene('solve_cg', 'training', enabled, 129, np.float32)
        self.mjm.opt.iterations = 1
        self.mjm.opt.ls_iterations = 4
        self.model = loader.put_model(self.mjm).cast(np.float32)
        self.table = metrics.Tolerances.load()
        self.frames = []
        self.errors = {}
        self.cg = solve_cg.build(self.model)
        with patch.object(solve_cg, 'build', return_value=replace(self.cg, run=self.solve)):
            self.plan = integrate_rk4.build(self.model)

    def solve(self, entry, launch):
        starts = []
        inputs = []

        def trace(leaf, *args):
            if leaf.segment == 'cg_start':
                inputs.append({key: arg.copy() for key, arg in zip(leaf.input_names, args, strict=True)})
            outputs = launch(leaf, *args)
            if leaf.segment == 'cg_start':
                starts.append(outputs[leaf.output_names.index('qacc')].copy())
            return outputs

        result = self.cg.run(entry, trace)
        assert len(inputs) == (entry.nenv + 127) // 128
        assert 'qacc_warmstart' in inputs[0]
        for key in inputs[0]:
            target = getattr(entry, key)
            actual = np.concatenate([batch[key] for batch in inputs])[:entry.nenv].reshape(target.shape)
            np.testing.assert_array_equal(actual, target, err_msg=f'physical {key}')
        start = np.concatenate(starts)[:entry.nenv].reshape(entry.qacc.shape)
        self.frames.append(Frame(entry, start, result))
        return result

    def check(self, frame, history):
        entry, result = frame.entry, frame.result
        for state in (entry, result):
            np.testing.assert_array_equal(state.qacc_warmstart, history, err_msg='step history')
        states = _prepare(self.mjm, entry)
        expected = loader.put_data(self.mjm, states, self.model, np.float32)
        for key in ('M', 'qfrc_smooth', 'qacc_smooth', 'efc_active'):
            np.testing.assert_array_equal(getattr(entry, key), getattr(expected, key), err_msg=key)
        mask = expected.efc_active.astype(bool)
        for key in ('efc_J', 'efc_D', 'efc_aref', 'efc_frictionloss'):
            np.testing.assert_array_equal(getattr(entry, key)[mask], getattr(expected, key)[mask], err_msg=key)
        selected = entry.qacc_smooth.copy()
        for lane, state in enumerate(states):
            active = entry.efc_active[lane].astype(bool)
            assert active.sum() == state.nefc
            if self.enabled and state.nefc:
                warm = mjref.solver_diagnostics(self.mjm, state, state.qacc_warmstart)['cost']
                smooth = mjref.solver_diagnostics(self.mjm, state, state.qacc_smooth)['cost']
                if warm <= smooth:
                    selected[lane] = history[lane]
            checks = metrics.check_solve(self.mjm, state, 'solve_cg@training', self.table, 'kernel',
                                         qacc=result.qacc[lane], efc_force=result.efc_force[lane, active],
                                         qfrc_constraint=result.qfrc_constraint[lane])
            assert len(checks) == 3
            for check in checks:
                assert check.ok, f'lane {lane}: {check.line()}'
                self.errors[check.field] = max(self.errors.get(check.field, 0.), check.err)
        np.testing.assert_array_equal(frame.start, selected, err_msg='cg_start choice')

    def branch(self, initial, sources, force):
        references = [_reference(self.mjm, source, load) for source, load in zip(sources, force, strict=True)]
        self.frames.clear()
        commits = []

        def observe(leaf, *args):
            if leaf.segment == 'rk4_commit':
                commits.append(args[leaf.reads.index('previous_qacc')].copy())
            return self.launch(leaf, *args)

        final = self.plan.run(initial.replace(qfrc_applied=force.copy()), observe)
        frames = tuple(self.frames)
        assert len(frames) == 3
        rates = np.stack([initial.qacc, *(frame.result.qacc for frame in frames)], axis=1)
        assert len(commits) == (initial.nenv + 127) // 128
        np.testing.assert_array_equal(np.concatenate(commits)[:initial.nenv, 0], rates, strict=True)
        for index, frame in enumerate(frames):
            points = [points[index] for points, _ in references]
            expected = {key: np.stack([point[key] for point in points]) for key in lineage.STATE}
            testing.assert_fields(vars(frame.entry), expected, BINDING.segment, dtype=np.float32)
            for key in ('qfrc_applied', 'qacc_warmstart'):
                np.testing.assert_array_equal(getattr(frame.entry, key), np.stack([point[key] for point in points]))
            self.check(frame, initial.qacc_warmstart)
        finals = [state for _, state in references]
        lineage._fields(final, finals, lineage.STATE, BINDING.segment)
        lineage._fields(final, finals, ('qacc',), 'forward')
        lineage._fields(final, finals, ('qacc_warmstart',), 'integrate_euler')
        np.testing.assert_array_equal(final.qacc_warmstart, frames[-1].result.qacc, strict=True)
        committed = initial.replace(**{key: getattr(final, key) for key in BINDING.writes})
        return Branch(frames, committed)

    def replay(self, entry, history):
        self.solve(entry, self.launch)
        frame = self.frames[-1]
        self.check(frame, history)
        return frame


def exercise(trials, count, order, record_property):
    sources = testing.staged(trials.mjm, trials.sources[:count], 'mj_forward')
    initial = loader.put_data(trials.mjm, sources, trials.model, np.float32)
    snapshot = _fields(initial, vars(initial).keys() - {'nenv', 'dtype'})
    assert np.all(initial.qacc_warmstart != 0)
    forces = {'A': initial.qfrc_applied.copy(), 'B': -2 * initial.qfrc_applied}
    branches = {}
    trials.errors.clear()
    for name in (order + order[::-1] if count == 7 else order):
        branch = trials.branch(initial, sources, forces[name])
        if name in branches:
            _exact(branch.committed, _fields(branches[name].committed, BINDING.writes))
            for current, prior in zip(branch.frames, branches[name].frames, strict=True):
                np.testing.assert_array_equal(current.start, prior.start)
                _exact(current.result, _fields(prior.result, ('qacc', 'efc_force', 'qfrc_constraint')))
        branches[name] = branch
        _exact(branch.committed, {key: value for key, value in snapshot.items() if key not in BINDING.writes})
        _exact(initial, snapshot)
    left, right = (branches[name] for name in 'AB')
    for index in (1, 2):
        assert left.frames[index].entry.qvel[0] != right.frames[index].entry.qvel[0]
    assert left.committed.qacc_warmstart[0] != right.committed.qacc_warmstart[0]
    assert left.frames[0].start[0] == (initial.qacc_warmstart[0] if trials.enabled else forces['A'][0])
    assert right.frames[0].start[0] == forces['B'][0]
    if count == 1:
        first, second, _ = left.frames
        polluted = first.result.qacc.copy()
        bad = trials.replay(second.entry.replace(qacc_warmstart=polluted), polluted)
        assert bool(np.any(bad.start != second.start)) == trials.enabled
        with pytest.raises(AssertionError, match='step history'):
            trials.check(bad, initial.qacc_warmstart)
        for own, other in ((left, right), (right, left)):
            history = own.frames[-1].result.qacc
            states = _prepare(trials.mjm, own.committed)
            entry = loader.put_data(trials.mjm, states, trials.model, np.float32)
            good = trials.replay(entry, history)
            swapped = other.committed.qacc_warmstart.copy()
            bad = trials.replay(entry.replace(qacc_warmstart=swapped), swapped)
            with pytest.raises(AssertionError, match='step history'):
                trials.check(bad, history)
            if own is left:
                assert bool(np.any(bad.start != good.start)) == trials.enabled
            if not trials.enabled:
                _exact(bad.result, _fields(good.result, ('qacc', 'efc_force', 'qfrc_constraint')))
    if count == 129:
        changed = forces['A'].copy()
        changed[-1] *= 2
        alternative = trials.branch(initial, sources, changed)
        for key in BINDING.writes:
            np.testing.assert_array_equal(getattr(alternative.committed, key)[:-1], getattr(left.committed, key)[:-1])
        assert alternative.committed.qacc_warmstart[-1] != left.committed.qacc_warmstart[-1]
    _exact(initial, snapshot)
    record_property('max_solve_error', str(trials.errors))


@pytest.fixture(scope='module', params=[True, False], ids=['warm', 'cold'])
def simulated(request):
    import nki

    return Trials(request.param, lambda leaf, *args: nki.simulate(leaf.function)(*args))


@pytest.mark.simulator
@pytest.mark.parametrize('count,order', CASES)
def test_trial_nki(simulated, count, order, record_property):
    exercise(simulated, count, order, record_property)
