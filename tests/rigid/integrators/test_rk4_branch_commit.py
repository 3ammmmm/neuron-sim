"""Replay two RK4 branches sharing one evaluated start, with separate publication."""

from copy import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4.static import BINDING
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.rigid.integrators import rk4_final_state as _rk4_final_state
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4

STATE = ('qpos', 'qvel', 'act', 'time')
POINT = STATE + ('qacc', 'act_dot', 'ctrl', 'qfrc_applied')
XML = '''<mujoco>
  <option timestep=".0625" integrator="RK4" gravity="0 0 0"><flag constraint="disable"/></option>
  <worldbody>
    <body><joint type="ball" damping=".1"/><geom type="box" size=".4 .5 .6" mass="3"/></body>
    <body pos="2 0 0"><joint name="rail" type="slide" stiffness="5" damping=".5"/>
      <geom type="sphere" size=".2" mass="2"/></body>
  </worldbody>
  <actuator><general joint="rail" dyntype="filter" dynprm=".25"/></actuator>
</mujoco>'''


def branch_inputs(nenv, dtype=np.float32):
    """Return C sources, their shared batched start and two stage-two input pairs."""
    mjm = loader.compile_source(XML)
    sources = []
    for row in range(nenv):
        source = mujoco.MjData(mjm)
        offset = row / 512
        source.time = .375 + offset
        source.qpos[:] = [.5, -.5, .5, .5, .25 + offset]
        source.qvel[:] = [1 + offset, -.75, .5, -.5 - offset]
        source.act[:] = .125 + offset
        source.ctrl[:] = .5
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    model = loader.put_model(mjm).cast(dtype)
    initial = loader.put_data(mjm, sources, model, dtype)
    pulses = {key: (initial.ctrl + sign * (1 + initial.act),
                    sign * (1 + initial.time[:, None]) * np.array([2, -1, 3, 8], dtype=dtype))
              for key, sign in [('A', 1), ('B', -1)]}
    return mjm, sources, model, initial, pulses


def _fields(data, names):
    return {name: np.array(getattr(data, name), copy=True) for name in names}


def _exact(data, saved):
    for name, value in saved.items():
        np.testing.assert_array_equal(getattr(data, name), value, err_msg=name)


def _c_step(mjm, source, pulse):
    points = []

    def control(model, data):
        ctrl, force = pulse if len(points) == 1 else (source.ctrl, source.qfrc_applied)
        data.ctrl[:] = ctrl
        data.qfrc_applied[:] = force
        point = mujoco.MjData(model)
        point.time = data.time
        for name in ('qpos', 'qvel', 'act', 'ctrl', 'qfrc_applied'):
            getattr(point, name)[:] = getattr(data, name)
        points.append(point)

    final = copy(source)
    previous = mujoco.get_mjcb_control()
    try:
        mujoco.set_mjcb_control(control)
        mujoco.mj_step(mjm, final)
    finally:
        mujoco.set_mjcb_control(previous)
    assert len(points) == 4
    for point in points:
        mujoco.mj_forward(mjm, point)
    np.testing.assert_array_equal(final.qacc_warmstart, points[-1].qacc)
    return *points, final


def branch_reference(mjm, sources, pulse):
    """Four evaluation points and a distinct commit, batched from independent C steps."""
    rows = [_c_step(mjm, source, pair) for source, pair in zip(sources, zip(*pulse, strict=True), strict=True)]
    return [{name: np.stack([getattr(row[index], name) for row in rows]) for name in names}
            for index, names in enumerate([POINT] * 4 + [BINDING.writes])]


def _check(data, expected):
    state = {name: expected[name] for name in STATE}
    testing.assert_fields(vars(data), state, BINDING.segment, dtype=data.dtype)
    rates = {name: expected[name] for name in ('qacc', 'act_dot') if name in expected}
    testing.assert_fields(vars(data), rates, 'forward', dtype=data.dtype)
    if 'ctrl' in expected:
        _exact(data, {name: expected[name] for name in ('ctrl', 'qfrc_applied')})
    else:
        warmstart = expected['qacc_warmstart'].astype(np.float64)
        error = np.abs(data.qacc_warmstart - warmstart) / (1 + np.abs(warmstart))
        assert error.max() <= 16 * np.finfo(np.float32).eps, 'qacc_warmstart'


def _evaluate(model, state, pulse):
    ctrl, force = pulse
    return launcher.run_plan(model, state.replace(ctrl=ctrl, qfrc_applied=force), device='reference', nstep=0)


def _serial(model, initial, pulse):
    points = [initial]

    def forward(dynamics, state):
        inputs = pulse if len(points) == 1 else (initial.ctrl, initial.qfrc_applied)
        points.append(_evaluate(dynamics, state, inputs))
        return points[-1]

    final = integrate_rk4.run(model, initial, forward=forward)
    np.testing.assert_array_equal(final.qacc_warmstart, points[-1].qacc)
    return [*points, final]


class Branch:
    def __init__(self, model, initial, pulse):
        self.model = model
        self.initial = self.visible = initial
        self.pulse = pulse
        self.points = [initial]
        self.history = [(initial.qvel, initial.qacc, initial.act_dot)]

    def advance(self):
        stage = len(self.history)
        state = _rk4_stage_state.run(self.model, self.initial, self.history, stage)
        inputs = self.pulse if stage == 1 else (self.initial.ctrl, self.initial.qfrc_applied)
        point = _evaluate(self.model, state, inputs)
        rate = point.qvel.copy()
        interval = self.initial.dtype.type(self.model.opt.timestep * (.5 if stage < 3 else 1))
        rate[:, :3] = _math.deriv_expmap(interval * self.history[-1][0][:, :3], rate[:, :3])
        self.history.append((rate, point.qacc, point.act_dot))
        self.points.append(point)

    def finish(self):
        final = _rk4_final_state.run(self.model, self.initial, self.history)
        acceleration = sum(weight * entry[1] for weight, entry in zip((1, 2, 2, 1), self.history, strict=True)) / 6
        self.pending = final.replace(time=self.initial.time + self.model.opt.timestep, qacc=acceleration,
                                     qacc_warmstart=self.history[-1][1])

    def commit(self):
        self.visible = self.initial.replace(**_fields(self.pending, BINDING.writes))


@pytest.fixture(params=[1, 7, 129], scope='module')
def case(request):
    mjm, sources, model, initial, pulses = branch_inputs(request.param)
    references = {key: branch_reference(mjm, sources, pulse) for key, pulse in pulses.items()}
    return model, initial, pulses, references


@pytest.mark.parametrize('order', ['AB', 'BA'])
def test_serial_replay(case, order):
    model, initial, pulses, references = case
    saved = _fields(initial, BINDING.reads)
    for key in order:
        replay = _serial(model, initial, pulses[key])
        for data, expected in zip(replay, references[key], strict=True):
            _check(data, expected)
        _exact(initial, saved)


@pytest.mark.parametrize('selected', ['A', 'B', 'AB', 'BA'])
def test_interleaved_commit(case, selected):
    model, initial, pulses, references = case
    saved = _fields(initial, BINDING.reads)
    branches = {key: Branch(model, initial, pulse) for key, pulse in pulses.items()}
    for key in 'ABBAAB':
        branch = branches[key]
        branch.advance()
        _check(branch.points[-1], references[key][len(branch.points) - 1])
        _exact(initial, saved)
        for other in branches.values():
            _exact(other.visible, saved)
    for key, branch in branches.items():
        branch.finish()
        _check(branch.pending, references[key][-1])
        np.testing.assert_array_equal(branch.pending.qacc_warmstart, branch.points[-1].qacc)
        _exact(branch.visible, saved)
        replay = _serial(model, initial, pulses[key])
        for point, serial in zip(branch.points, replay[:-1], strict=True):
            _exact(point, _fields(serial, POINT))
        _check(branch.pending, _fields(replay[-1], BINDING.writes))
    for index, key in enumerate(selected):
        branches[key].commit()
        for name, branch in branches.items():
            if name in selected[:index + 1]:
                _check(branch.visible, references[name][-1])
                _exact(branch.visible, _fields(branch.pending, BINDING.writes))
                _exact(branch.visible, {field: saved[field] for field in BINDING.reads if field not in BINDING.writes})
            else:
                _exact(branch.visible, saved)
        _exact(initial, saved)


def test_scratch_isolation(case):
    model, initial, pulses, references = case
    saved = _fields(initial, BINDING.reads)
    left, right = [Branch(model, initial, pulse) for pulse in pulses.values()]
    for branch in (left, right):
        for _ in range(3):
            branch.advance()
        branch.finish()
    left.commit()
    published = _fields(left.visible, BINDING.writes)
    retained = [_fields(point, POINT) for point in right.points]
    pending = _fields(right.pending, BINDING.writes)
    for point in left.points[1:]:
        for name in (*STATE, 'qacc', 'act_dot'):
            getattr(point, name).fill(-17)
    for name in BINDING.writes:
        getattr(left.pending, name).fill(-29)
    _exact(initial, saved)
    _exact(left.visible, published)
    _exact(right.visible, saved)
    for point, snapshot in zip(right.points, retained, strict=True):
        _exact(point, snapshot)
    _exact(right.pending, pending)
    right.commit()
    _check(right.visible, references['B'][-1])


@pytest.mark.parametrize('activation_only', [False, True])
def test_reject_swapped_second_derivatives(case, activation_only):
    model, initial, pulses, references = case
    left, right = [Branch(model, initial, pulse) for pulse in pulses.values()]
    left.advance()
    right.advance()
    if activation_only:
        left.history[1], right.history[1] = ((*left.history[1][:2], right.history[1][2]),
                                             (*right.history[1][:2], left.history[1][2]))
    else:
        left.history[1], right.history[1] = right.history[1], left.history[1]
    for key, branch in zip('AB', (left, right), strict=True):
        branch.advance()
        with pytest.raises(AssertionError, match='act' if activation_only else 'qvel'):
            _check(branch.points[-1], references[key][2])


def test_reject_early_overwrite(case):
    model, initial, pulses, references = case
    branch = Branch(model, initial, pulses['A'])
    branch.advance()
    branch.initial = branch.points[-1]
    branch.advance()
    with pytest.raises(AssertionError, match='qpos'):
        _check(branch.points[-1], references['A'][2])


def test_reject_wrong_commit(case):
    model, initial, pulses, references = case
    left, right = [Branch(model, initial, pulse) for pulse in pulses.values()]
    for branch in (left, right):
        for _ in range(3):
            branch.advance()
        branch.finish()
    left.pending = right.pending
    left.commit()
    with pytest.raises(AssertionError, match='qpos'):
        _check(left.visible, references['A'][-1])
