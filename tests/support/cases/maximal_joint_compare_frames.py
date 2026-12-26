"""Seven independent maximal chains; loads are world forces and COM torques."""

from typing import NamedTuple

import numpy as np

from neuron_sim.constraint.maximal import step_maximal_joint as adapter
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING
from tests.support.cases.maximal_joint_step_reference import DT, State
from tests.constraint.maximal.test_step_maximal_joint_behaviour import XML as XML
from tests.constraint.maximal.test_step_maximal_joint_behaviour import _inputs
from tests.constraint.maximal.test_maximal_joint_step import _reference


class Frame(NamedTuple):
    index: int
    phase: str
    reset: tuple[int, ...]
    targets: tuple[tuple[int, int], ...]
    inputs: dict
    expected: dict

    @property
    def support(self):
        return State(*(self.expected[name][:, 0].copy() for name in State._fields))

    def replay(self, entry):
        """Recompute all eight outputs from a detached adapter.read_state snapshot."""
        return replay(entry, self.inputs['joints'])


def replay(entry, joints):
    """Solve one environment at a time with the dense MuJoCo rotation reference."""
    count = len(entry['xpos'])
    data = dict(entry, joints=joints, dt=np.full(count, DT))
    results = []
    for env in range(count):
        data.update(mass=entry['mass'][env], inertia=entry['inertia'][env])
        results.append(_reference(data, env))
    return dict(zip(BINDING.writes, map(np.stack, zip(*results, strict=True)), strict=True))


def frames():
    """Yield detached enable kwargs and float64 results; round only at float32 handoff."""
    _, initial, values = _inputs(7)
    initial.velocity.fill(0)
    initial.omega.fill(0)
    declaration = adapter.extension(5, values.pop('joints'))
    values.update(gravity=[0, 0, -.4], active=True, kinematic=False, force=0., torque=0.)
    base = {}
    for spec in declaration.state:
        name = spec.name.removeprefix('maximal_')
        if name in values:
            value = np.asarray(values[name], bool if spec.kind == 'bool' else np.float32)
            base[name] = np.broadcast_to(value, (7, *spec.shape)).copy()

    first = ((1, 4), (3, 2), (6, 1))
    second = ((1, 2), (2, 3), (5, 4), (6, 3))
    schedule = (
        ('rest', (), 0, ()), ('load', first, 1, ()), ('hold', first, 1, ()),
        ('reverse', first, -1, ()), ('release', (), 0, ()), ('coast', (), 0, ()),
        ('reload', second, 1, ()), ('reset', (), 0, (1, 5)), ('resume', second, -1, ()),
    )
    state = initial._asdict()
    for index, (phase, targets, sign, reset) in enumerate(schedule):
        inputs = {name: value.copy() for name, value in base.items()}
        for name, value in state.items():
            inputs[name][:] = value
            inputs[name][list(reset)] = base[name][list(reset)]
        if phase == 'rest':
            inputs['gravity'].fill(0)
            inputs['beta'].fill(0)
        for env, body in targets:
            scale = sign * (env + 1) / 8
            inputs['force'][env, body] = scale * np.array([1.5, -.75, 2.])
            inputs['torque'][env, body] = scale * np.array([-.5, .25, .75])
        inputs['joints'] = declaration.joints
        expected = replay(inputs, declaration.joints)
        state = {name: expected[name].astype(np.float32) for name in State._fields}
        yield Frame(index, phase, reset, targets, inputs, expected)


def prepare(sim, frame):
    """Apply only scheduled changes; Sim.reset alone leaves extension fields intact."""
    if frame.index == 0:
        adapter.enable(sim, **frame.inputs)
    else:
        if frame.reset:
            ids = list(frame.reset)
            sim.reset(ids)
            snapshot = adapter.read_state(sim)
            for name in BINDING.writes:
                snapshot[name][ids] = frame.inputs[name][ids] if name in State._fields else 0
            sim._data = sim._data.replace(**{'maximal_' + name: snapshot[name] for name in BINDING.writes})
        adapter.set_inputs(sim, **{name: frame.inputs[name] for name in ('force', 'torque', 'gravity', 'beta')})
    return adapter.read_state(sim)
