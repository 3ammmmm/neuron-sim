"""Execute the resident joint-step device ports with persistent physical batches on both CPU simulators.
"""

import numpy as np
import pytest

from neuron_sim.constraint.maximal import step_maximal_joint as adapter
from neuron_sim.constraint.maximal.maximal_joint_step import reference as numpy_ref
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING
from neuron_sim.runtime import layout, step_extension
from neuron_sim.sim import Sim
from tests.constraint.maximal.test_maximal_joint_step import _compare, _residuals
from tests.constraint.maximal.test_maximal_joint_step import _reference
from tests.constraint.maximal.test_maximal_mixed_joint_step import compiled as compiled
from tests.constraint.maximal.test_step_maximal_joint_behaviour import XML, _inputs, _replay, _result
from tests.support.cases import maximal_joint_step_reference as reference


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, compiled):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    def execute(step, args):
        kernel = step.kernel
        assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
        if request.param == 'trn2':
            item, = step_extension.declarations(step.model)
            topology = tuple((joint.kind, joint.body_id) for joint in item.joints)
            return compiled((kernel.shapes, topology), kernel, args)
        with _testing.simulator_only():
            return kernel.simulate_batch(*args)

    return execute


def _pack(array, start, spec):
    indices = np.arange(start, start + 128)
    indices[indices >= len(array)] = 0
    assert array.shape[1:] == spec.shape
    return array[indices].astype(spec.dtype, copy=False)


class _Stream:
    def __init__(self, sim, launch):
        from neuron_sim.constraint.maximal import maximal_joint_resident as resident

        self.launch = launch
        self.nenv = sim._data.nenv
        self.program = resident.build(sim._model)
        step, = self.program.steps
        constants = resident.constants(sim._model, self.nenv)
        state = step_extension.read_state(sim)
        inputs = self.program.specs.keys() - self.program.slots.keys()
        assert inputs == set(adapter.BINDING.reads) | {'maximal_dt', 'maximal_joints'}
        assert set(self.program.commits) == set(adapter.BINDING.writes)
        assert not (inputs | self.program.commits.keys()) & layout.table(sim._model).keys()
        assert set(self.program.slots) == set(self.program.commits.values())
        assert len(set(self.program.slots.values())) == len(BINDING.writes)
        assert step.kernel.input_names == tuple('maximal_' + name for name in BINDING.reads)
        assert step.kernel.output_names == adapter.BINDING.writes
        self.batches = [{} for start in range(0, self.nenv, 128)]
        self.write(**{name: state[name] for name in adapter.BINDING.reads}, **constants)

    def write(self, **updates):
        for batch, storage in enumerate(self.batches):
            for name, array in updates.items():
                storage[name] = _pack(array, batch * 128, self.program.specs[name])

    def advance(self, replay):
        program = self.program
        step, = program.steps
        kernel = step.kernel
        for batch, storage in enumerate(self.batches):
            args = tuple(storage[step.inputs[port]].reshape(shape)
                         for port, shape in zip(kernel.input_names, kernel.shapes, strict=True))
            for name, arg, dtype in zip(kernel.reads, args, kernel.dtypes, strict=True):
                assert arg.dtype == dtype
                if name != 'joints':
                    expected = _pack(replay[name], 128 * batch, program.specs['maximal_' + name])
                    assert arg.tobytes() == expected.tobytes(), (batch, name)
            outputs = self.launch(step, args)
            for port, array in zip(kernel.output_names, outputs, strict=True):
                value = step.outputs[port]
                spec = program.specs[value]
                assert array.dtype == spec.dtype
                storage[program.slots[value]] = array.reshape(128, *spec.shape)
        for storage in self.batches:
            for name, value in program.commits.items():
                slot = program.slots[value]
                storage[name], storage[slot] = storage[slot], storage.get(name)
        snapshot = {name.removeprefix('maximal_'): np.concatenate([store[name] for store in self.batches])[:self.nenv]
                    for name in adapter.BINDING.writes}
        assert np.isin(snapshot['no_response'], [0, 1]).all()
        snapshot['no_response'] = snapshot['no_response'].astype(bool)
        return _result(snapshot)


def _run(launch, inputs, loads):
    nenv = len(inputs['xpos'])
    sim = Sim(XML, nenv, 'sim')
    adapter.enable(sim, **inputs)
    stream = _Stream(sim, launch)
    replay = _replay(adapter.read_state(sim), inputs['joints'])
    independent = replay.copy()
    results = []
    for updates in loads:
        stream.write(**{'maximal_' + name: value for name, value in updates.items()})
        replay.update(updates)
        independent.update(updates)
        expected = numpy_ref.run(**replay)
        actual = stream.advance(replay)
        _compare(actual, expected, replay)
        _residuals(replay, actual, expected)
        dense = dict(replay, mass=inputs['mass'], inertia=inputs['inertia'])
        dense_reference = tuple(map(np.stack, zip(*(_reference(dense, env) for env in range(nenv)), strict=True)))
        _compare(actual, dense_reference, replay)
        trajectory = numpy_ref.run(**independent)
        for name in reference.State._fields:
            replay[name] = getattr(actual, name)
            independent[name] = getattr(trajectory, name)
        results.append(actual)
    return results


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_recovery(launch, nenv):
    _, initial, inputs = _inputs(nenv)
    force = np.zeros_like(initial.xpos)
    torque = np.zeros_like(force)
    force[:, 4, 1] = np.linspace(-2, 3, nenv)
    torque[:, 2, 0] = np.linspace(1, -.5, nenv)
    loaded = dict(force=force, torque=torque)
    unloaded = dict(force=np.zeros_like(force), torque=np.zeros_like(torque))
    frames = _run(launch, inputs, [loaded, unloaded, {}, {}])
    for previous, current in zip([initial, *frames[:-1]], frames, strict=True):
        for name in reference.State._fields:
            assert getattr(current, name)[:, 0].tobytes() == getattr(initial, name)[:, 0].tobytes()
            assert not np.array_equal(getattr(current, name)[:, 1:], getattr(previous, name)[:, 1:])
        assert not current.no_response.any()


@pytest.mark.simulator
@pytest.mark.parametrize('slot', range(4))
def test_joint_identity(launch, slot):
    _, _, inputs = _inputs(7)
    active = np.ones((7, 4), bool)
    active[1::2, slot] = False
    active[6] = False
    active[6, slot] = True
    disabled, restored = _run(launch, inputs, [dict(active=active), dict(active=np.ones_like(active))])
    np.testing.assert_array_equal(disabled.no_response, ~active)
    assert not restored.no_response.any()


@pytest.mark.simulator
@pytest.mark.parametrize('body', [1, 2, 3, 4])
def test_load_ownership(launch, body):
    _, initial, inputs = _inputs(7)
    for value in initial:
        value[:] = value[0]
    force = np.zeros_like(initial.xpos)
    torque = np.zeros_like(force)
    force[1, body] = [2, -1, .5]
    torque[2, body] = [-.5, .75, 1]
    force[3, 0] = 6
    torque[4, 0] = -3
    force[5, body] = -force[1, body]
    loads = [dict(force=force, torque=torque)]
    if body == 4:
        loads.extend([dict(force=np.zeros_like(force), torque=np.zeros_like(torque)), {}])
    frames = _run(launch, inputs, loads)
    result = frames[0]
    for value in result:
        for env in (3, 4, 6):
            assert value[env].tobytes() == value[0].tobytes()
    for env in (1, 2, 5):
        assert not np.array_equal(result.velocity[env, body], result.velocity[0, body])
    if body == 4:
        for frame, state in enumerate(frames):
            for link in range(1, 5):
                changed = not np.array_equal(state.velocity[1, link], state.velocity[0, link])
                assert changed == (link >= 3 - frame)


@pytest.mark.simulator
def test_support_handover(launch):
    _, initial, inputs = _inputs(7)
    fixed = np.broadcast_to(inputs['fixed'], (7, 5)).copy()
    fixed[1, 1] = True
    fixed[2, 4] = True
    kinematic = np.zeros_like(fixed)
    kinematic[3, 2] = True
    kinematic[4, 3:] = True
    held, released = _run(launch, inputs, [dict(fixed=fixed, kinematic=kinematic),
                                           dict(fixed=np.broadcast_to(inputs['fixed'], fixed.shape),
                                                kinematic=np.zeros_like(fixed))])
    assert held.no_response[1, 0] and held.no_response[4, 3]
    assert not released.no_response.any()
    assert held.omega[3, 2].tobytes() == initial.omega[3, 2].tobytes()
