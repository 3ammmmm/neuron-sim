"""Formal advance, including physical joint-step inputs on both simulation levels."""

import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan, step_extension
from neuron_sim.constraint.maximal import step_maximal_joint as adapter
from neuron_sim.sim import Sim
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING, Joint
from neuron_sim.constraint.maximal.maximal_joint_step import reference as numpy_ref
from tests.support.cases import maximal_joint_step_reference as reference
from tests.constraint.maximal.test_maximal_joint_step_reference import _check
from tests.constraint.maximal.test_maximal_joint_step import BOUND, _compare, _residuals
from tests.constraint.maximal.test_maximal_mixed_joint_step import compiled as compiled

XML = """<mujoco><option timestep="0.03125" gravity="0 0 -.4"/>
<worldbody><body><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/>
</body></worldbody></mujoco>"""


def _inputs(nenv):
    chain, initial = reference.scene(np.float32, nenv, moving=False)
    joints = (Joint('hinge', (0, 1), chain.anchors[0], ((1, 0, 0), (1, 0, 0))),
              Joint('ball', (1, 2), chain.anchors[1]),
              Joint('slider', (2, 3), chain.anchors[2], (0, 1, 0)),
              Joint('fixed', (3, 4), chain.anchors[3], ref_pos=chain.ref_pos))
    return chain, initial, dict(**initial._asdict(), mass=chain.mass, inertia=chain.inertia,
                                joints=joints, fixed=np.arange(5) == 0, beta=reference.BETA)


def _result(snapshot):
    return numpy_ref.JointStepResult(*(snapshot[name] for name in BINDING.writes))


def _replay(snapshot, joints):
    inputs = {name: snapshot[name] for name in BINDING.reads if name in snapshot}
    return dict(**inputs, joints=joints, dt=np.full(len(snapshot['xpos']), reference.DT, np.float32))


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', ['reference', 'nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_trajectory(level, nenv, monkeypatch, compiled):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    chain, initial, inputs = _inputs(nenv)
    sim = Sim(XML, nenv, 'reference' if level == 'reference' else 'sim')
    sim.write(qvel=np.full((nenv, 1), 2, np.float32))
    adapter.enable(sim, **inputs)
    rng = np.random.default_rng(909)
    force, torque = rng.normal(0, .25, (2, nenv, 3, 5, 3)).astype(np.float32)
    physical = []
    simulate = _conv.Kernel.simulate_batch
    topology = tuple((joint.kind, joint.body_id) for joint in inputs['joints'])

    def launch(leaf, *args):
        if leaf.segment != BINDING.segment:
            return simulate(leaf, *args)
        physical.append(dict(zip(leaf.reads, args, strict=True)))
        if level == 'trn2':
            return compiled((leaf.shapes, topology), leaf, args)
        with _testing.simulator_only():
            return simulate(leaf, *args)

    original = numpy_ref.run

    def observe(**values):
        assert level == 'reference'
        physical.append(values)
        return original(**values)

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    monkeypatch.setattr(numpy_ref, 'run', observe)
    previous = initial
    peak = 0.
    for frame, independent in enumerate(reference.trajectory(chain, initial, force, torque)):
        adapter.set_inputs(sim, force=force[:, frame], torque=torque[:, frame])
        before = adapter.read_state(sim)
        replay = _replay(before, inputs['joints'])
        expected = original(**replay)
        same_entry = reference.advance(chain, previous, force[:, frame], torque[:, frame])
        physical.clear()
        sim.step()
        records = launcher.last_run()['steps']
        names = [record['segment'] for record in records]
        assert names[-2:] == ['integrate_euler', adapter.BINDING.segment]
        assert names.count(adapter.BINDING.segment) == 1
        assert len(physical) == (1 if level == 'reference' else (nenv + 127) // 128)
        if level != 'reference':
            assert [step['kernel'] for step in records[-1]['steps']] == [BINDING.segment] * len(physical)
        for name, value in previous._asdict().items():
            actual = np.concatenate([batch[name].reshape(-1, *value.shape[1:]) for batch in physical])
            assert actual[:nenv].tobytes() == value.tobytes()
        snapshot = adapter.read_state(sim)
        result = _result(snapshot)
        _compare(result, expected, replay)
        _residuals(replay, result, expected)
        previous = reference.State(*result[:4])
        for name in reference.State._fields:
            _check(getattr(previous, name), getattr(same_entry.state, name), name)
        for index, joint in enumerate(same_entry.joints):
            _check(result.impulse[:, index, :joint.impulse.shape[1]], joint.impulse, 'impulse')
        for value, target in zip(previous, independent.state, strict=True):
            peak = max(peak, float(np.max(abs(value.astype(float) - target) / (BOUND * (1 + abs(target))))))
        for index, joint in enumerate(independent.joints):
            target = joint.impulse
            delta = result.impulse[:, index, :target.shape[1]].astype(float) - target
            peak = max(peak, float(np.max(abs(delta) / (BOUND * (1 + abs(target))))))
        assert not result.no_response.any()
        base = sim.read('qpos', 'time')
        np.testing.assert_array_equal(base['time'], (frame + 1) * reference.DT)
        np.testing.assert_array_equal(base['qpos'], (frame + 1) * 2 * reference.DT)


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_masks_and_isolation(device):
    _, _, inputs = _inputs(129)
    for name in reference.State._fields:
        inputs[name][:] = inputs[name][0]
    sim = Sim(XML, 129, device)
    adapter.enable(sim, **inputs)
    before = adapter.read_state(sim)
    sim.forward()
    sim.step(0)
    for name, value in adapter.read_state(sim).items():
        np.testing.assert_array_equal(value, before[name])
    before['active'][1, 2] = False
    before['kinematic'][2, 4] = True
    before['force'][128, 4, 1] = 12
    adapter.set_inputs(sim, **{name: before[name] for name in ('active', 'kinematic', 'force')})
    sim.step(2)
    assert sum(step['segment'] == adapter.BINDING.segment for step in launcher.last_run()['steps']) == 2
    actual = _result(adapter.read_state(sim))
    assert actual.no_response[1, 2] and not actual.no_response[0].any()
    assert not actual.impulse[1, 2].any()
    for name in reference.State._fields:
        value = getattr(actual, name)
        assert value[2, 4].tobytes() == before[name][2, 4].tobytes()
        assert value[:, 0].tobytes() == before[name][:, 0].tobytes()
    for value in actual:
        np.testing.assert_array_equal(value[3:128], np.broadcast_to(value[0], value[3:128].shape))
    assert np.linalg.norm(actual.velocity[128, 4] - actual.velocity[0, 4]) > .01


@pytest.mark.parametrize('ends', [(1, 1), (-1, 1), (0, 5), (0., 1.), (1,)])
def test_invalid_topology(ends):
    sim = Sim(XML)
    _, _, inputs = _inputs(1)
    inputs['joints'] = [inputs['joints'][0]._replace(body_id=ends)]
    with pytest.raises(ValueError, match='body IDs'):
        adapter.enable(sim, **inputs)
    assert not plan.declarations(sim._model)


def test_resident_refuses_population_without_joints():
    sim = Sim(XML)
    item = adapter.extension(5, ())
    assert item.joints == ()
    with pytest.raises(NotImplementedError, match='maximal_free_motion: .*without joints.*"cpu" or "simulator"'):
        adapter.resident_extension(sim._model, item, 1)
    assert not plan.declarations(sim._model)


def test_unique_owner_and_plain_plan():
    plain, extended = Sim(XML), Sim(XML)
    _, _, inputs = _inputs(1)
    adapter.enable(extended, **inputs)
    with pytest.raises(ValueError, match='already enabled'):
        adapter.enable(extended, **inputs)
    item, = plan.declarations(extended._model)
    with pytest.raises(ValueError, match='duplicate extension'):
        step_extension.with_extensions(extended._model, item)
    plain.step()
    assert adapter.BINDING.segment not in [step['segment'] for step in launcher.last_run()['steps']]
    assert not step_extension.read_state(plain)
    extended.step()
    for name, value in plain.read('qpos', 'qvel', 'time').items():
        np.testing.assert_array_equal(extended.read(name)[name], value)


def test_same_size_different_connections():
    first, second = Sim(XML), Sim(XML)
    _, _, inputs = _inputs(1)
    adapter.enable(first, **inputs)
    hinge, ball, slider, fixed = inputs['joints']
    inputs['joints'] = hinge, ball._replace(body_id=(0, 2)), slider, fixed
    adapter.enable(second, **inputs)
    expected = numpy_ref.run(**_replay(adapter.read_state(second), inputs['joints']))
    ball.local_anchor[:] = 100
    first.step()
    second.step()
    actual = _result(adapter.read_state(second))
    for value, target in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(value, target)
    assert np.linalg.norm(actual.impulse - adapter.read_state(first)['impulse']) > .01
