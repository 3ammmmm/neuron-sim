"""Shared Sim wiring is test-local; the three adapters retain their own semantics."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.envs import scene as scene_module, gym_batch, joint_backend
from neuron_sim.runtime import launcher
from neuron_sim.envs.interface_step_identity import InterfaceStepIdentity
from neuron_sim.sim import Sim
from tests.support.cases.decimation_terminal_reference import DT, MODEL, restart, scenario


def _equal(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.fixture
def integrations(monkeypatch):
    completed = []
    run = launcher.run_segment

    def trace(model, data, segment, *, device):
        result = run(model, data, segment, device=device)
        if segment == 'integrate_euler':
            completed.append(device)
        return result

    monkeypatch.setattr(launcher, 'run_segment', trace)
    return completed


class _Port:
    """Bind existing Sim-style calls to an explicit physical request or receipt."""

    def __init__(self, sim):
        self.identity = InterfaceStepIdentity(sim)
        self.live = sim
        self.write = sim.write
        self.reset = sim.reset
        self.ticket = None

    def step(self, n=1):
        assert n == 1
        self.ticket = self.identity.advance(self.ticket)

    def read(self, *fields, env_ids=None):
        if self.ticket is None:
            return self.live.read(*fields, env_ids=env_ids)
        return self.identity.read(self.ticket, *fields, env_ids=env_ids)

    def __getattr__(self, name):
        # Everything else (model, device, nenv, dtype, row checks) comes from the live Sim.
        if name == 'live':
            raise AttributeError(name)
        return getattr(self.live, name)


def _shared(sim):
    """A Sim subclass whose construction hands out a new _Port over ``sim``.

    It stays a class, so the adapters' isinstance checks against Sim keep working.
    """

    class Shared(Sim):
        def __new__(cls, *args, **kwargs):
            return _Port(sim)

    return Shared


@pytest.mark.parametrize('owner', ['gym', 'scene', 'backend', 'rotate'])
@pytest.mark.parametrize('nenv,period', [(4, 1), (7, 3), (9, 4), (129, 5)])
def test_shared_interfaces(monkeypatch, integrations, owner, nenv, period):
    sim = Sim(MODEL, nenv)
    for module in (gym_batch, scene_module, joint_backend):
        monkeypatch.setattr(module, 'Sim', _shared(sim))
    gym = gym_batch.GymBatch(MODEL, nenv, terminated=lambda state: state['qpos'][:, 0] > 0, max_episode_steps=3)
    scene = scene_module.Scene(MODEL, nenv)
    backend = joint_backend.JointBackend(MODEL, nenv)
    cart = scene.get_entity('cart')
    ports = [gym.sim, scene.sim, backend.sim]
    logical = np.random.default_rng(1220).permutation(nenv)
    initial, actions, events = scenario(logical, period)
    gym.reset(qpos=initial.qpos, qvel=initial.qvel)
    remaining = np.zeros_like(logical)
    consumed = np.zeros_like(logical)
    elapsed = np.zeros_like(logical)
    held = np.zeros((nenv, 1), np.float32)
    previous_time = np.zeros(nenv, np.float32)
    for tick, event in enumerate(events, 1):
        for port in ports:
            port.ticket = None
        sample = remaining == 0
        held[sample, 0] = actions[sample, consumed[sample]]
        consumed[sample] += 1
        remaining[sample] = period
        _equal(sample, event.sample)
        _equal(consumed, event.count)
        driver = ('gym', 'scene', 'backend')[(tick - 1) % 3] if owner == 'rotate' else owner
        expected = event.advanced
        if driver == 'scene' and sample.any():
            scene.set_controls({'cart': held})
        if driver == 'backend' and sample.any():
            backend.set_control(held)
            backend.write_data_to_sim()
        backend.set_control(-held)
        port = {'gym': gym.sim, 'scene': scene.sim, 'backend': backend.sim}[driver]
        port.ticket = port.identity.request(tick)
        if driver == 'gym':
            obs, _, done, truncated, info = gym.step(held)
            elapsed += 1
            _equal(info['elapsed_steps'], elapsed)
            _equal(truncated, elapsed >= 3)
            _equal(done, event.terminal)
            _equal(obs, np.hstack((expected.qpos, expected.qvel)))
        elif driver == 'scene':
            scene.step(1)
        else:
            backend.step()
        assert port.ticket.step == tick
        for reader in ports:
            reader.ticket = port.ticket
        _equal(backend.time, previous_time)
        for _ in range(2):
            joints = cart.get_joint_state()
            _equal(joints['qpos'], expected.qpos)
            _equal(joints['qvel'], expected.qvel)
            backend.refresh()
            _equal(backend.time, expected.time)
            _equal(backend.joint_pos, expected.qpos)
            _equal(backend.joint_vel, expected.qvel)
            _equal(backend.ctrl, -held)
            state = gym.sim.read('qpos', 'qvel', 'ctrl')
            _equal(state['ctrl'], expected.ctrl)
            _equal(gym._observe(state), np.hstack((expected.qpos, expected.qvel)))
        previous_time = expected.time
        remaining -= 1
        done = joints['qpos'][:, 0] > 0
        _equal(done, event.terminal)
        if done.any():
            ids = np.flatnonzero(done)[::-1]
            gym.sim.ticket = None
            pos = restart(logical[ids])
            reset, _ = gym.reset(ids, qpos=pos, qvel=np.zeros_like(pos))
            _equal(reset[:, :1], event.reset.qpos)
            _equal(cart.get_joint_state()['qpos'], expected.qpos)
            remaining[ids] = 0
            elapsed[ids] = 0
        assert integrations == ['reference'] * tick


def test_interleaved_same_number_across_sims(integrations):
    first, second = (Sim(MODEL, 2) for _ in range(2))
    second.write(ctrl=np.ones((2, 1), np.float32))
    left, right = map(InterfaceStepIdentity, (first, second))
    one, other = left.request(1), right.request(1)
    with pytest.raises(ValueError):
        right.advance(one)
    receipt = right.advance(other)
    local = left.advance(one)
    with pytest.raises(ValueError):
        left.read(receipt, 'qvel')
    with pytest.raises(ValueError):
        right.read(local, 'qvel')
    left.advance(left.request(2))
    _equal(right.read(receipt, 'qvel')['qvel'], np.full((2, 1), DT, np.float32))
    _equal(first.read('time')['time'], np.full(2, 2 * DT, np.float32))
    assert len(integrations) == 3


def test_request_and_receipt_lifetime(integrations):
    sim = Sim(MODEL)
    owner = InterfaceStepIdentity(sim)
    peer = InterfaceStepIdentity(sim)
    request = owner.request(1)
    with pytest.raises(ValueError):
        peer.request(1)
    with pytest.raises(ValueError):
        peer.advance(replace(request))
    for invalid in (None, request):
        with pytest.raises(ValueError):
            peer.read(invalid, 'time')
    receipt = owner.advance(request)
    with pytest.raises(ValueError):
        peer.read(replace(receipt), 'time')
    with pytest.raises(ValueError):
        peer.request(1)
    for invalid in (None, request, receipt):
        with pytest.raises(ValueError):
            peer.advance(invalid)
    _equal(peer.read(receipt, 'time')['time'], np.array([DT], np.float32))
    pending = peer.request(2)
    with pytest.raises(ValueError):
        owner.read(receipt, 'time')
    owner.advance(pending)
    with pytest.raises(ValueError):
        peer.read(receipt, 'time')
    assert len(integrations) == 2


@pytest.mark.parametrize('failure', ['plan', 'snapshot'])
def test_retry_same_request(monkeypatch, integrations, failure):
    sim = Sim(MODEL)
    steps = InterfaceStepIdentity(sim)
    request = steps.request(1)

    def fail(*args, **kwargs):
        with pytest.raises(ValueError):
            steps.advance(request)
        raise RuntimeError('injected failure')

    with monkeypatch.context() as patch:
        if failure == 'plan':
            patch.setattr(launcher, 'run_plan', fail)
        else:
            patch.setattr(sim, 'read', fail)
        with pytest.raises(RuntimeError, match='injected failure'):
            steps.advance(request)
    assert len(integrations) == int(failure == 'snapshot')
    with pytest.raises(ValueError):
        steps.read(request, 'time')
    with pytest.raises(ValueError):
        steps.request(2)
    receipt = InterfaceStepIdentity(sim).advance(request)
    _equal(steps.read(receipt, 'time')['time'], np.array([DT], np.float32))
    assert len(integrations) == 1


@pytest.mark.parametrize('ids', [None, [], [6, 0, 3, 6], np.array([1, 4], np.uint32)])
def test_detached_selections(ids, integrations):
    sim = Sim(MODEL, 7)
    steps = InterfaceStepIdentity(sim)
    ctrl = np.arange(7, dtype=np.float32)[:, None]
    sim.write(ctrl=ctrl)
    receipt = steps.advance(steps.request(1))
    rows = slice(None) if ids is None else ids
    state = steps.read(receipt, 'ctrl', 'qpos', env_ids=ids)
    _equal(state['qpos'], ctrl[rows] * DT**2)
    _equal(state['ctrl'], ctrl[rows])
    state['ctrl'].fill(-1)
    sim.reset()
    _equal(steps.read(receipt, 'ctrl')['ctrl'], ctrl)
    assert len(integrations) == 1


@pytest.mark.parametrize('ids,error', [([-1], IndexError), ([2], IndexError), ([[0]], TypeError),
                                       ([True], TypeError), ([0.0], TypeError)])
def test_invalid_selection(ids, error):
    steps = InterfaceStepIdentity(Sim(MODEL, 2))
    receipt = steps.advance(steps.request(1))
    with pytest.raises(error):
        steps.read(receipt, 'time', env_ids=ids)


@pytest.mark.parametrize('number,error', [(0, ValueError), (2, ValueError), (True, TypeError), (1., TypeError)])
def test_invalid_number(number, error):
    steps = InterfaceStepIdentity(Sim(MODEL))
    with pytest.raises(error):
        steps.request(number)
    assert steps.request(np.int64(1)).step == 1
