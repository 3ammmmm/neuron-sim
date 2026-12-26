"""A fixed-pose PBD sample and a single maximal-coordinate commit per tick."""

from copy import copy
from inspect import signature
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import launcher
from neuron_sim.coupling.pbd_rigid import pbd_rigid_step
from neuron_sim.pbd.core import step_pbd
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.sim import Sim
from neuron_sim.pbd.core.pbd_step_state import Plan
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from tests.support.cases.exchange_wakeup_reference import empty_history
from tests.coupling.pbd_rigid.test_pbd_reaction_reference import Errors
from tests.coupling.pbd_rigid.test_pbd_rigid_step_behaviour import XML
from tests.coupling.deformable.test_rigid_fem_cable_joint import _launch

MODEL = SimpleNamespace(nbody=3, nedge=1, nsupport=0, nattachment=0, dt=.5,
                        linear_threshold=2., angular_threshold=.25, sleep_duration=.875)
STAGES = ('integrate_euler', 'pbd_step_entry', 'coupling_point_motion', 'pbd_rigid_exchange_initialize',
          'pbd_rigid_exchange_sweep', 'pbd_rigid_exchange_recover', 'pbd_rigid_trace',
          'coupling_wrench_merge', 'coupling_generalized_load')


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    programs = {}
    simulate = _conv.Kernel.simulate_batch

    def step(sim, segment, count):
        calls = []
        stages = STAGES if segment == 'pbd_rigid_step' else ('step_sleep',)

        def launch(kernel, *args):
            if kernel.segment not in stages:
                return simulate(kernel, *args)
            calls.append(kernel.segment)
            assert kernel.G == 1 and 0 < kernel.sbuf_peak <= _conv.CAPACITY
            if request.param == 'nki':
                return simulate(kernel, *args)
            key = kernel.segment, kernel.shapes, kernel.sbuf_peak
            folder = programs.get(key) or tmp_path_factory.mktemp(kernel.segment)
            physical = copy(kernel)
            physical.reads = tuple(signature(kernel.function).parameters)[:len(args)]
            physical.writes = kernel.output_names or kernel.writes
            return _launch(programs, key, physical, args, folder)

        with pytest.MonkeyPatch.context() as patch, _testing.simulator_only():
            patch.setattr(_conv.Kernel, 'simulate_batch', launch)
            sim.step()
        records = [entry['segment'] for entry in launcher.last_run()['steps']]
        assert records[-1] == segment and records.count(segment) == 1
        batches = (count + 127) // 128
        expected = [name for name in stages for _ in range(batches)]
        if stages == STAGES:
            assert 'integrate_euler' not in records
            expected[3*batches:6*batches] = STAGES[3:6] * batches
        assert calls == expected

    return step


def _scene(count, owner):
    rows = np.arange(count)
    rigid, flexible = (Sim(XML, count, 'sim') for _ in range(2))
    history = empty_history(MODEL, count, np.float32)
    history.xquat[..., 0] = 1
    history.inv_mass.fill(.5)
    history.inv_inertia[:] = np.eye(3) / 4
    history.edges[:] = [owner, 1]
    history.valid[:, 0] = rows % 4 != 3
    history.sleeping.fill(True)
    history.quiet_time.fill(MODEL.sleep_duration)
    history.qacc_warmstart.fill(.375)
    history.qacc[:, 1, 1] = .125
    step_sleep.enable(rigid, **{key: value for key, value in vars(MODEL).items() if key != 'dt'},
                      **{name: getattr(history, name) for name in sleep_step.BINDING.reads})
    position = np.zeros((count, 2, 3), np.float32)
    position[:, 0, owner] = (1 + (4 + rows % 5) / 32) * np.where(rows % 2, -1, 1)
    scalar = np.ones((count, 1), np.float32)
    links = dict(link_id=np.array([51]), link_nodes=np.array([[17]]), link_bodies=np.array([70 + owner]),
                 generation=np.zeros((count, 1), np.int64), weights=scalar[..., None],
                 local_anchor=np.zeros((count, 1, 3), np.float32), compliance=scalar / 4,
                 constraint_valid=np.ones((count, 1), bool))
    plan = Plan((13, 17), ((0, 1),), mode='frame', iterations=1)
    family = (np.array([23]), scalar, np.zeros_like(scalar), np.zeros_like(scalar, bool))
    pbd_rigid_step.enable(flexible, plan, bodies=[1], rigid_id=[70 + owner], iterations=1,
                          body_inv_mass=np.zeros_like(scalar), inv_inertia=np.zeros((count, 1, 3, 3), np.float32),
                          body_valid=np.ones_like(scalar, bool), links=links, position=position,
                          velocity=np.zeros_like(position), acceleration=np.zeros_like(position),
                          inv_mass=np.tile(np.array([0, 1], np.float32), (count, 1)),
                          valid=np.ones((count, 2), bool), families={'distance': family})
    return rigid, flexible, history, links


@pytest.fixture(scope='module', params=[7, 129])
def count(request):
    return request.param


@pytest.fixture(scope='module', params=[0, 2])
def owner(request):
    return request.param


@pytest.fixture(scope='module')
def frames(execute, count, owner):
    rigid, flexible, history, links = _scene(count, owner)
    rows = np.arange(count)
    records = []
    for tick in range(5):
        before = history.replace(**step_sleep.read(rigid))
        flexible.write(qpos=np.concatenate((before.xpos[:, owner], before.xquat[:, owner]), axis=-1),
                       qvel=np.zeros((count, 6), np.float32))
        drive = (rows % 5 != 0) & (tick == 1)
        attached = (tick == 0) | ((tick == 1) & (rows % 3 != 1)) | (tick == 4)
        links['constraint_valid'] = attached[:, None]
        links['generation'].fill(int(tick == 4))
        pbd_rigid_step.set_links(flexible, **links)
        step_pbd.set_activity(flexible, distance=drive[:, None])
        nodes = step_pbd.read_state(flexible)
        if records:
            for name in ('position', 'velocity'):
                equal(nodes[name], records[-1][4]['nodes'][name], strict=True)
            for name in sleep_step.BINDING.writes:
                equal(getattr(before, name), records[-1][5][name], strict=True)
        execute(flexible, 'pbd_rigid_step', count)
        joint = pbd_rigid_step.read_state(flexible)
        load = np.zeros_like(before.xfrc_applied)
        load[:, owner] = joint['xfrc_applied'][:, 0]
        step_sleep.write(rigid, xfrc_applied=load)
        execute(rigid, 'step_sleep', count)
        records.append((before, nodes, drive, attached, joint, step_sleep.read(rigid)))
    return records


def _projection(before, nodes, drive, attached, owner):
    initial = nodes['position'].astype(float)
    predicted = initial + MODEL.dt * nodes['velocity']
    fixed = initial[drive, 0]
    predicted[drive, 1] = fixed - np.sign(fixed)
    gap = before.xpos[:, owner].astype(float) - predicted[:, 1]
    delta = np.where(attached[:, None], gap / 2, 0.)
    final = predicted.copy()
    final[:, 1] += delta
    return predicted, gap, delta, final, (final - initial) / MODEL.dt


@pytest.mark.simulator
@pytest.mark.compiled
def test_pbd_response(frames, owner):
    errors = Errors(np.float32)
    for tick, (before, nodes, drive, attached, joint, _) in enumerate(frames):
        predicted, gap, delta, final, velocity = _projection(before, nodes, drive, attached, owner)
        equal(joint['active'][:, 0], attached)
        equal(joint['source_valid'][:, 0], attached)
        equal(joint['old_valid'][:, 0], attached)
        equal(joint['claimed_slot'][:, 0], np.where(attached & (tick == 1), 0, -1))
        equal(joint['nodes']['history_valid'][:, 0], drive)
        equal(joint['nodes']['position'][:, 0], nodes['position'][:, 0], strict=True)
        equal(joint['xfrc_applied'][~attached], 0)
        equal(joint['xfrc_applied'][np.arange(len(drive)) % 5 == 0], 0)
        equal(joint['xfrc_applied'][..., 3:], 0)
        errors.check('distance', joint['distance_position'], predicted)
        errors.check('position', joint['nodes']['position'], final)
        errors.check('velocity', joint['nodes']['velocity'], velocity)
        errors.check('multiplier', joint['multiplier'][:, 0], delta)
        errors.check('impulse', joint['body_impulse'][:, 0], -delta / MODEL.dt)
        errors.check('force', joint['xfrc_applied'][:, 0, :3], -delta / MODEL.dt**2)
        if attached.any():
            matrix = np.broadcast_to(2 * np.eye(3), (attached.sum(), 3, 3))
            errors.solve(matrix, gap[attached], joint['delta_multiplier'][attached, 0, 0], delta[attached])


@pytest.mark.simulator
@pytest.mark.compiled
def test_wake_commit(frames, owner):
    errors = Errors(np.float32)
    for tick, (before, nodes, drive, attached, joint, actual) in enumerate(frames):
        delta = _projection(before, nodes, drive, attached, owner)[2]
        wrench = np.zeros_like(before.xfrc_applied)
        wrench[:, owner, :3] = -delta / MODEL.dt**2
        expected = sleep_step.run(MODEL, before.replace(xfrc_applied=wrench))
        for name in sleep_step.BINDING.writes:
            target = getattr(expected, name)
            if name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart', 'solver_seed'):
                errors.check(name, actual[name], target.astype(float))
            else:
                equal(actual[name], target, strict=True, err_msg=f'{tick}: {name}')
        loaded = np.any(wrench[:, owner] != 0, axis=1)
        equal(loaded, (np.arange(len(loaded)) % 5 != 0) & attached & (tick != 0))
        wake = np.zeros_like(before.sleeping)
        wake[:, owner] = loaded
        wake[:, 1] = loaded & before.valid[:, 0]
        equal(actual['wake'], wake)
        equal(actual['first_awake'], wake & before.sleeping)
        equal(actual['sleeping'][:, 2 - owner], True)
        frozen = actual['sleeping'] & before.sleeping
        for name in ('xpos', 'xquat', 'qvel', 'qacc_warmstart'):
            equal(actual[name][frozen].tobytes(), getattr(before, name)[frozen].tobytes(), err_msg=name)
        equal(actual['xfrc_applied'], 0)
        equal(actual['wake_request'], False)
        if tick in (1, 4):
            assert loaded.any() and before.sleeping.all()
            velocity = joint['body_impulse'][loaded, 0].astype(float) * .5
            errors.check('first velocity', actual['qvel'][loaded, owner, :3], velocity)
            errors.check('first position', actual['xpos'][loaded, owner],
                         before.xpos[loaded, owner] + MODEL.dt * velocity)
            assert np.all(actual['qvel'][wake[:, 1], 1, 1] == .0625)
