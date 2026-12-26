"""The cable handle after Sim.reset and on a Sim.fork branch: committed snapshots and bound frames stay with
their own Sim and their own time."""

from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from tests.cable.core import test_cable_step_entry as cases

COUNT = 3
MOVING = ('position', 'velocity')


def attached(device):
    """A Sim with the first frame of the step entry cases attached as ``ns.cable.Options``."""
    import neuron_sim as ns
    from neuron_sim.sim import Sim
    from tests.cable.core.test_step_cable_behaviour import XML

    sim = Sim(XML, COUNT, device)
    target, controls = cases.inputs(COUNT, 0, None)
    sim.attach(ns.cable.Options(target, cases.MATERIALS, controls))
    return sim


def _advance(sim, count=1):
    """Step and bind the next frame, as Scene.step does."""
    for _ in range(count):
        sim.step()
        sim.solver('cable').write()


def test_copy_has_its_own_frame_state():
    """The copy ``Sim.fork`` makes of the frame owner shares no target, controls or resident frames."""
    from neuron_sim.cable.core import step_cable

    class Frames:
        def __init__(self):
            self._controls = {'speed': np.zeros(2, np.float32)}
            self._target = {'node_id': np.arange(4)}

    owner = object.__new__(step_cable.Cable)
    owner.__dict__.update(_owner='template', _frames=Frames(), _stored={}, _pending=None)
    branch = copy(owner)
    assert branch._frames is not owner._frames
    host = object.__new__(step_cable.Cable)
    host.__dict__.update(_owner='template', _frames=None, _stored={}, _pending=None,
                         _target={'node_id': np.arange(4)}, _controls={'speed': np.zeros(2, np.float32)})
    other = copy(host)
    other._target['node_id'][:] = -1
    other._controls['speed'][:] = 5
    equal(host._target['node_id'], np.arange(4))
    equal(host._controls['speed'], 0)


def test_rebinding_a_copy_keeps_whether_the_frame_advanced():
    """``Sim.fork`` binds the copy to the branch: a frame that had not advanced waits for the branch's own step,
    one that had counts as advanced, and the copy never holds the template's commit array."""
    from types import SimpleNamespace

    from neuron_sim.cable.core import step_cable

    def owner(sim, pending):
        cable = object.__new__(step_cable.Cable)
        cable.__dict__.update(_owner=sim, _frames=None, _stored={}, _pending=pending,
                              _target={'node_id': np.arange(4)}, _controls={})
        return cable

    template = SimpleNamespace(_data=SimpleNamespace(restored=np.zeros(3)))
    branch = SimpleNamespace(_data=SimpleNamespace(restored=np.zeros(3)))

    waiting = owner(template, template._data.restored)
    copied = copy(waiting)
    copied._sim = branch
    assert copied._sim is branch and copied._pending is branch._data.restored
    with pytest.raises(RuntimeError, match='not advanced'):
        copied._require_advance()
    assert waiting._pending is template._data.restored and waiting._sim is template

    advanced = owner(template, np.zeros(3))
    copied = copy(advanced)
    copied._sim = branch
    assert copied._pending is None
    copied._require_advance()


@pytest.mark.simulator
def test_fork_before_the_first_step_waits_for_the_branch_step(tmp_path):
    """A branch of a Sim whose frame has not advanced reports the Options target, not the empty commit of the
    file, until it steps; then it binds frames like the template."""
    sim = attached('sim')
    path = tmp_path / 'state.bin'
    sim.save(path)
    branch = sim.fork(path)
    template, handle = sim.solver('cable'), branch.solver('cable')
    assert handle._cable._pending is not template._cable._pending
    expected, actual = template.committed(), handle.committed()
    for name, value in expected.items():
        equal(actual[name], value, err_msg=name)
    with pytest.raises(RuntimeError, match='not advanced'):
        handle.write()
    _advance(branch)
    _advance(sim)
    for name in MOVING:
        equal(handle.committed(name)[name], template.committed(name)[name], err_msg=name)


@pytest.mark.simulator
def test_committed_after_reset_is_the_reset_state():
    sim = attached('sim')
    solver = sim.solver('cable')
    initial = solver.committed()
    _advance(sim, 2)
    moved = solver.committed()
    assert any(not np.array_equal(moved[name], initial[name]) for name in MOVING)
    sim.reset([1])
    after = solver.committed()
    for name, value in initial.items():
        equal(after[name][1], value[1], err_msg=name)
        equal(after[name][[0, 2]], moved[name][[0, 2]], err_msg=name)
    equal(solver.bound_ids()[1], initial['node_id'][1])

    # The reset row then advances from the start, like a fresh Sim's first step.
    _advance(sim)
    fresh = attached('sim')
    _advance(fresh)
    stepped, first = solver.committed(), fresh.solver('cable').committed()
    for name in MOVING:
        np.testing.assert_allclose(stepped[name][1], first[name][1], rtol=1e-6, atol=1e-7, err_msg=name)


@pytest.mark.simulator
def test_read_after_reset_and_a_step_uses_the_reset_grid():
    sim = attached('sim')
    _advance(sim, 2)
    sim.step()
    sim.reset([0])
    fresh = attached('sim')
    fresh.step()
    sim.step()
    actual, expected = sim.solver('cable').read(), fresh.solver('cable').read()
    for name in ('node_id', *MOVING):
        np.testing.assert_allclose(actual[name][0], expected[name][0], rtol=1e-6, atol=1e-7, err_msg=name)


@pytest.mark.simulator
def test_fork_branch_frames_never_reach_the_template(tmp_path):
    sim = attached('sim')
    _advance(sim)
    path = tmp_path / 'state.bin'
    sim.save(path)
    branch = sim.fork(path)
    template, handle = sim.solver('cable'), branch.solver('cable')
    assert handle._cable is not template._cable and handle._cable._sim is branch
    branch.step()
    handle.write(stiffness=np.float32(4.0), speed=np.float32(-0.625))
    assert template._cable._controls['stiffness'] == cases.inputs(COUNT, 0, None)[1]['stiffness']
    other = attached('sim')
    _advance(other)
    _advance(sim)
    _advance(other)
    for name in MOVING:
        equal(template.committed(name)[name], other.solver('cable').committed(name)[name], err_msg=name)


@pytest.mark.simulator
def test_clone_moves_the_bound_grid_with_the_row():
    """Sim.clone copies a row's bound frame with it: a grid written for row 0 only and cloned onto row 1 gives
    row 1 the frames of row 0, identities, fixed flags and endpoints included."""
    from neuron_sim.cable.core import cable_step_state as schema
    from neuron_sim.cable.core.cable_batch_state import reference as batch

    sim = attached('sim')
    solver = sim.solver('cable')
    sim.step()
    last = solver.read()
    state = batch.State(**schema.unpack(cases.MODEL, last))
    state.node_id[0, :, 3] = -1                                     # row 0 alone drops an inner node
    target = schema.pack(cases.MODEL, state, length=last['length'], moving=last['moving'])
    solver.write(target=target)
    bound = solver.bound_ids()
    assert not np.array_equal(bound[0], bound[1])
    sim.clone([0], [1])
    equal(solver.bound_ids()[1], bound[0])
    equal(solver.bound_ids()[[0, 2]], bound[[0, 2]])
    sim.step()
    snapshot = solver.committed()
    for name, value in snapshot.items():
        equal(value[1], value[0], err_msg=name)
    equal(snapshot['node_id'][1], target['node_id'][0])
    equal(snapshot['endpoint_fixed'][1], target['endpoint_fixed'][0])

    # The next frame binds from that snapshot, so row 1 keeps the grid of row 0 (the host-held controls move
    # too: see test_clone_moves_the_host_controls_and_the_last_commit).
    solver.write()
    sim.step()
    snapshot = solver.committed()
    for name in ('cable_id', 'reverse', 'node_id', 'fixed', 'endpoint_id', 'endpoint_fixed', 'moving'):
        equal(snapshot[name][1], snapshot[name][0], err_msg=name)


def test_rows_without_a_commit_are_fresh():
    """A row that holds a node and whose commit is all zero has not advanced; a row without nodes never is."""
    from neuron_sim.cable.core import step_cable

    restored = np.zeros((3, 1, 4, 15), np.float32)
    restored[0, 0, 1, 8] = 0.5                                      # row 0 has a commit
    node_id = np.full((3, 1, 4), -1)
    node_id[:2, 0, :2] = [0, 1]                                     # row 2 holds no node
    equal(step_cable.Cable._fresh(restored, node_id), [False, True, False])


@pytest.mark.simulator
def test_restore_of_a_state_saved_before_the_first_step(tmp_path):
    """Restoring a file saved before the first step gives the Options target back, refuses a write, and the
    next step advances like a fresh Sim's first step, even after the Sim stepped and bound other frames."""
    sim = attached('sim')
    solver = sim.solver('cable')
    initial = solver.committed()
    path = tmp_path / 'start.bin'
    sim.save(path)
    _advance(sim, 2)
    sim.restore(path)
    after = solver.committed()
    equal(after['node_id'], initial['node_id'])
    for name in MOVING:
        np.testing.assert_allclose(after[name], initial[name], rtol=1e-6, atol=1e-7, err_msg=name)
    equal(solver.bound_ids(), initial['node_id'])
    with pytest.raises(RuntimeError, match='not advanced'):
        solver.write()
    sim.step()
    fresh = attached('sim')
    fresh.step()
    stepped, first = solver.committed(), fresh.solver('cable').committed()
    for name in MOVING:
        np.testing.assert_allclose(stepped[name], first[name], rtol=1e-6, atol=1e-7, err_msg=name)


@pytest.mark.simulator
def test_restore_of_a_state_saved_between_a_write_and_a_step(tmp_path):
    """A file saved after a write holds the bound frame and no commit: after a restore the handle reports that
    frame, refuses a second write, and the next step continues as it did after the save."""
    sim = attached('sim')
    solver = sim.solver('cable')
    _advance(sim)
    bound = solver.bound_ids()
    path = tmp_path / 'bound.bin'
    sim.save(path)
    sim.step()
    expected = solver.committed()
    solver.write()
    sim.step()
    sim.restore(path)
    equal(solver.committed('node_id')['node_id'], bound)
    with pytest.raises(RuntimeError, match='not advanced'):
        solver.write()
    sim.step()
    actual = solver.committed()
    for name in ('node_id', *MOVING):
        equal(actual[name], expected[name], err_msg=name)


@pytest.mark.simulator
def test_committed_after_reset_of_an_advanced_frame():
    """A reset row of a frame that advanced and was not bound again gives the Options target, not an empty
    commit; the other rows keep their commit."""
    sim = attached('sim')
    solver = sim.solver('cable')
    initial = solver.committed()
    sim.step()
    moved = solver.read()
    sim.reset([1])
    after = solver.committed()
    equal(after['node_id'][1], initial['node_id'][1])
    for name in MOVING:
        np.testing.assert_allclose(after[name][1], initial[name][1], rtol=1e-6, atol=1e-7, err_msg=name)
        equal(after[name][[0, 2]], moved[name][[0, 2]], err_msg=name)


def test_clone_copies_the_per_row_controls_only():
    """``Sim.clone`` moves a control that has one value per environment; a control shared by every row (fewer
    axes, or an environment axis of one) is kept as it is, and the given arrays are never changed."""
    from neuron_sim.cable.core import cable_resident

    force = np.arange(3 * 1 * 4 * 3, dtype=np.float32).reshape(3, 1, 4, 3)
    mass = np.arange(3 * 1 * 4, dtype=np.float32).reshape(3, 1, 4) + 1
    pose = np.ones((1, 4, 3), np.float32)                           # no environment axis
    stiffness = np.ones((1, 1, 3), np.float32)                      # an environment axis of one
    controls = dict(external_force=force, inv_mass=mass, rest_position=pose, stiffness=stiffness, speed=0.5)
    original = {name: np.array(value, copy=True) for name, value in controls.items()}
    moved = cable_resident._copy_control_rows(controls, 3, np.array([0]), np.array([2]))
    equal(moved['external_force'][2], force[0])
    equal(moved['external_force'][:2], force[:2])
    equal(moved['inv_mass'][2], mass[0])
    equal(moved['inv_mass'][:2], mass[:2])
    assert moved['rest_position'] is pose and moved['stiffness'] is stiffness and moved['speed'] == 0.5
    for name, value in original.items():
        equal(controls[name], value, err_msg=name)


def test_resident_frames_clone_copies_controls_and_target():
    """The resident frames (trainium) copy the per-row controls and target of the source rows."""
    from neuron_sim.cable.core import cable_resident

    frames = object.__new__(cable_resident.Frames)
    force = np.arange(2 * 1 * 4 * 3, dtype=np.float32).reshape(2, 1, 4, 3)
    frames.__dict__.update(nenv=2, _controls={'external_force': force, 'speed': 0.25},
                           _target={'node_id': np.arange(8).reshape(2, 1, 4)})
    frames.cloned(np.array([1]), np.array([0]))
    equal(frames._controls['external_force'][0], force[1])
    equal(frames._controls['external_force'][1], force[1])
    assert frames._controls['speed'] == 0.25
    equal(frames._target['node_id'][0], [[4, 5, 6, 7]])
    equal(force[0], np.arange(12, dtype=np.float32).reshape(1, 4, 3))


def test_clone_keeps_whether_the_frame_advanced():
    """``Sim.clone`` replaces the host batch arrays: a frame that waited for its step before the copy still waits
    (its pending commit becomes the new array), one that had advanced still has; per-row controls and the target
    follow their rows."""
    from types import SimpleNamespace

    from neuron_sim.cable.core import step_cable

    def owner(sim, pending):
        cable = object.__new__(step_cable.Cable)
        cable.__dict__.update(_owner=sim, _frames=None, _stored={}, _pending=pending,
                              _target={'node_id': np.arange(8).reshape(2, 1, 4)},
                              _controls={'inv_mass': np.array([[[1.0]], [[2.0]]], np.float32), 'speed': 0.5})
        return cable

    for advanced in (False, True):
        old = np.zeros((2, 1, 4, 15), np.float32)
        sim = SimpleNamespace(_data=SimpleNamespace(restored=old, nenv=2))
        cable = owner(sim, np.zeros(3) if advanced else old)
        previous, sim._data = sim._data, SimpleNamespace(restored=old.copy(), nenv=2)
        cable.cloned(np.array([0]), np.array([1]), previous)
        equal(cable._target['node_id'][1], [[0, 1, 2, 3]])
        equal(cable._controls['inv_mass'][:, 0, 0], [1.0, 1.0])
        assert cable._controls['speed'] == 0.5
        if advanced:
            cable._require_advance()
        else:
            assert cable._pending is sim._data.restored
            with pytest.raises(RuntimeError, match='not advanced'):
                cable._require_advance()


@pytest.mark.simulator
def test_clone_moves_the_host_controls_and_the_last_commit():
    """Each row has its own external force (a host-held control). After a write, ``Sim.clone`` copies row 0 onto
    row 1: ``committed`` gives row 1 the last commit of row 0 until the next step, a second write is refused, and
    then row 1 steps exactly like row 0, frame after frame, because the next frames bind row 0's controls."""
    sim = attached('sim')
    solver = sim.solver('cable')
    _advance(sim)
    before = solver.committed()
    assert not np.array_equal(before['position'][1], before['position'][0])
    sim.clone([0], [1])
    after = solver.committed()
    for name, value in after.items():
        equal(value[1], before[name][0], err_msg=name)
        equal(value[[0, 2]], before[name][[0, 2]], err_msg=name)
    with pytest.raises(RuntimeError, match='not advanced'):
        solver.write()
    for _ in range(2):
        sim.step()
        snapshot = solver.committed()
        for name, value in snapshot.items():
            equal(value[1], value[0], err_msg=name)
        solver.write()
