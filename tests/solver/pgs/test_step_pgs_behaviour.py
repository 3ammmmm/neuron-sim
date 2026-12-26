"""Follow the public step through assembly, the physical PGS launch and Euler commit."""

from contextlib import nullcontext
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader, plan
from neuron_sim.solver.pgs import step_pgs
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, EXTENSION, HISTORY, STATE
from neuron_sim.solver.pgs.pgs_solve import reference as numpy_ref
from neuron_sim.types import ConstraintType
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.solver.pgs.test_pgs_solve import BALL, EQUALITY, FLOOR, MIXED, row_reference, scene

equal = np.testing.assert_array_equal
DT = .125


def _compare(actual, reference, name):
    if actual.dtype != np.float32:
        equal(actual, reference, err_msg=name)
        return 0.
    target = np.asarray(reference, np.float64)
    ratio = np.abs(actual - target) / (16 * np.finfo(np.float32).eps * (1 + np.abs(target)))
    peak = ratio.max(initial=0.)
    assert peak <= 1, (name, peak, actual, reference)
    return peak


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def batches(request, monkeypatch, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_solve import kernel as pgs_solve

    simulate = _conv.Kernel.simulate_batch
    dispatch = launcher.run_segment
    launches, solves = [], []
    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(kernel, *args):
        if kernel.segment != BINDING.segment:
            return simulate(kernel, *args)
        assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        launches.append(kernel)
        if request.param == 'nki':
            with _testing.simulator_only():
                return simulate(kernel, *args)
        folder = tmp_path_factory.mktemp('step_pgs')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        report = resources(folder)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return outputs

    def observe(model, data, segment, *, device):
        result = dispatch(model, data, segment, device=device)
        if segment == BINDING.segment:
            record = launcher.last_run()
            assert record['device'] == device
            kind = 'reference' if device == 'reference' else 'kernel'
            assert record.get('kernel_module', record['kernel']) == ops.label('pgs_solve', kind)
            solves.append((data, result))
        return result

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    monkeypatch.setattr(launcher, 'run_segment', observe)

    def advance(sim, forward=False):
        before = sim.read('qpos', 'qvel', 'time')
        history = step_pgs.read_state(sim)
        launches.clear()
        solves.clear()
        with _testing.simulator_only() if sim._device == 'sim' else nullcontext():
            if forward:
                sim.forward()
            else:
                sim.step()
        route = [step['segment'] for step in launcher.last_run()['steps']]
        index = route.index('acceleration')
        assert route[index + 1:] == ['pgs_solve', 'check_state'] + ([] if forward else ['integrate_euler'])
        (ports, result), = solves
        data = sim._data
        assert len(launches) == ((data.nenv + 127) // 128 if sim._device == 'sim' else 0)
        for name in HISTORY:
            equal(getattr(ports, name), history[name])
            equal(getattr(data, name), history[name] if forward else getattr(result, name))
        equal(ports.qvel, before['qvel'])
        for name in ('qLD', 'qLDiagInv', 'qacc_smooth', 'efc_J', 'efc_aref', 'efc_active'):
            equal(getattr(ports, name), getattr(data, name))
        reference = numpy_ref.run(sim._model.cast(data.dtype), ports)
        for name in BINDING.writes:
            _compare(getattr(result, name), getattr(reference, name), name)
        equal(data.qacc, result.qacc)
        equal(data.qfrc_constraint, result.qfrc_constraint)
        if forward:
            for name, value in before.items():
                equal(getattr(data, name), value)
        else:
            velocity = before['qvel'] + DT * result.qacc
            equal(data.qacc_warmstart, result.qacc)
            equal(data.qvel, velocity)
            equal(data.qpos, before['qpos'] + DT * velocity)
            equal(data.time, before['time'] + DT)
        return data

    def start(source, positions, speeds, **initial):
        assert BINDING is numpy_ref.BINDING is pgs_solve.BINDING is EXTENSION.binding
        assert EXTENSION.state is STATE
        for device, dtype in [('reference', np.float64), ('reference', np.float32), ('sim', np.float32)]:
            sim = Sim(source, len(positions), device, dtype)
            sim.reset(qpos=np.array(positions, dtype), qvel=np.array(speeds, dtype))
            step_pgs.enable(sim, **{name: value.astype(dtype) if value.dtype.kind == 'f' else value
                                    for name, value in initial.items()})
            assert plan.declarations(sim._model) == (EXTENSION,)
            assert sim._model.opt.iterations == source.opt.iterations
            yield sim, advance

    yield start
    launcher.set_recorder(None)


@pytest.mark.parametrize('width,mass', [(1, 2), (7, 4), (129, 2)])
def test_slider(batches, width, mass):
    source, _ = scene(BALL.replace('mass="2"', f'mass="{mass}"').replace('range=', 'solimplimit=".5 .5 .01" range='))
    lane = np.arange(width)[:, None]
    side = np.choose(lane % 3, [-1, 0, 1])
    speed = side * (1 + lane / 256)
    for sim, advance in batches(source, side * 1.125, speed):
        applied = (lane % 4).astype(sim._data.dtype)
        sim.write(qfrc_applied=applied)
        data = advance(sim)
        equal(data.qLD, mass)
        equal(data.qLDiagInv, 1 / mass)
        smooth = applied / mass - 2
        equal(data.qacc_smooth, smooth)
        equal(data.efc_active, np.hstack((side < 0, side > 0)))
        equal(data.pgs_valid, data.efc_active)
        equal(data.efc_J.sum(axis=1), -side)
        target = -side * (4 + 16 * abs(speed))
        expected = np.where(side == 0, smooth, target)
        equal(data.qacc, expected)
        equal(data.qfrc_constraint, mass * (expected - smooth))
        equal(data.pgs_impulse.sum(axis=1), abs(data.qfrc_constraint[:, 0]) * DT)


def test_coupled_mass_and_default_solver(batches):
    parent = '<body><joint type="slide" axis="0 0 1"/><geom size=".2" mass="2"/>'
    child = BALL.replace('range=', 'solimplimit=".5 .5 .01" range=')
    source, _ = scene(parent + child + '</body>', rounds=1)
    matrix = np.array([[4, 2], [2, 2]])
    for sim, advance in batches(source, [[0, -1.125]], [[0, -1]]):
        initial = sim.read('qpos', 'qvel')
        data = advance(sim)
        equal(data.qLD, [[2, 1, 2]])
        equal(data.qLDiagInv, .5)
        equal(data.qacc_smooth, [[-2, 0]])
        equal(data.efc_J[0, 0], [0, 1])
        equal(data.efc_aref[0, 0], 20)
        equal(data.qfrc_constraint, [[0, 20]])
        equal(matrix @ (data.qacc - data.qacc_smooth)[0], data.qfrc_constraint[0])
        plain = Sim(source, device=sim._device, dtype=data.dtype)
        plain.reset(**initial)
        plain.step()
        route = [step['segment'] for step in launcher.last_run()['steps']]
        assert 'newton_islands' in route and 'pgs_solve' not in route
        assert not np.array_equal(plain.read('qacc')['qacc'], data.qacc)


@pytest.mark.parametrize('rounds,warm', [(1, True), (1, False), (3, True)])
def test_mixed_two_steps(batches, rounds, warm):
    bodies = MIXED.replace('<geom ', '<geom contype="0" conaffinity="0" ')
    source, _ = scene(bodies, EQUALITY, rounds, warm)
    for sim, advance in batches(source, [[-1.125, -1.25]], [[0, -1]]):
        previous = np.zeros(4)
        for frame in range(2):
            state = mujoco.MjData(source)
            state.qpos[:] = sim._data.qpos[0]
            state.qvel[:] = sim._data.qvel[0]
            mujoco.mj_forward(source, state)
            data = advance(sim)
            equal(data.efc_active[0], [True, True, True, False])
            equal(data.efc_J[0, :3], state.efc_J.reshape(3, 2))
            equal(data.efc_aref[0, :3], state.efc_aref)
            equal(data.qacc_smooth[0], state.qacc_smooth)
            equal(data.qLDiagInv, .5)
            entry = data.replace(qvel=state.qvel[None].astype(data.dtype))
            seed = previous if warm else np.zeros(4)
            impulse, velocity = row_reference(entry, DT, rounds, seed)
            equal(data.pgs_impulse[0], impulse)
            equal(data.pgs_valid, data.efc_active)
            equal(data.pgs_timestep, DT)
            equal(data.qfrc_constraint[0], entry.efc_J[0].T @ impulse / DT)
            equal(data.qacc[0], (velocity - state.qvel) / DT)
            equal(data.qvel[0], velocity)
            if not frame:
                assert not np.array_equal(impulse, row_reference(entry, DT, rounds + 1, seed)[0])
            elif rounds == 1:
                equal(data.qacc[0, 1], 13 if warm else 5)
            previous = impulse


@pytest.mark.parametrize('warm', [True, False])
def test_zero_round_identity_and_expiry(batches, warm):
    source, _ = scene(BALL, rounds=0, warm=warm)
    initial = dict(pgs_type=np.full((1, 2), 3, np.int32), pgs_id=np.zeros((1, 2), np.int32),
                   pgs_direction=np.array([[-1, 1]], np.int32), pgs_valid=np.ones((1, 2), bool),
                   pgs_impulse=np.array([[9., .25]]), pgs_timestep=np.array([DT / 2]))
    for sim, advance in batches(source, [[-1.125]], [[0]], **initial):
        for forward in (True, False):
            data = advance(sim, forward)
            equal(data.qfrc_constraint, 4 if warm else 0)
            equal(data.qacc, 0 if warm else -2)
        equal(data.pgs_direction, [[1, 0]])
        equal(data.pgs_impulse, [[.5 if warm else 0, 0]])
        for position, valid in [(1.125, [False, True]), (0., [False, False]), (-1.125, [True, False])]:
            sim.write(qpos=np.array([[position]], data.dtype))
            data = advance(sim)
            equal(data.pgs_valid[0], valid)
            equal(data.pgs_impulse, 0)
            equal(data.qfrc_constraint, 0)


def _contact_step(source, sim, advance):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    states, contacts = [], []
    for env in range(sim._data.nenv):
        state = mujoco.MjData(source)
        state.qpos[:] = sim._data.qpos[env]
        state.qvel[:] = sim._data.qvel[env]
        state.time = sim._data.time[env]
        mujoco.mj_forward(source, state)
        states.append(state)
        contacts.append(mjref.contacts(source, state))
    data = advance(sim)
    replay = None
    if data.dtype == np.float32:
        replay = [metrics.replay32_source(source, data.geom_xpos[env], data.geom_xmat[env], contact)
                  for env, contact in enumerate(contacts)]
    match = metrics.match_contacts(source, contacts, loader.get_data(sim._model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), data.dtype.name, data.dtype, params=True,
                                   pointwise=True, replay=replay)
    for check in match.results:
        assert check.ok, check.line()
    equal(data.pgs_contact_valid, True)
    equal(data.pgs_contact_id, data.contact_cand)
    equal(data.pgs_contact_frame, data.contact_frame)
    return data, states


def test_contact_candidate_not_slot(batches):
    source, _ = scene(FLOOR + BALL, rounds=0)
    frame = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    initial = dict(pgs_contact_id=np.array([[0], [1]], np.int32), pgs_contact_valid=np.ones((2, 1), bool),
                   pgs_contact_frame=np.tile(frame, (2, 1, 1, 1)),
                   pgs_contact_impulse=np.tile([.5, 0, 0, 0, 0, 0], (2, 1, 1)))
    for sim, advance in batches(source, [[.125], [.125]], [[0], [0]], **initial):
        data, _ = _contact_step(source, sim, advance)
        equal(data.contact_cand, 0)
        equal(data.pgs_contact_impulse[:, 0, 0], [.5, 0])
        equal(data.qfrc_constraint, [[4], [0]])
        equal(data.qacc, [[0], [-2]])


def test_contact_and_friction(batches):
    source, _ = scene(FLOOR + BALL.replace('range=', 'frictionloss="2" solimpfriction=".5 .5 .01" range='))
    for sim, advance in batches(source, [[.123456789]], [[-1]]):
        for _ in range(2):
            data, (state,) = _contact_step(source, sim, advance)
            normal = -2 * (state.qvel[0] + DT * state.qacc_smooth[0])
            equal(data.pgs_contact_impulse[0, 0], [normal, 0, 0, 0, 0, 0])
            friction = np.clip(2 * DT * (state.efc_aref[0] - state.qacc_smooth[0]), -.25, .25)
            equal(data.pgs_impulse[0], [friction, 0, 0])
            equal(data.qfrc_constraint, (normal + friction) / DT)
            equal(data.qacc, state.qacc_smooth[0] + (normal + friction) / (2 * DT))


def test_unconstrained_and_default(batches):
    source, _ = scene(BALL.replace('range="-1 1"', ''))
    base = loader.put_model(source)
    configured = step_pgs.with_pgs(base)
    assert not plan.declarations(base) and plan.declarations(configured) == (EXTENSION,)
    assert [step.name for step in plan.build_plan(configured).steps if step.kind == 'extension'] == ['pgs_solve']
    assert not any(step.kind == 'extension' for step in plan.build_plan(base).steps)
    for sim, advance in batches(source, [[0]], [[1]]):
        data = advance(sim)
        equal(data.qacc, -2)
        equal(data.qfrc_constraint, 0)
        assert not data.pgs_valid.size and not data.pgs_contact_valid.size
        plain = Sim(source, device=sim._device, dtype=data.dtype)
        plain.write(qvel=np.ones_like(data.qvel))
        plain.step()
        assert not hasattr(plain._data, 'pgs_timestep')
        equal(plain.read('qpos')['qpos'], data.qpos)


def test_tendon_limit_matches_joint_limit():
    """A limited fixed tendon on one slider, outside its range, pushes back like the same limit on the joint."""
    free = '<body><joint name="slide" type="slide" axis="0 0 1"/><geom size=".25" mass="2"/></body>'
    tendon = '<tendon><fixed limited="true" range="-1 1"><joint joint="slide" coef="1"/></fixed></tendon>'
    forces = []
    for bodies, extra, kind in ((free, tendon, ConstraintType.LIMIT_TENDON), (BALL, '', ConstraintType.LIMIT_JOINT)):
        source, _ = scene(bodies, extra)
        sim = Sim(source, 1, 'reference', np.float64, options=(Options(method='pgs'),))
        sim.reset(qpos=np.array([[-1.125]]), qvel=np.array([[-1.]]))
        sim.step()
        history = sim.solver('solver').read('pgs_valid', 'pgs_type', 'pgs_direction', 'pgs_impulse')
        live = history['pgs_valid'][0]
        equal(history['pgs_type'][0, live], [kind])
        equal(history['pgs_direction'][0, live], [1])
        assert history['pgs_impulse'][0, live][0] > 0
        forces.append(sim.read('qfrc_constraint')['qfrc_constraint'])
    assert forces[0][0, 0] > 0
    np.testing.assert_allclose(forces[0], forces[1], rtol=1e-9, atol=1e-9)
