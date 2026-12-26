"""Independent row-space scans and Cartesian impulse checks for the solve extension, then the kernel against the reference.

The kernel cases exercise the bound Data entry with both NKI and compiled trn2 execution.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader, step_extension
from neuron_sim.sim import Sim
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, EXTENSION, HISTORY
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.solver.pgs.pgs_solve import reference as pgs_solve
from neuron_sim.primitives.support import reference as _support
from neuron_sim.solver.pgs.pgs_solve import reference as numpy_ref
from tests.support.chip_probe import resources

equal = np.testing.assert_array_equal
FLOOR = '<geom type="plane" size="4 4 1"/>'
BALL = '''<body><joint type="slide" axis="0 0 1" range="-1 1"/>
          <geom size=".25" mass="2"/></body>'''
MIXED = '''<body><joint name="left" type="slide" axis="0 0 1" range="-1 1" frictionloss="2"
              solimplimit=".5 .5 .01" solimpfriction=".5 .5 .01"/><geom size=".25" mass="2"/></body>
           <body pos="2 0 0"><joint name="right" type="slide" axis="0 0 1"/>
              <geom size=".25" mass="2"/></body>'''
EQUALITY = '<equality><joint joint1="left" joint2="right" solimp=".5 .5 .01"/></equality>'


def scene(bodies, extra='', rounds=2, warm=True, dt=.125, cone='pyramidal'):
    flag = 'enable' if warm else 'disable'
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option gravity="0 0 -2" timestep="{dt}" iterations="{rounds}" cone="{cone}">
          <flag warmstart="{flag}"/></option>
        <worldbody>{bodies}</worldbody>{extra}</mujoco>''')
    return source, step_extension.with_extensions(loader.put_model(source), EXTENSION)


def assemble(models, positions, speeds, dtype=np.float32, previous=None):
    source, model = models
    snapshots = []
    for position, speed in zip(np.atleast_2d(positions), np.atleast_2d(speeds), strict=True):
        snapshot = mujoco.MjData(source)
        snapshot.qpos[:] = position
        snapshot.qvel[:] = speed
        mujoco.mj_forward(source, snapshot)
        snapshots.append(snapshot)
    data = loader.put_data(source, snapshots, model, dtype)
    data = contact_assemble.run(model, data)
    data = constraint_assemble.run(model, data.replace(efc_active=np.zeros_like(data.efc_active),
                                                       efc_J=np.zeros_like(data.efc_J)))
    initial = {} if previous is None else {name: getattr(previous, name) for name in HISTORY}
    return launcher.bind_batch(model, data, **initial)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('cone,dt', [('pyramidal', .125), ('elliptic', .0625)])
def test_slider_two_steps(dtype, cone, dt):
    models = scene(FLOOR + BALL, cone=cone, dt=dt)
    model = models[1]
    data = assemble(models, [.125], [-1], dtype)
    assert pgs_solve.BINDING is BINDING is EXTENSION.binding
    assert set(BINDING.writes) == {'qacc', 'qfrc_constraint', 'efc_force', *HISTORY}
    forward = launcher.run_plan(model, data, device='reference', nstep=0)
    equal(forward.qacc, 1 / dt)
    equal(forward.pgs_contact_valid, False)
    for speed in (-1, 0):
        result = launcher.run_plan(model, data, device='reference')
        impulse = -2 * (speed - 2 * dt)
        assert type(result) is type(data)
        equal(result.pgs_contact_valid, True)
        equal(result.pgs_contact_impulse[0, 0], [impulse, 0, 0, 0, 0, 0])
        equal(result.qfrc_constraint, impulse / dt)
        equal(result.qacc, -speed / dt)
        equal(2 * (result.qacc - result.qacc_smooth), result.qfrc_constraint)
        equal(result.qvel, 0)
        equal(data.qvel, speed)
        data = result


def test_public_step_from_reset():
    source, _ = scene(FLOOR + BALL)
    sim = Sim(source)
    sim.reset(qpos=np.array([[.125]], np.float32), qvel=np.array([[-1]], np.float32))
    step_extension.enable(sim, EXTENSION)
    sim.step(2)
    equal(sim.read('qfrc_constraint')['qfrc_constraint'], 4)
    equal(step_extension.read_state(sim)['pgs_contact_impulse'][0, 0], [.5, 0, 0, 0, 0, 0])


def row_reference(data, dt, rounds, old):
    jac = data.efc_J[0, :4].astype(np.float64)
    active = data.efc_active[0, :4]
    matrix = jac @ jac.T / 2
    free = data.qvel[0].astype(np.float64) + dt * data.qacc_smooth[0]
    target = jac @ data.qvel[0] + dt * data.efc_aref[0, :4]
    impulse = np.where(active, old, 0.)
    for _ in range(rounds):
        for row in np.flatnonzero(active):
            residual = target[row] - jac[row] @ free - matrix[row] @ impulse
            impulse[row] += residual / matrix[row, row]
            if row == 1:
                impulse[row] = np.clip(impulse[row], -2 * dt, 2 * dt)
            elif row >= 2:
                impulse[row] = max(0, impulse[row])
    return impulse, free + jac.T @ impulse / 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('warm', [False, True])
@pytest.mark.parametrize('rounds', [1, 3])
def test_fixed_mixed_frames(dtype, warm, rounds):
    models = scene(MIXED, EQUALITY, rounds, warm)
    previous = None
    old = np.zeros(4)
    for position, speed in [([-1.125, -1.25], [-1, -1]), ([-1.25, -1.375], [-.5, -.5]),
                            ([1.125, 1.25], [1, 1])]:
        data = assemble(models, position, speed, dtype, previous)
        expected, velocity = row_reference(data, .125, rounds, old if warm else np.zeros(4))
        if previous is not None and position[0] < 0:
            other, _ = row_reference(data, .125, rounds, np.zeros(4) if warm else old)
            assert np.any(other != expected)
        result = pgs_solve.run(models[1], data)
        equal(result.pgs_valid, data.efc_active[:, :4])
        equal(result.pgs_direction[0], [0, 0, int(position[0] < 0), -int(position[0] > 0)])
        equal(result.pgs_impulse[0], expected)
        equal(result.qacc[0], (velocity - speed) / .125)
        equal(result.qfrc_constraint[0], data.efc_J[0, :4].T @ expected / .125)
        equal(2 * (result.qacc - data.qacc_smooth), result.qfrc_constraint)
        equal(data.pgs_impulse[0], old)
        previous, old = result, expected


@pytest.mark.parametrize('warm', [False, True])
def test_seed_identity_and_dt(warm):
    models = scene(MIXED, EQUALITY, rounds=0, warm=warm)
    data = assemble(models, [-1.125, 0], [0, 0])
    data = data.replace(pgs_valid=np.array([[True, True, True, False]]),
                        pgs_type=data.efc_type[:, [1, 0, 2, 3]], pgs_id=data.efc_id[:, :4],
                        pgs_direction=np.array([[0, 0, -1, 0]], np.int32),
                        pgs_impulse=np.array([[2, 1, 3, 0]], np.float32), pgs_timestep=np.array([.0625], np.float32))
    result = pgs_solve.run(models[1], data)
    equal(result.pgs_impulse[0], [2, .25, 0, 0] if warm else [0] * 4)
    equal(result.qfrc_constraint[0], [18, -16] if warm else [0, 0])
    equal(result.pgs_timestep, .125)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_active_set_and_empty_exit(nenv):
    models = scene(FLOOR + BALL)
    speed = -(np.arange(nenv)[:, None] + 1.)
    data = assemble(models, np.full_like(speed, .125), speed)
    first = pgs_solve.run(models[1], data)
    equal(first.qacc, -speed / .125)
    height = np.where(np.arange(nenv)[:, None] % 2, .125, .5)
    second = pgs_solve.run(models[1], assemble(models, height, speed, previous=first))
    equal(second.pgs_contact_valid, height < .25)
    equal(second.qacc, np.where(height < .25, -speed / .125, -2))
    empty = pgs_solve.run(models[1], second.replace(efc_active=np.zeros_like(data.efc_active)))
    equal(empty.qacc, data.qacc_smooth)
    equal(empty.qfrc_constraint, 0)
    equal(empty.pgs_contact_impulse, 0)
    equal(empty.pgs_contact_valid, False)


def test_no_rows():
    models = scene(BALL.replace('range="-1 1"', ''))
    data = assemble(models, [0], [1])
    result = pgs_solve.run(models[1], data)
    assert not result.pgs_valid.size and not result.pgs_contact_valid.size
    equal(result.qacc, -2)
    equal(result.qfrc_constraint, 0)


def test_lost_response_drops_history():
    models = scene(BALL)
    data = assemble(models, [-1.125], [-1])
    first = pgs_solve.run(models[1], data)
    assert first.pgs_impulse[0, 0] > 0
    result = pgs_solve.run(models[1], first.replace(qLDiagInv=np.zeros_like(first.qLDiagInv)))
    equal(result.pgs_valid, False)
    equal(result.pgs_impulse, 0)
    equal(result.qfrc_constraint, 0)
    equal(result.qacc, data.qacc_smooth)


def test_both_scans_use_free_velocity():
    models = scene(FLOOR + BALL.replace('range=', 'frictionloss="2" range='))
    data = assemble(models, [.125], [-1])
    result = pgs_solve.run(models[1], data)
    equal(result.pgs_impulse[0], [.25, 0, 0])
    equal(result.pgs_contact_impulse[0, 0], [2.5, 0, 0, 0, 0, 0])
    equal(result.qfrc_constraint, 22)
    equal(result.qacc, 9)


def test_current_coupled_factors():
    models = scene('''<body><joint type="slide" axis="0 0 1" frictionloss="32"/><geom size=".25" mass="2"/>
                    <body pos="0 0 1"><joint type="slide" axis="0 0 1"/><geom size=".25" mass="2"/></body></body>''')
    data = assemble(models, [[0, 0]] * 2, [[0, 0]] * 2)
    equal(data.qLD[0], [2, 1, 2])
    factors = data.qLD.copy()
    factors[1, 0] = 4
    data = data.replace(qLD=factors, qLDiagInv=np.array([[.5, .5], [.25, .5]], np.float32))
    result = pgs_solve.run(models[1], data)
    equal(result.pgs_impulse[:, 0], [.5, 1])
    equal(result.qacc, [[0, -2], [0, -2]])
    for env, mass in enumerate(([[4, 2], [2, 2]], [[6, 2], [2, 2]])):
        equal(mass @ (result.qacc[env] - data.qacc_smooth[env]), result.qfrc_constraint[env])


@pytest.mark.parametrize('warm', [False, True])
def test_contact_candidate_replaces_slot(warm):
    models = scene(FLOOR + BALL + BALL.replace('<body>', '<body pos="2 0 0">'),
                   '<custom><numeric name="max_contact_points" data="1"/></custom>', rounds=0, warm=warm)
    data = assemble(models, [.125, .5], [0, 0])
    data = data.replace(pgs_contact_valid=np.ones_like(data.pgs_contact_valid),
                        pgs_contact_id=data.contact_cand, pgs_contact_frame=data.contact_frame,
                        pgs_contact_impulse=np.array([[[3, 0, 0, 0, 0, 0]]], np.float32))
    first = pgs_solve.run(models[1], data)
    equal(first.qfrc_constraint[0], [24 if warm else 0, 0])
    changed = assemble(models, [.5, .125], [0, 0], previous=first)
    assert changed.contact_cand.item() != data.contact_cand.item()
    second = pgs_solve.run(models[1], changed)
    equal(second.pgs_contact_id, changed.contact_cand)
    equal(second.pgs_contact_valid, True)
    equal(second.pgs_contact_impulse, 0)
    equal(second.qfrc_constraint, 0)


def test_world_point_and_torque_projection():
    models = scene(FLOOR + '''<body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
                   <geom size=".25" condim="6" friction="1 1 1"/></body>''', rounds=0, cone='elliptic')
    data = assemble(models, [0, 0, .125, 1, 0, 0, 0], np.zeros(6))
    point = np.array([1., 0., 2.])
    torque = np.array([.25, .5, 1.])
    seed = np.concatenate((point, torque)).astype(np.float32)[None, None]
    data = data.replace(pgs_contact_valid=np.ones_like(data.pgs_contact_valid),
                        pgs_contact_id=data.contact_cand, pgs_contact_frame=np.eye(3, dtype=np.float32)[None, None],
                        pgs_contact_impulse=seed)
    result = pgs_solve.run(models[1], data)
    moment = torque + np.cross([0, 0, -.1875], point)
    force = np.concatenate((point, moment)) / .125
    equal(result.qfrc_constraint[0], force)
    equal(result.qacc[0], data.qacc_smooth[0] + force / [2, 2, 2, 1, 1, 1])


def test_reject_bad_inputs():
    models = scene(BALL)
    model = models[1]
    data = assemble(models, [-1.125], [0])
    with pytest.raises(ValueError, match='timestep'):
        pgs_solve.run(replace(model, opt=replace(model.opt, timestep=0)), data)
    with pytest.raises(ValueError, match='history timestep'):
        pgs_solve.run(model, data.replace(pgs_valid=data.efc_active))
    with pytest.raises(ValueError, match='row source'):
        pgs_solve.run(model, data.replace(efc_id=data.efc_id + 1))


kernel_equal = np.testing.assert_array_equal
EPS = 16 * np.finfo(np.float32).eps


def _compare(actual, expected):
    worst = 0.
    for name in BINDING.writes:
        value, reference = getattr(actual, name), getattr(expected, name)
        assert value.dtype == reference.dtype and value.shape == reference.shape, name
        if value.dtype != np.float32 or name in ('pgs_contact_frame', 'pgs_timestep'):
            kernel_equal(value, reference, err_msg=name)
        else:
            reference = reference.astype(np.float64)
            ratio = np.abs(value - reference) / (EPS * (1 + np.abs(reference)))
            peak = ratio.max(initial=0.)
            assert peak <= 1, (name, peak)
            worst = max(worst, peak)
    return float(worst)


def _mass(matrix, actual, expected):
    from tests.support.mujoco_reference import metrics

    response = actual.qacc - actual.qacc_smooth
    force = actual.qfrc_constraint
    error = metrics.backward_error(matrix, response, force)
    floor, tol = metrics.Tolerances.load().lookup('solve_m', 'solve_m_residual', 'kernel')
    result = metrics.check_array('solve_m_residual', error, np.zeros_like(error), floor, tol, np.float64)
    assert result.ok, result.line()
    matrix = matrix.astype(np.float64)
    cond = np.linalg.cond(matrix, np.inf)[:, None]
    target = expected.qacc.astype(np.float64) - expected.qacc_smooth
    forward = np.max(abs(response - target) / (EPS * cond * (abs(target) + 1)))
    terms = matrix * response[:, None, :]
    backward = np.max(abs(terms.sum(axis=2) - force) / (EPS * (abs(terms).sum(axis=2) + abs(force) + 1)))
    assert forward <= 1 and backward <= 1


@pytest.fixture(params=('nki', pytest.param('trn2', marks=pytest.mark.compiled)))
def execute(request, monkeypatch, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_solve import kernel as pgs_solve

    compiled = []
    if request.param == 'trn2':
        from nki import _config

        from tests.support.compiled import namespace

        compiler = namespace()['compile_trn2']

        def launch(kernel, *args):
            assert kernel.segment == BINDING.segment
            folder = tmp_path_factory.mktemp('pgs_solve')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
            compiled.append(neff)
            return outputs

        monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)

    def run(models, data, matrix=None):
        model = models[1]
        assert pgs_solve.BINDING is BINDING is numpy_ref.BINDING
        expected = numpy_ref.run(model, data)
        before = {name: getattr(data, name).copy() for name in (*BINDING.reads, 'efc_force')}
        written = (*HISTORY, 'efc_force')
        if request.param == 'nki':
            with _testing.simulator_only():
                actual = launcher.run_segment(model, data, BINDING.segment, device='sim')
        else:
            start = len(compiled)
            actual = launcher.run_segment(model, data, BINDING.segment, device='sim')
            assert len(compiled) - start == (data.nenv + 127) // 128
        record = launcher.last_run()
        assert record['kernel_module'] == ops.label('pgs_solve', 'kernel') and record['instructions']['Vector'] > 0
        assert 0 < record['sbuf_peak'] <= _conv.CAPACITY
        assert type(actual) is type(data)
        for name, original in before.items():
            kernel_equal(getattr(data, name), original)
            if name not in written:
                kernel_equal(getattr(actual, name), original)
        _compare(actual, expected)
        if model.nv:
            _mass(_support.full_m(model, data) if matrix is None else matrix, actual, expected)
        return actual

    return run


@pytest.mark.simulator
@pytest.mark.parametrize('width', (1, 7, 129))
def test_slider(execute, width):
    models = scene(BALL)
    lanes = np.arange(width)[:, None]
    position = np.where(lanes % 3 == 1, 0., np.where(lanes % 3 == 2, 1.125, -1.125))
    data = assemble(models, position, (1 + lanes / 256) * np.sign(position))
    actual = execute(models, data)
    kernel_equal(actual.pgs_valid, data.efc_active)
    kernel_equal(actual.pgs_direction.sum(axis=1), -np.sign(position[:, 0]))
    assert actual.pgs_impulse[0, 0] > 0
    if width > 128:
        assert actual.qacc[128] != actual.qacc[0]


@pytest.mark.simulator
@pytest.mark.parametrize('rounds', (1, 3))
def test_fixed_rounds(execute, rounds):
    models = scene(MIXED, EQUALITY, rounds=rounds)
    previous = None
    old = np.zeros(4)
    for position, speed in (([-1.125, -1.25], [-1, -1]), ([-1.25, -1.375], [-.5, -.5])):
        data = assemble(models, position, speed, previous=previous)
        expected, velocity = row_reference(data, .125, rounds, old)
        result = execute(models, data)
        kernel_equal(result.pgs_impulse[0], expected)
        kernel_equal(result.qacc[0], (velocity - speed) / .125)
        if previous is not None:
            with pytest.raises(AssertionError):
                _compare(result.replace(pgs_impulse=previous.pgs_impulse), result)
        previous, old = result, expected


@pytest.mark.simulator
@pytest.mark.parametrize('warm', (True, False))
def test_reordered_seed(execute, warm):
    models = scene(MIXED, EQUALITY, rounds=0, warm=warm)
    data = assemble(models, [-1.125, 0], [0, 0])
    data = data.replace(pgs_valid=np.array([[True, True, True, False]]),
                        pgs_type=data.efc_type[:, [1, 0, 2, 3]], pgs_id=data.efc_id[:, :4],
                        pgs_direction=np.array([[0, 0, -1, 0]], np.int32),
                        pgs_impulse=np.array([[2, 1, 3, 0]], np.float32), pgs_timestep=np.array([.0625], np.float32))
    result = execute(models, data)
    kernel_equal(result.pgs_impulse[0], [2, .25, 0, 0] if warm else [0] * 4)
    kernel_equal(result.qfrc_constraint[0], [18, -16] if warm else [0, 0])
    kernel_equal(result.pgs_valid, data.efc_active[:, :4])


@pytest.mark.simulator
def test_no_constraints(execute):
    models = scene(BALL.replace('range="-1 1"', ''))
    data = assemble(models, [0], [1])
    result = execute(models, data)
    kernel_equal(result.qacc, data.qacc_smooth)
    kernel_equal(result.qfrc_constraint, 0)
    assert not result.pgs_valid.size and not result.pgs_contact_valid.size


@pytest.mark.simulator
def test_fixed_weld(execute):
    models = scene('<body name="fixed"><geom size=".1"/></body>', '<equality><weld body1="fixed"/></equality>')
    data = assemble(models, [], [])
    assert data.efc_active.all() and data.efc_active.size == 6
    result = execute(models, data)
    kernel_equal(result.pgs_valid, False)
    kernel_equal(result.pgs_impulse, 0)
    assert not result.qacc.size and not result.qfrc_constraint.size


@pytest.mark.simulator
def test_lost_response(execute):
    models = scene(BALL)
    data = assemble(models, [-1.125], [-1])
    first = execute(models, data)
    result = execute(models, first.replace(qLDiagInv=np.zeros_like(data.qLDiagInv)))
    kernel_equal(result.pgs_valid, False)
    kernel_equal(result.pgs_impulse, 0)
    kernel_equal(result.qacc, data.qacc_smooth)


@pytest.mark.simulator
def test_both_exits(execute):
    models = scene(FLOOR + BALL.replace('range=', 'frictionloss="2" range='))
    data = assemble(models, [.125], [-1])
    result = execute(models, data)
    kernel_equal(result.pgs_impulse[0], [.25, 0, 0])
    kernel_equal(result.pgs_contact_impulse[0, 0], [2.5, 0, 0, 0, 0, 0])
    kernel_equal(result.qfrc_constraint, 22)
    kernel_equal(result.qacc, 9)
    for wrong in (result.qfrc_constraint * .125, result.qfrc_constraint - 2, -result.qfrc_constraint):
        with pytest.raises(AssertionError):
            _compare(result.replace(qfrc_constraint=wrong), result)
    with pytest.raises(AssertionError, match='solve_m_residual'):
        _mass(_support.full_m(models[1], data), result.replace(qacc=result.qacc + 1), result)


@pytest.mark.simulator
def test_active_rows(execute):
    models = scene(FLOOR + BALL, cone='elliptic')
    previous = None
    for heights in ([.125, .5, .5], [.5, .125, .125], [.5, .5, .5]):
        data = assemble(models, np.array(heights)[:, None], -np.ones((3, 1)), previous=previous)
        previous = execute(models, data)
        kernel_equal(previous.pgs_contact_valid[:, 0], np.array(heights) < .25)
    kernel_equal(previous.qfrc_constraint, 0)
    kernel_equal(previous.pgs_contact_impulse, 0)


@pytest.mark.simulator
def test_coupled_factors(execute):
    models = scene('''<body><joint type="slide" axis="0 0 1" frictionloss="32"/><geom size=".25" mass="2"/>
                    <body pos="0 0 1"><joint type="slide" axis="0 0 1"/><geom size=".25" mass="2"/></body></body>''')
    data = assemble(models, [[0, 0]] * 2, [[0, 0]] * 2)
    factors = data.qLD.copy()
    factors[1, 0] = 4
    data = data.replace(qLD=factors, qLDiagInv=np.array([[.5, .5], [.25, .5]], np.float32))
    result = execute(models, data, np.array([[[4, 2], [2, 2]], [[6, 2], [2, 2]]], np.float32))
    kernel_equal(result.pgs_impulse[:, 0], [.5, 1])
    kernel_equal(result.qacc, [[0, -2], [0, -2]])


@pytest.mark.simulator
def test_candidate_change(execute):
    models = scene(FLOOR + BALL + BALL.replace('<body>', '<body pos="2 0 0">'),
                   '<custom><numeric name="max_contact_points" data="1"/></custom>', rounds=0)
    data = assemble(models, [.125, .5], [0, 0])
    data = data.replace(pgs_contact_valid=np.ones_like(data.pgs_contact_valid),
                        pgs_contact_id=data.contact_cand, pgs_contact_frame=data.contact_frame,
                        pgs_contact_impulse=np.array([[[3, 0, 0, 0, 0, 0]]], np.float32))
    first = execute(models, data)
    kernel_equal(first.qfrc_constraint[0], [24, 0])
    changed = assemble(models, [.5, .125], [0, 0], previous=first)
    assert changed.contact_cand.item() != data.contact_cand.item()
    second = execute(models, changed)
    kernel_equal(second.pgs_contact_id, changed.contact_cand)
    kernel_equal(second.pgs_contact_valid, True)
    kernel_equal(second.pgs_contact_impulse, 0)


@pytest.mark.simulator
def test_swapped_contacts(execute):
    models = scene(FLOOR + BALL + BALL.replace('<body>', '<body pos="2 0 0">'),
                   '<custom><numeric name="max_contact_points" data="2"/></custom>', rounds=0)
    data = assemble(models, [.125, .125], [0, 0])
    assert len(set(data.contact_cand[0])) == 2
    seed = np.zeros_like(data.pgs_contact_impulse)
    seed[0, :, 0] = [1, 3]
    data = data.replace(pgs_contact_valid=np.ones_like(data.pgs_contact_valid),
                        pgs_contact_id=data.contact_cand[:, ::-1], pgs_contact_frame=data.contact_frame[:, ::-1],
                        pgs_contact_impulse=seed)
    result = execute(models, data)
    kernel_equal(result.pgs_contact_impulse[0, :, 0], [3, 1])
    kernel_equal(result.pgs_contact_id, data.contact_cand)


@pytest.mark.simulator
def test_world_moment(execute):
    models = scene(FLOOR + '''<body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
                   <geom size=".25" condim="6" friction="1 1 1"/></body>''', rounds=0, cone='elliptic')
    data = assemble(models, [0, 0, .125, 1, 0, 0, 0], np.zeros(6))
    seed = np.array([[[1, 0, 2, .25, .5, 1]]], np.float32)
    data = data.replace(pgs_contact_valid=np.ones_like(data.pgs_contact_valid),
                        pgs_contact_id=data.contact_cand, pgs_contact_frame=np.eye(3, dtype=np.float32)[None, None],
                        pgs_contact_impulse=seed)
    result = execute(models, data)
    kernel_equal(result.qfrc_constraint[0], [8, 0, 16, 2, 2.5, 8])


RECORDED = '''<mujoco><option timestep=".002"/>
  <worldbody><geom type="plane" size="4 4 .1"/>
    <body pos="0 0 .1" euler="10 20 30"><freejoint/><geom type="box" size=".1 .1 .1" mass="2"/></body>
  </worldbody></mujoco>'''


def test_diverged_record_environment_stays_in_its_row():
    """With per-environment body records, an environment whose record inertia went NaN stays in its own row
    (NaN inverse inertia, as on the device); the other environment steps as in a clean batch."""
    import neuron_sim as ns
    from neuron_sim.solver.core.iterative_step_state import IterativeStepState
    from neuron_sim.runtime.layout_constraint import make_constraint_layout
    from neuron_sim.solver.solver import Options

    sim = Sim(RECORDED, 2, 'cpu', np.float64,
              options=(Options(method='pgs'), ns.rigid.Options(body_override=True)))
    sim.forward()
    model = sim._model.cast(sim._data.dtype)
    # the stored contact-slot keys are 0 (docs/topics/constraints.md); the step entry hands the solve the
    # model's layout keys, and so does this direct call
    layout = make_constraint_layout(model)
    data = sim._data.replace(**{name: np.broadcast_to(getattr(layout, name), getattr(sim._data, name).shape).copy()
                                for name in ('efc_type', 'efc_id')})
    assert data.efc_active.any()
    clean = pgs_solve.run(model, data)
    cinert = data.cinert.copy()
    cinert[0] = np.nan
    poisoned = data.replace(cinert=cinert)
    result = pgs_solve.run(model, poisoned)
    for name in BINDING.writes:
        equal(getattr(result, name)[1], getattr(clean, name)[1], err_msg=name)
    world = IterativeStepState(model, poisoned)._bodies()[2]
    assert np.isnan(world[0, 1]).all()
    equal(world[1], IterativeStepState(model, data)._bodies()[2][1])
