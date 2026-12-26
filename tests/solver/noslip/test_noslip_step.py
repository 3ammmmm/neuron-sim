from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.integrators.integrate_euler import reference as integrate_euler
from neuron_sim.runtime import loader
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.solver.noslip.noslip_step import reference as numpy_ref
from neuron_sim.solver.noslip.noslip_step import static as declaration
from neuron_sim.solver.noslip.noslip_step.static import BINDING
from tests.chip.contact.test_broadphase import segment_resources
from tests.solver.sleep.test_newton_islands_reference import _slots
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.cases import noslip_step_reference as reference
from tests.support.mujoco_reference import metrics, mjref

FIELDS = ('efc_force', 'qfrc_constraint', 'qacc')


def _models(dtype, cone='elliptic', dim=3, loss=0):
    mjm = mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option cone="{cone}" jacobian="dense"><flag island="disable"/></option>
      <default><geom condim="{dim}" friction="0.75 0.06 0.02"/></default>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .099">
          <joint type="free" frictionloss="{loss}"/>
          <geom type="sphere" size=".1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>""")
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    return mjm, replace(loader.put_model(mjm), dtype=dtype)


def _enable(model, iterations, tolerance=1e-6):
    return replace(model, opt=replace(model.opt, noslip_iterations=iterations, noslip_tolerance=tolerance))


def _reference_compare(mjm, model, sources, iterations):
    dtype = model.dtype
    if dtype == np.float32:
        for source in sources:
            mjref.round_data_f32(source)
    base = testing.staged(mjm, sources, *declaration.STAGES)
    data = loader.put_data(mjm, base, model, dtype)
    before = {name: getattr(data, name).copy() for name in declaration.BINDING.reads}
    result = noslip_step.run(_enable(model, iterations), data)
    mjm.opt.noslip_iterations = iterations
    reference = testing.staged(mjm, sources, 'mj_forward')
    mjm.opt.noslip_iterations = 0
    expected = loader.put_data(mjm, reference, model)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(data, name), value)
        if name not in declaration.BINDING.writes:
            assert getattr(result, name) is getattr(data, name)
    testing.assert_fields({name: getattr(result, name) for name in FIELDS},
                          {name: getattr(expected, name) for name in FIELDS}, 'solve_newton@validation', dtype=dtype)
    if dtype == np.float32:
        for name in FIELDS:
            want = getattr(expected, name)
            error = np.abs(getattr(result, name) - want)
            assert np.all(error <= 16 * np.finfo(dtype).eps * iterations * (1 + np.abs(want))), name
    assert np.all((result.solver_niter >= data.solver_niter) &
                  (result.solver_niter <= data.solver_niter + iterations))
    return data, result, reference


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
@pytest.mark.parametrize('dim', [3, 4, 6])
def test_same_frame_directions_and_separation(dtype, cone, dim):
    mjm, model = _models(dtype, cone, dim)
    sources = [mujoco.MjData(mjm) for _ in range(7)]
    for source, velocity in zip(sources, [(0, 0), (.03, 0), (0, -.05), (.18, -.12), (-2, 1), (0, 0), (0, 0)],
                                strict=True):
        source.qvel[:2] = velocity
    sources[5].qvel[3:] = [.08, -.1, .4]
    sources[6].qpos[2] = .4
    data, result, _ = _reference_compare(mjm, model, sources, 4)
    assert data.efc_active[:-1].all() and not data.efc_active[-1].any()
    for name in declaration.BINDING.writes:
        np.testing.assert_array_equal(getattr(result, name)[-1], getattr(data, name)[-1])
    for name in FIELDS:
        assert np.any(getattr(result, name)[1:3] != getattr(data, name)[1:3])
    if cone == 'elliptic':
        np.testing.assert_array_equal(result.efc_force[:, 0], data.efc_force[:, 0])
        np.testing.assert_array_equal(result.efc_force[0, 1:], 0)
    else:
        assert np.all(result.efc_force >= 0)
        np.testing.assert_array_equal(result.efc_force[0, ::2], result.efc_force[0, 1::2])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_continuous_frames(dtype, cone):
    mjm, model = _models(dtype, cone, loss=.015)
    source = mujoco.MjData(mjm)
    source.qvel[:2] = [.045, -.065]
    for _ in range(4):
        _, result, reference = _reference_compare(mjm, model, [source], 3)
        advanced = integrate_euler.run(model, result)
        mujoco.mj_Euler(mjm, reference[0])
        names = ('qpos', 'qvel')
        testing.assert_fields({name: getattr(advanced, name) for name in names},
                              {name: getattr(reference[0], name)[None] for name in names}, 'step', dtype=dtype)
        np.testing.assert_array_equal(advanced.qacc_warmstart, result.qacc)
        for name in (*names, 'qacc_warmstart', 'time'):
            setattr(source, name, getattr(advanced, name)[0])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_disabled_and_main_solve(dtype):
    mjm, model = _models(dtype)
    assert noslip_step.BINDING is declaration.BINDING
    assert declaration.BINDING.segment == 'noslip_step'
    assert set(declaration.BINDING.writes) == {*FIELDS, 'solver_niter'}
    source = mujoco.MjData(mjm)
    source.qvel[0] = dtype(.025)
    for stage in (mujoco.mj_fwdPosition, mujoco.mj_fwdVelocity, mujoco.mj_fwdActuation, mujoco.mj_fwdAcceleration):
        stage(mjm, source)
    if dtype == np.float32:
        mjref.round_data_f32(source)
    solved = solve_newton.run(model, loader.put_data(mjm, [source], model, dtype))
    checks = metrics.check_solve(mjm, source, 'solve_newton@validation', metrics.Tolerances.load(), dtype.__name__,
                                 **{name: getattr(solved, name)[0] for name in FIELDS})
    assert checks and all(check.ok for check in checks), [check.line() for check in checks]
    assert noslip_step.run(model, solved) is solved
    corrected = noslip_step.run(_enable(model, 1), solved)
    assert corrected.efc_force[0, 2] > solved.efc_force[0, 2]


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_closed_form_stick_slide_and_zero_load(dtype, cone):
    mjm, model = _models(dtype, cone)
    data = loader.put_data(mjm, testing.staged(mjm, [mujoco.MjData(mjm)] * 3, 'mj_forward'), model, dtype)
    jacobian = np.zeros_like(data.efc_J)
    force = np.zeros_like(data.efc_force)
    smooth = np.zeros_like(data.qacc_smooth)
    smooth[:, :2] = [[-.5, .25], [2, -3], [1, 1]]
    if cone == 'elliptic':
        jacobian[:, :, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        force[:2, 0] = 2
        smooth[1, 1] = 0
        expected = [[2, .5, -.25], [2, -1, 0], [0, 0, 0]]
        generalized = [[.5, -.25, 2], [-1, 0, 2], [0, 0, 0]]
    else:
        jacobian[:, :, :3] = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]]
        force[:2] = .5
        expected = [[.75, .25, .375, .625], [0, 1, 1, 0], [0, 0, 0, 0]]
        generalized = [[.5, -.25, 2], [-1, 1, 2], [0, 0, 0]]
    data = data.replace(efc_J=jacobian, efc_force=force, efc_aref=np.zeros_like(force), qacc_smooth=smooth,
                        contact_friction=np.full_like(data.contact_friction, .5))
    result = noslip_step.run(_enable(model, 1), data)
    np.testing.assert_array_equal(result.efc_force, expected)
    np.testing.assert_array_equal(result.qfrc_constraint[:, :3], generalized)
    np.testing.assert_array_equal(result.qacc[:, :3], smooth[:, :3] + generalized)
    np.testing.assert_array_equal(result.qacc[:, 3:], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_coupled_dry_sweep_and_masked_contact(dtype):
    mjm, model = _models(dtype, loss=1)
    source = mujoco.MjData(mjm)
    source.qpos[2] = .25
    data = loader.put_data(mjm, testing.staged(mjm, [source], 'mj_forward'), model, dtype)
    jacobian = np.zeros_like(data.efc_J)
    jacobian[0, :2, :2] = [[1, 0], [1, 1]]
    jacobian[~data.efc_active] = np.nan
    aref = np.zeros_like(data.efc_aref)
    aref[0, :2] = [.5, 1.5]
    data = data.replace(efc_J=jacobian, efc_aref=aref, efc_force=np.zeros_like(aref),
                        qacc_smooth=np.zeros_like(data.qacc_smooth))
    first = noslip_step.run(_enable(model, 1), data)
    second = noslip_step.run(_enable(model, 2, 0), data)
    np.testing.assert_array_equal(first.efc_force[0, :2], [.5, .5])
    np.testing.assert_array_equal(second.efc_force[0, :2], [0, .75])
    np.testing.assert_array_equal(second.efc_force[0, 2:], 0)
    np.testing.assert_array_equal(second.qacc[0], [.75, .75, 0, 0, 0, 0])
    stopped = noslip_step.run(_enable(model, 4, 1), data)
    np.testing.assert_array_equal(stopped.efc_force, first.efc_force)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_limit_and_independent_stop(dtype):
    mjm = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><body>
        <joint type="slide" axis="1 0 0" range="0 1" frictionloss="1"/>
        <joint type="slide" axis="0 1 0" frictionloss="1"/>
        <geom type="sphere" size=".1" mass="1"/>
    </body></worldbody></mujoco>""")
    model = replace(loader.put_model(mjm), dtype=dtype)
    data = loader.make_data(model, 2, dtype)
    jacobian = np.broadcast_to(np.array([[1, 0], [1, 1], [1, 0], [0, 0]], dtype), (2, 4, 2))
    mass = np.zeros_like(data.M)
    mass[:, model.M_rowadr + model.M_rownnz - 1] = 1
    data = data.replace(M=mass, qLD=mass, qLDiagInv=np.ones_like(data.qLDiagInv), efc_J=jacobian,
                        efc_active=np.array([[True, True, True, False]] * 2), efc_D=np.ones_like(data.efc_D),
                        efc_frictionloss=np.array([[1, 1, 0, 0]] * 2, dtype),
                        efc_force=np.array([[0, 0, 0, 0], [0, 0, 2, 0]], dtype),
                        efc_aref=np.array([[.5, 1.5, 0, 0], [2.5, 3.5, 0, 0]], dtype))
    result = noslip_step.run(_enable(model, 3, .5), data)
    np.testing.assert_array_equal(result.efc_force, [[.5, .5, 0, 0], [0, .75, 2, 0]])
    np.testing.assert_array_equal(result.qfrc_constraint, [[1, .5], [2.75, .75]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_frictionless_and_empty_layout(dtype):
    mjm, model = _models(dtype, dim=1)
    data, result, _ = _reference_compare(mjm, model, [mujoco.MjData(mjm)], 2)
    np.testing.assert_array_equal(result.efc_force, data.efc_force)
    empty = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(empty, 1, dtype)
    assert noslip_step.run(_enable(empty, 2), data) is data


def _run(model, data, backend, tmp_path, group=1):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.noslip.noslip_step import kernel as noslip_step
    from tests.support import kernel_contract_checks as _testing

    assert noslip_step.BINDING is BINDING
    with _testing.simulator_only() if backend == 'nki' else nullcontext():
        program = noslip_step.build(model, G=group)
        assert program.sbuf_peak <= _conv.CAPACITY
        if backend == 'nki':
            return program.simulate(data)
    compiler = compiled.namespace()
    chunks = {name: [] for name in program.output_names}
    for index, args in enumerate(program.batches(data)):
        directory = tmp_path / str(index)
        directory.mkdir()
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(directory),
                                                      simulate_compiled=True)
        assert neff and Path(neff).stat().st_size
        report = segment_resources(directory)
        assert 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for name, array in zip(chunks, outputs, strict=True):
            chunks[name].append(array.reshape(128 * group, *getattr(data, name).shape[1:]))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _kernel_compare(model, data, actual):
    expected = numpy_ref.run(model, data)
    unchanged = ~data.efc_active.any(axis=1) | (model.opt.noslip_iterations == 0)
    for name in BINDING.writes:
        got, want = getattr(actual, name), getattr(expected, name)
        np.testing.assert_array_equal(got[unchanged], getattr(data, name)[unchanged])
        if name == 'solver_niter':
            np.testing.assert_array_equal(got, want)
        else:
            assert got.dtype == np.float32 and np.isfinite(got).all()
            ratio = np.abs(got.astype(np.float64) - want) / (16 * np.finfo(np.float32).eps * (1 + np.abs(want)))
            assert ratio.max(initial=0) <= 1, (name, got, want)
    for name in ('qvel', 'qacc_warmstart', 'efc_active', 'efc_J'):
        assert getattr(actual, name) is getattr(data, name)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('cone,dim,rounds,count', [
    ('elliptic', 3, 0, 7), ('elliptic', 1, 2, 1), ('elliptic', 3, 3, 7),
    ('elliptic', 4, 2, 7), ('elliptic', 6, 2, 7), ('pyramidal', 3, 3, 129),
    ('pyramidal', 4, 2, 7), ('pyramidal', 6, 2, 7),
])
def test_replay(backend, tmp_path, cone, dim, rounds, count):
    mjm, model = _models(np.float32, cone, dim)
    states = [mujoco.MjData(mjm) for _ in range(count)]
    for index, state in enumerate(states):
        state.qvel[:2] = ((.03, 0), (0, -.05), (0, 0), (-2, 1), (.18, -.12), (0, 0), (0, 0))[index % 7]
        if index % 7 == 5:
            state.qvel[3:] = [.08, -.1, .4]
        if index % 7 == 6:
            state.qpos[2] = .4
        mjref.round_data_f32(state)
    baseline = testing.staged(mjm, states, 'mj_forward')
    data = loader.put_data(mjm, baseline, model, np.float32)
    for lane, source in enumerate(baseline):
        _slots(mjm, source, data, lane, 'custom')
    model = _enable(model, rounds)
    actual = _run(model, data, backend, tmp_path, 2 if dim == 4 else 1)
    _kernel_compare(model, data, actual)
    mjm.opt.noslip_iterations = rounds
    expected = loader.put_data(mjm, testing.staged(mjm, states, 'mj_forward'), model)
    for name in ('efc_force', 'qfrc_constraint', 'qacc'):
        want = getattr(expected, name)
        ratio = abs(getattr(actual, name) - want) / (16 * np.finfo(np.float32).eps * max(1, rounds) * (1 + abs(want)))
        assert ratio.max() <= 1, name
    if rounds and dim > 1:
        assert np.any(actual.efc_force[0] != data.efc_force[0])
        np.testing.assert_array_equal(actual.efc_force[6], data.efc_force[6])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
@pytest.mark.parametrize('case', ['sliding', 'moving'])
def test_newton_exit(backend, tmp_path, case):
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from tests.support import kernel_contract_checks as _testing

    mjm, state = reference._scene(case, np.float32)
    mjm.opt.iterations, mjm.opt.ls_iterations = 3, 4
    mjref.round_data_f32(state)
    source, _ = reference.c_reference(mjm, state, np.float32)
    model = loader.put_model(mjm).cast(np.float32)
    entry = loader.put_data(mjm, [source], model, np.float32)
    rows = _slots(mjm, source, entry, 0, 'custom')
    with _testing.simulator_only():
        solved = solve_newton.build(model).simulate(entry)
    reference._check_solve(mjm, source, solved, rows)
    enabled = _enable(model, 2)
    actual = _run(enabled, solved, backend, tmp_path)
    _kernel_compare(enabled, solved, actual)
    active = copy(mjm)
    active.opt.noslip_iterations = 2
    post, _ = reference.c_reference(active, state, np.float32)
    reference._check_solve(active, post, actual, rows)
    assert np.any(actual.qacc != solved.qacc)


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_dry_stop_and_mask(backend, tmp_path):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint type="slide" axis="1 0 0" range="0 1" frictionloss="1"/>
        <joint type="slide" axis="0 1 0" frictionloss="1"/>
        <geom type="sphere" size=".1" mass="1"/>
    </body></worldbody></mujoco>''')
    model = _enable(loader.put_model(mjm).cast(np.float32), 3, .5)
    states = [mujoco.MjData(mjm) for _ in range(3)]
    data = loader.put_data(mjm, testing.staged(mjm, states, 'mj_forward'), model, np.float32)
    data.efc_active[:] = [[True, True, True, False]] * 2 + [[False] * 4]
    data.efc_J[:] = [[1, 0], [1, 1], [1, 0], [0, 0]]
    data.efc_J[~data.efc_active] = np.nan
    data.efc_D.fill(1)
    data.efc_force[:] = [[0, 0, 0, 0], [0, 0, 2, 0], [8, 7, 6, 5]]
    data.efc_aref[:2] = [[.5, 1.5, 0, 0], [2.5, 3.5, 0, 0]]
    data.solver_niter[:] = 2**25 + 1
    data.qacc[-1], data.qfrc_constraint[-1] = [7, 8], [9, 10]
    actual = _run(model, data, backend, tmp_path)
    _kernel_compare(model, data, actual)
    np.testing.assert_array_equal(actual.efc_force[:2], [[.5, .5, 0, 0], [0, .75, 2, 0]])
    np.testing.assert_array_equal(actual.solver_niter - data.solver_niter, [1, 2, 0])


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_empty(backend, tmp_path):
    model = _enable(loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>')).cast(np.float32), 2)
    data = loader.make_data(model, 1, np.float32)
    data.solver_niter.fill(17)
    _kernel_compare(model, data, _run(model, data, backend, tmp_path))


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('trn2', marks=pytest.mark.compiled)])
def test_wall_release_and_recontact(backend, tmp_path):
    mjm = mjref.round_model_f32(mujoco.MjModel.from_xml_string('''<mujoco>
        <option cone="elliptic" gravity="0 -9.81 0" jacobian="dense"><flag island="disable"/></option>
        <default><geom friction="0 0 0"/></default>
        <worldbody><geom type="plane" zaxis="0 1 0" size="1 1 .1"/>
          <body pos="0 .099 0"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
        </worldbody></mujoco>'''))
    model = loader.put_model(mjm).cast(np.float32)
    states = [mujoco.MjData(mjm) for _ in range(4)]
    for state, speed in zip(states, [.02, .02, 0, -.02], strict=True):
        state.qvel[0] = speed
    states[1].qvel[1] = 1
    states[2].qpos[1] = .4
    for state in states:
        mjref.round_data_f32(state)
    frames = testing.staged(mjm, states, 'mj_forward')
    data = loader.put_data(mjm, frames, model, np.float32)
    for lane, frame in enumerate(frames):
        _slots(mjm, frame, data, lane, 'custom')
    np.testing.assert_array_equal(data.efc_active.any(axis=1), [True, True, False, True])
    np.testing.assert_array_equal(data.efc_force[:, 0] > 0, [True, False, False, True])
    enabled = _enable(model, 2)
    actual = _run(enabled, data, backend, tmp_path)
    _kernel_compare(enabled, data, actual)
    np.testing.assert_array_equal(actual.efc_force, data.efc_force)
    assert actual.efc_force[0, 1:] @ actual.efc_force[3, 1:] < 0
