"""Rebuild island-enabled Newton inputs without a forward plan."""

import copy
from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.sleep.newton_islands import reference as newton_islands
from tests.support.mujoco_reference import metrics, mjref, runner, segments

VALIDATION = segments.OPERATING_POINTS['validation']
TABLE = metrics.Tolerances.load()
DTYPES = (np.float64, np.float32)
SEED = 4


def make_model(name='spheres', dtype=np.float64):
    if name != 'spheres':
        model = mjref.load_model(mjref.model_files(name)[0])
    else:
        model = mujoco.MjModel.from_xml_string('''
        <mujoco>
          <option solver="Newton" integrator="Euler"/>
          <worldbody>
            <geom type="plane" size="2 2 .1"/>
            <body name="left">
              <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
              <geom type="sphere" size=".1" mass="1"/>
            </body>
            <body name="free" pos="0 1 1">
              <joint type="slide" axis="0 0 1"/>
              <geom type="sphere" size=".05" contype="0" conaffinity="0"/>
            </body>
            <body name="right">
              <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/>
              <geom type="sphere" size=".1" mass="2"/>
            </body>
          </worldbody>
        </mujoco>''')
    model = mjref.with_options(model, VALIDATION)
    assert model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
    assert not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ISLAND
    return mjref.round_model_f32(model) if dtype == np.float32 else model


def make_state(model, frame, dtype=np.float64, perturb=0.0):
    """Integer frames 0..3 are props.py's seed-0 humanoid states."""
    if isinstance(frame, int):
        xml = mjref.model_files('humanoid')[0]
        state = runner.state_only(model, runner.base_state(xml, mjref.load_model(xml), 0, 5000 + frame))
    else:
        state = mujoco.MjData(model)
        left, right, gap = {'empty': (.3, .4, .6), 'single': (.093, .4, .6),
                            'split': (.093, .097, .6), 'merged': (.093, .097, .19)}[frame]
        state.qpos[:] = [-gap/2, left, 0, gap/2, right]
        rng = np.random.default_rng(SEED)
        state.qvel[:] = rng.normal(0, .12, model.nv)
        state.qvel[1] += perturb
        state.qacc_warmstart[:] = rng.normal(0, 1, model.nv)
    if dtype == np.float32:
        mjref.round_data_f32(state)
    return state


def c_reference(model, state, dtype=np.float64):
    """Return an unsolved C assembly and its independently solved copy."""
    source = runner.state_only(model, state)
    mujoco.mj_fwdPosition(model, source)
    mujoco.mj_fwdVelocity(model, source)
    mujoco.mj_fwdActuation(model, source)
    mujoco.mj_fwdAcceleration(model, source)
    if dtype == np.float32:
        mjref.round_data_f32(source)
    solved = copy.copy(source)
    mujoco.mj_fwdConstraint(model, solved)
    assert not solved.warning.number.any()
    return source, solved


def _slots(model, source, data, lane, name):
    contacts = mjref.contacts(model, source)
    replay = metrics.replay32_source(model, source.geom_xpos, source.geom_xmat, contacts)
    fields = {key: value[lane:lane+1] for key, value in vars(data).items()
              if key.startswith('contact_') or key == 'ncon'}
    match = metrics.match_contacts(model, [contacts], fields, 'contact_assemble', TABLE.for_model(name),
                                    data.dtype.name, data.dtype, params=True, pointwise=True, replay=[replay])
    for result in match.results:
        assert result.ok, result.line()
    active = np.flatnonzero(data.efc_active[lane])
    types = data.efc_type[lane, active]
    ids = [match.slot_to_mj[0][owner] if kind in mjref.CONTACT_TYPES else owner
           for kind, owner in zip(types, data.efc_id[lane, active], strict=True)]
    mapping = dict(zip(metrics._row_keys(types, ids), active, strict=True))
    assert len(mapping) == source.nefc
    return np.array([mapping[key] for key in metrics._row_keys(source.efc_type, source.efc_id)], dtype=int)


def _partition(count, trees, dofs, rows):
    assert set(np.unique(dofs)) - {-1} == set(range(count))
    return {tuple(tuple(np.flatnonzero(labels == index)) for labels in (trees, dofs, rows))
            for index in range(count)}


def _check_partition(actual, lane, slots, reference):
    assert actual.nisland[lane] == reference.nisland, 'island count'
    assert np.array_equal(actual.efc_island[lane] >= 0, np.isin(np.arange(actual.efc_island.shape[1]), slots))
    assert np.count_nonzero(actual.dof_island[lane] >= 0) == reference.nidof
    if not reference.nisland:
        assert np.all(actual.tree_island[lane] == -1)
        return
    got = _partition(actual.nisland[lane], actual.tree_island[lane], actual.dof_island[lane],
                     actual.efc_island[lane, slots])
    want = _partition(reference.nisland, reference.tree_island, reference.dof_island, reference.efc_island)
    assert got == want, 'island members or rows'


def _exercise(model, states, dtype, name='spheres'):
    sources, references = zip(*(c_reference(model, state, dtype) for state in states), strict=True)
    engine = loader.put_model(model).cast(dtype)
    data = loader.put_data(model, sources, engine, dtype)
    with mjref.blocked() as blocked:
        mapping = newton_islands.decompose(engine, data)
        result = newton_islands.run(engine, data)
    assert not blocked
    assert result.qacc.dtype == result.efc_force.dtype == result.qfrc_constraint.dtype == dtype
    assert not result.efc_force[~data.efc_active].any()
    free = mapping.dof_island < 0
    np.testing.assert_array_equal(result.qacc[free], data.qacc_smooth[free])
    assert not result.qfrc_constraint[free].any()
    for lane, (source, reference) in enumerate(zip(sources, references, strict=True)):
        slots = _slots(model, source, data, lane, name)
        _check_partition(mapping, lane, slots, reference)
        reports = metrics.check_solve(model, source, 'solve_newton@validation', TABLE, data.dtype.name,
                                      model=name, qacc=result.qacc[lane], qfrc_constraint=result.qfrc_constraint[lane],
                                      efc_force=result.efc_force[lane, slots])
        assert len(reports) == 3
        for report in reports:
            assert report.ok, report.line()
    return data, mapping, result


@pytest.mark.parametrize('dtype', DTYPES)
def test_humanoid_validation(dtype):
    model = make_model('humanoid', dtype)
    states = [make_state(model, index, dtype) for index in range(4)]
    data, mapping, result = _exercise(model, states, dtype, 'humanoid')
    assert data.ncon.any() and mapping.nisland.any() and result.qfrc_constraint.any()


@pytest.mark.parametrize('dtype', DTYPES)
def test_mixed_constraint_families(dtype):
    model = make_model('constraints', dtype)
    xml = mjref.model_files('constraints')[0]
    state = runner.state_only(model, runner.base_state(xml, mjref.load_model(xml), 0, 0))
    if dtype == np.float32:
        mjref.round_data_f32(state)
    data, mapping, _ = _exercise(model, [state], dtype, 'constraints')
    assert mapping.nisland[0] > 2 and np.unique(data.efc_type[data.efc_active]).size > 1


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('frame,count', [('empty', 0), ('single', 1), ('split', 2), ('merged', 1)])
def test_spheres(frame, count, dtype):
    model = make_model(dtype=dtype)
    data, mapping, result = _exercise(model, [make_state(model, frame, dtype)], dtype)
    assert mapping.nisland[0] == count
    assert bool(result.efc_force.any()) == bool(count)
    if not count:
        assert not result.solver_niter.any() and not data.efc_active.any()
    if frame == 'merged':
        assert data.efc_active.all()


@pytest.mark.parametrize('dtype', DTYPES)
def test_frame_changes_and_isolation(dtype, monkeypatch):
    solve = newton_islands._solve
    inputs = []

    def observe(local_model, local, start):
        inputs.append((local, start))
        return solve(local_model, local, start)

    monkeypatch.setattr(newton_islands, '_solve', observe)
    model = make_model(dtype=dtype)
    states = [make_state(model, frame, dtype) for frame in ('split', 'merged', 'split', 'empty', 'single')]
    states.append(make_state(model, 'split', dtype, perturb=-.5))
    data, mapping, result = _exercise(model, states, dtype)
    np.testing.assert_array_equal(mapping.nisland, [2, 1, 2, 0, 1, 2])
    right = mapping.dof_island[0, -1]
    dofs = mapping.dof_island[0] == right
    rows = mapping.efc_island[0] == right
    assert dofs.any() and rows.any() and result.efc_force[0, rows].any()
    observed = []
    for local, start in inputs:
        for lane in np.flatnonzero(np.all(local.efc_active == rows, axis=1)):
            observed.append((local, lane, start[lane]))
    assert len(observed) == 3
    baseline, first, initial = observed[0]
    for local, lane, start in observed:
        for key in ('qacc_smooth', 'qfrc_smooth'):
            np.testing.assert_array_equal(getattr(local, key)[lane], getattr(data, key)[0, dofs])
        for key in ('efc_aref', 'efc_D', 'efc_frictionloss'):
            np.testing.assert_array_equal(getattr(local, key)[lane, rows], getattr(data, key)[0, rows])
        np.testing.assert_array_equal(local.efc_J[lane, rows], data.efc_J[0, rows][:, dofs])
        np.testing.assert_array_equal(local.M[lane], baseline.M[first])
        np.testing.assert_array_equal(start, initial)
    for field in (result.qacc, result.qfrc_constraint):
        np.testing.assert_array_equal(field[0, dofs], field[-1, dofs])
    np.testing.assert_array_equal(result.efc_force[0, rows], result.efc_force[-1, rows])
    assert not np.array_equal(data.efc_aref[0], data.efc_aref[-1])
    assert result.qacc[0, 1] != result.qacc[-1, 1]
    np.testing.assert_array_equal(result.qacc[0], result.qacc[2])


def test_reject_crossed_rows_and_stale_map():
    model = make_model()
    engine = loader.put_model(model)
    previous = None
    for frame in ('split', 'merged', 'split'):
        source, reference = c_reference(model, make_state(model, frame))
        data = loader.put_data(model, [source], engine)
        slots = _slots(model, source, data, 0, 'spheres')
        current = newton_islands.decompose(engine, data)
        _check_partition(current, 0, slots, reference)
        if previous is not None:
            with pytest.raises(AssertionError, match='island count'):
                _check_partition(previous, 0, slots, reference)
        previous = current
    swapped = {key: np.where(labels >= 0, 1 - labels, -1) for key, labels in vars(current).items()
               if key != 'nisland'}
    _check_partition(replace(current, **swapped), 0, slots, reference)
    crossed = current.efc_island.copy()
    left, right = [np.flatnonzero(crossed[0] == index)[0] for index in range(2)]
    crossed[0, [left, right]] = crossed[0, [right, left]]
    with pytest.raises(AssertionError, match='island members or rows'):
        _check_partition(replace(current, efc_island=crossed), 0, slots, reference)
