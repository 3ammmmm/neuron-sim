"""Compare the first boxstack CG segment with an independently rebuilt C solve."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, rebuild

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import segments

CG = segments.get('solve_cg')
RECIPE, = (recipe for recipe in CASES if recipe.xml == 'boxstack/boxstack.xml'
           and recipe.solver == mujoco.mjtSolver.mjSOL_CG)


def _before_constraint(mode, load):
    mjm, source = rebuild(RECIPE)
    mjm = mjref.with_options(mjm, {**CG.opt, **CG.variants[mode]})
    source.qfrc_applied[2] += load
    mujoco.mj_fwdPosition(mjm, source)
    mujoco.mj_fwdVelocity(mjm, source)
    mujoco.mj_fwdActuation(mjm, source)
    mujoco.mj_fwdAcceleration(mjm, source)
    assert (source.contact.efc_address >= 0).any() and not source.warning.number.any()
    return mjm, source


@pytest.mark.parametrize('mode', ['training', 'validation'])
@pytest.mark.parametrize('load', [0., -10.], ids=['original', 'loaded'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_first_cg_exit(mode, load, dtype):
    mjm, source = _before_constraint(mode, load)
    ref_model, reference = _before_constraint(mode, load)
    for name in ('qpos', 'qvel', 'qacc_smooth', 'qacc_warmstart', 'efc_J', 'efc_aref', 'efc_D'):
        np.testing.assert_array_equal(getattr(source, name), getattr(reference, name), err_msg=name)

    mjref.scrub(source, CG.scrub)
    source.solver_niter[:] = 0
    model = loader.put_model(mjm).cast(dtype)
    assert model.opt.solver == mujoco.mjtSolver.mjSOL_CG
    assert model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ISLAND
    assert model.opt.iterations == CG.variants[mode]['iterations']
    inputs = loader.put_data(mjm, [source], model, dtype=dtype)
    saved = {name: value.copy() for name, value in vars(inputs).items() if isinstance(value, np.ndarray)}
    result = launcher.run_segment(model, inputs, CG.name, device='reference')
    assert 0 < result.solver_niter[0] <= model.opt.iterations
    for name, value in saved.items():
        np.testing.assert_array_equal(getattr(inputs, name), value, strict=True, err_msg=name)

    mujoco.mj_fwdConstraint(ref_model, reference)
    assert not reference.warning.number.any() and np.any(reference.efc_force) and np.any(reference.qfrc_constraint)
    assert np.any(reference.qacc != reference.qacc_smooth)
    expected = loader.put_data(ref_model, [reference], loader.put_model(ref_model), dtype=np.float64)
    fields = (*CG.writes, 'efc_force', 'flags', 'overflow_count')
    got = {name: getattr(result, name) for name in fields}
    want = {name: getattr(expected, name) for name in fields}
    key = f'{CG.name}@{mode}'
    testing.assert_fields(got, want, key, 'boxstack', dtype)
    actual_diag = mjref.solver_diagnostics(ref_model, reference, result.qacc[0])
    ref_diag = mjref.solver_diagnostics(ref_model, reference, reference.qacc)
    tolerances = metrics.Tolerances.load().for_model('boxstack')
    for name in (('cost', 'grad') if dtype == np.float64 else ('cost',)):
        field = f'solver_{name}'
        floor, tol = tolerances.lookup(key, field, np.dtype(dtype).name)
        check = metrics.check_array(field, [actual_diag[name]], [ref_diag[name]], floor, tol, np.float64)
        assert check.ok, check.line()
