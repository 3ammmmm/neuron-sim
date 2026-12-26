"""First search = -Mgrad, after start selection and before any line search.

Reference: MuJoCo 4.1.0 src/engine/engine_solver.c (CG initialization).
Uses the reference constraint context, cost selection and mass solve.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.primitives.support.reference import full_m, mul_m
from tests.primitives.test_cg_preconditioned_gradient import reconstruct


def initial_direction_case(dtype):
    """Return (model, two-row data, reference); rows should start at warm, smooth."""
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option solver="CG"/><worldbody>
      <body><joint name="outer" type="slide" axis="1 0 0"/><geom size=".1" mass="2"/>
        <body pos="0 0 1"><joint type="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body>
      </body></worldbody><equality><joint joint1="outer" solimp=".5 .5 .01"/></equality></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qfrc_applied[0] = 4
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, [source, source], model, dtype)
    warm = np.array([[.5, -.5], [3.5, -3.5]], dtype=dtype)
    data = data.replace(qacc_warmstart=warm)

    # For qacc=(x,-x), M=[[4,2],[2,2]], Ma=(2x,0), equality force=(-2x,0).
    # Cost=(x-2)^2+x^2, hence .5 beats 2 in row 0 and 2 beats 3.5 in row 1.
    x = np.array([.5, 2], dtype=dtype)
    zero = np.zeros_like(x)
    grad = np.stack((4*x - 4, zero), axis=1)
    search = np.stack((-grad[:, 0]/2, grad[:, 0]/2), axis=1)
    reference = dict(qacc=np.stack((x, -x), axis=1), qfrc_constraint=np.stack((-2*x, zero), axis=1),
                     qfrc_smooth=np.stack((zero+4, zero), axis=1), grad=grad, search=search)
    return model, data, reference


def _at_start(model, data, qacc):
    ctx = init_context(model, data, qacc)
    result = reconstruct(full_m(model, data), ctx.qacc, data.qfrc_smooth, ctx.qfrc_constraint)
    return dict(qacc=ctx.qacc, qfrc_constraint=ctx.qfrc_constraint, qfrc_smooth=data.qfrc_smooth,
                grad=result['grad'], search=-result['Mgrad'])


def _starts(model, data):
    warm, smooth = data.qacc_warmstart, data.qacc_smooth
    use_warm = init_context(model, data, warm).cost < init_context(model, data, smooth).cost
    return np.where(use_warm[:, None], warm, smooth), np.where(use_warm[:, None], smooth, warm)


def _check_direction(model, data, search, reference):
    np.testing.assert_array_equal(mul_m(model, data, search), -reference['grad'], strict=True,
                                  err_msg='M @ search')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_initial_direction(dtype):
    model, data, reference = initial_direction_case(dtype)
    selected, _ = _starts(model, data)
    actual = _at_start(model, data, selected)
    for segment, fields in [('solve_cg@training', ('qacc', 'qfrc_constraint')), ('acceleration', ('qfrc_smooth',))]:
        testing.assert_fields(actual, {name: reference[name] for name in fields}, segment, dtype=dtype)
    for field in ('grad', 'search'):
        np.testing.assert_array_equal(actual[field], reference[field], strict=True, err_msg=field)
    _check_direction(model, data, actual['search'], reference)
    assert np.all(np.sum(actual['grad'] * actual['search'], axis=1) < 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fault', ['sign', 'unselected', 'no_preconditioner'])
def test_reject_wrong_direction(dtype, fault):
    model, data, reference = initial_direction_case(dtype)
    selected, other = _starts(model, data)
    actual = _at_start(model, data, other if fault == 'unselected' else selected)
    wrong = actual['search']
    if fault == 'sign':
        wrong = -wrong
    elif fault == 'no_preconditioner':
        wrong = -actual['grad']
    with pytest.raises(AssertionError, match='M @ search'):
        _check_direction(model, data, wrong, reference)
