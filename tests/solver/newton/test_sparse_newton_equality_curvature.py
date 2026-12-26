# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_solver.c (MuJoCo 4.1.0).
# Changes: equality-only sparse row blocks.
"""Compare sparse Newton assembly with C Jacobian actions in global dof order."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.newton_directions.newton_direction.reference import newton_direction
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.newton.newton_mass_base.reference import mass_base
from tests.primitives.test_chol import _assert_close, check_residual

LINKS = {'shared': ('ab', 'bc'), 'disjoint': ('ab', 'c'), 'mass': ('ac',), 'poses': ('bc', 'ac')}


def _model(layout):
    arms = ''.join(f'''<body pos="0 {offset} 0"><joint/><geom/>
      <body name="{name}" pos=".6 0 0"><joint/><geom/></body></body>'''
                   for offset, name in enumerate('abc'))
    links = []
    for index, pair in enumerate(LINKS[layout]):
        other = f'body2="{pair[1]}"' if len(pair) == 2 else ''
        impedance = ('.4', '.7')[index]
        links.append(f'<connect body1="{pair[0]}" {other} anchor=".3 .2 0" '
                     f'solimp="{impedance} {impedance} .01" solref=".2 1"/>')
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option solver="Newton" jacobian="sparse"/>
      <default><joint armature=".4"/><geom size=".1" pos=".3 0 0" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody>{arms}</worldbody><equality>{''.join(links)}</equality></mujoco>''')


def _reference(mjm, source):
    mass = np.empty((mjm.nv, mjm.nv))
    mujoco.mj_fullM(mjm, source, mass)
    jac = np.empty((source.nefc, mjm.nv), order='F')
    for column, axis in enumerate(np.eye(mjm.nv)):
        mujoco.mj_mulJacVec(mjm, source, jac[:, column], axis)
    weighted = jac.T * source.efc_D
    grad = -source.qfrc_smooth - weighted @ source.efc_aref
    return mass, jac, mass + weighted @ jac, grad


def _assemble(base, sources, fault=None):
    result = base.copy()
    for system, source in zip(result, sources, strict=True):
        for row in range(source.nefc):
            start = source.efc_J_rowadr[row]
            stop = start + source.efc_J_rownnz[row]
            assert 0 <= start < stop <= source.nJ and stop - start < len(system)
            cols = source.efc_J_colind[start:stop]
            assert np.all(np.diff(cols) > 0) and 0 <= cols[0] <= cols[-1] < len(system)
            values = source.efc_J[start:stop].astype(base.dtype)
            weight = source.efc_D[row:row + 1].astype(base.dtype)
            if fault == 'local':
                cols = np.arange(len(cols))
            block = np.ix_(cols, cols)
            updated = equality_curvature(system[block][None], values[None, None], weight[None], weight[None] > 0)[0]
            if fault == 'diagonal':
                system[cols, cols] = updated.diagonal()
            else:
                system[block] = updated
    return result


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture(params=LINKS)
def problem(request, dtype):
    layout = request.param
    mjm = _model(layout)
    assert mujoco.mj_isSparse(mjm)
    sources = []
    for angle in ([.25, -.5, .75] if layout == 'poses' else [.25]):
        source = mujoco.MjData(mjm)
        source.qpos[:] = angle * np.arange(1, mjm.nq + 1) / 3
        source.qfrc_applied[:] = np.arange(1, mjm.nv + 1)
        mujoco.mj_forward(mjm, source)
        assert source.nefc == source.ne == 3 * mjm.neq
        assert np.all(source.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        assert np.all(source.efc_D > 0)
        sources.append(source)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype)
    base = mass_base(model, data)
    mass, jac, expected, gradient = map(np.stack, zip(*(_reference(mjm, src) for src in sources), strict=True))
    testing.assert_fields({'M': base}, {'M': mass}, 'crb', dtype=dtype)
    first = set(np.flatnonzero(jac[0, 0]))
    if layout in ('shared', 'disjoint'):
        second = set(np.flatnonzero(jac[0, 3]))
        assert first - second and second - first
        if layout == 'shared':
            assert len(first & second) >= 2
        else:
            assert first.isdisjoint(second)
    elif layout == 'mass':
        assert mass[0, 2, 3] != 0 and not jac[0, :, 2:4].any()
    else:
        assert all(not np.array_equal(expected[0], other) for other in expected[1:])
    return mjm, sources, base, expected, gradient.astype(dtype)


def test_sparse_curvature(problem, dtype):
    _, sources, base, expected, _ = problem
    actual = _assemble(base, sources)
    testing.assert_fields({'M': actual}, {'M': expected}, 'crb', dtype=dtype)
    for fault in ('diagonal', 'local'):
        wrong = _assemble(base, sources, fault)
        with pytest.raises(AssertionError, match='M:'):
            testing.assert_fields({'M': wrong}, {'M': expected}, 'crb', dtype=dtype)


def test_sparse_direction(problem, dtype, monkeypatch):
    from tests.support.mujoco_reference import metrics

    mjm, sources, base, expected, grad = problem
    system = _assemble(base, sources)
    search = newton_direction(system, grad)
    assert search.dtype == system.dtype == dtype
    assert np.all(np.sum(search * grad, axis=1) < 0)
    check_residual(system, search[..., None], -grad[..., None], search.dtype.name)
    if dtype == np.float64:
        _assert_close(search, np.linalg.solve(expected, -grad[..., None])[..., 0])
    wrong_searches = [newton_direction(_assemble(base, sources, fault), grad) for fault in ('diagonal', 'local')]
    tols = metrics.Tolerances.load()
    for env, source in enumerate(sources):
        args = mjm, source, np.zeros(mjm.nv, dtype), 'solve_newton@validation', tols, search.dtype.name
        scores = metrics.check_newton_direction(*args, search=search[env], grad=grad[env])
        assert all(score.ok for score in scores), [score.line() for score in scores]
        for wrong in wrong_searches:
            score, = metrics.check_newton_direction(*args, search=wrong[env])
            assert np.isfinite(wrong[env]).all() and not score.ok, score.line()
