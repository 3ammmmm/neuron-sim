from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.constraint.core.constraint_equality_connect import reference as constraint_equality_connect
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.primitives.support.reference import full_m
from neuron_sim.constraint.core.constraint_assemble.reference import finish
from neuron_sim.types import make_data_class
from tests.support import fixtures as testing


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('active', 'want'), [
    ([True, False], [[5, 3], [3, 13]]),
    ([False, True], [[15, -7], [-7, 8]]),
    ([True, True], [[17, -3], [-3, 16]]),
    ([False, False], [[3, -1], [-1, 5]]),
])
def test_exact_rows(dtype, active, want):
    mass = np.array([[[3, -1], [-1, 5]]], dtype)
    jac = np.array([[[1, 2], [2, -1]]], dtype)
    result = equality_curvature(mass, jac, np.array([[2, 3]], dtype), np.array([active]))
    np.testing.assert_array_equal(result, np.array([want], dtype), strict=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_connect_matrix_action(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="left"><joint type="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body>
      <body name="right" pos="0 1 0"><joint type="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body>
      </worldbody><equality><connect body1="left" body2="right" anchor="0 0 0" solimp=".5 .5 .01"/>
      </equality></mujoco>''')
    model = put_model(mjm)
    sources = testing.states(mjm, 2)
    sources[1].eq_active[:] = False
    reference = put_data(mjm, testing.staged(mjm, sources, 'mj_forward'), model, dtype)
    rows = next(f.rows for f in make_constraint_layout(model).families if f.name == 'equality_connect')
    inputs = reference.replace(efc_J=np.zeros_like(reference.efc_J), efc_active=np.zeros_like(reference.efc_active),
                               efc_D=np.zeros_like(reference.efc_D))
    data = finish(model, constraint_equality_connect.run(model, inputs))
    fields = ('efc_J', 'efc_active')
    testing.assert_fields({key: getattr(data, key)[:, rows] for key in fields},
                          {key: getattr(reference, key)[:, rows] for key in fields},
                          'constraint_equality_connect', dtype=dtype)
    active = data.efc_active[:, rows]
    np.testing.assert_array_equal(active, [[True] * 3, [False] * 3])
    weights = data.efc_D[:, rows]
    testing.assert_fields({'efc_D': weights[active]}, {'efc_D': reference.efc_D[:, rows][active]},
                          'constraint_assemble', dtype=dtype)

    mass = full_m(model, data)
    jac = data.efc_J[:, rows]
    curvature = equality_curvature(mass, jac, weights, active)
    vectors = np.array([[2, -1], [-3, 4]], dtype)
    for env, vector in enumerate(vectors):
        expected = mass[env] @ vector
        for row in np.flatnonzero(active[env]):
            direction = jac[env, row]
            expected += direction * (weights[env, row] * np.dot(direction, vector))
        np.testing.assert_array_equal(curvature[env] @ vector, expected, strict=True)


def model_with(equalities):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
      <body name="left"><joint name="a" type="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body>
      <body name="right" pos="0 1 0"><joint name="b" type="slide" axis="1 0 0"/><geom size=".1" mass="2"/></body>
      </worldbody><equality>{equalities}</equality></mujoco>''')


def inputs(mass, jac, weights, active):
    fields = dict(mass=mass, efc_J=jac, efc_D=weights, efc_active=active)
    return make_data_class(fields)(nenv=len(mass), dtype=np.float32, **fields)


def actual_matrix(kernel, data, level, folder):
    from tests.support import kernel_contract_checks as _testing
    if level == 1:
        with _testing.simulator_only():
            return kernel.simulate(data).mass
    from tests.support import compiled as compiled_support

    compiler = compiled_support.fresh()
    batch, = kernel.batches(data)
    neff, result = compiler.compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
    size = Path(neff).stat().st_size
    assert size > 0
    return result.reshape(-1, *data.mass.shape[1:])[:data.nenv]


@pytest.mark.parametrize('count,group,level', [pytest.param(1, 1, 1, marks=pytest.mark.simulator),
                                               pytest.param(7, 2, 1, marks=pytest.mark.simulator),
                                               pytest.param(129, 1, 1, marks=pytest.mark.simulator),
                                               pytest.param(193, 2, 2, marks=pytest.mark.compiled)])
def test_shared_rows(count, group, level, tmp_path):
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as curvature

    model = loader.put_model(model_with('<joint joint1="a"/><joint joint1="b"/>'))
    kernel = curvature.build(model, group)
    env = np.arange(count)
    mask = (env[:, None] & [1, 2]) != 0
    jac = np.tile(np.array([[1, 2], [2, -1]], np.float32), (count, 1, 1))
    weights = np.tile(np.array([2, 3], np.float32), (count, 1))
    mass = np.tile(np.array([[3, -1], [-1, 5]], np.float32), (count, 1, 1))
    mass[:, 0, 0] += env
    data = inputs(mass, jac, weights, mask)
    expected = np.array([[[3, -1], [-1, 5]], [[5, 3], [3, 13]], [[15, -7], [-7, 8]], [[17, -3], [-3, 16]]],
                        np.float32)[env % 4]
    expected[:, 0, 0] += env
    np.testing.assert_array_equal(equality_curvature(mass, jac, weights, mask), expected, strict=True)
    result = actual_matrix(kernel, data, level, tmp_path)
    np.testing.assert_array_equal(result, expected, strict=True)
    if level == 1:
        padded, valid = layout.pad(data, group)
        for name in kernel.reads:
            getattr(padded, name)[~valid] = 0
        np.testing.assert_array_equal(kernel.simulate(padded).mass[valid], result, strict=True)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_connect_fields_and_action(level, tmp_path):
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as curvature

    mjm = model_with('<connect body1="left" body2="right" anchor="0 0 0" solimp=".5 .5 .01"/>')
    model = loader.put_model(mjm)
    states = testing.states(mjm, 2)
    states[1].eq_active[:] = False
    ref = loader.put_data(mjm, testing.staged(mjm, states, 'mj_forward'), model, np.float32)
    blank = ref.replace(**{key: np.zeros_like(getattr(ref, key)) for key in ('efc_J', 'efc_D', 'efc_active')})
    rebuilt = finish(model, constraint_equality_connect.run(model, blank))
    rows = slice(0, make_constraint_layout(model).ne)
    active = rebuilt.efc_active[:, rows]
    np.testing.assert_array_equal(active, [[True] * 3, [False] * 3])
    for key in ('efc_J', 'efc_active', 'efc_D'):
        got, want = (getattr(state, key)[:, rows] for state in (rebuilt, ref))
        if key == 'efc_D':
            got, want = got[active], want[active]
        testing.assert_fields({key: got}, {key: want},
                              'constraint_assemble' if key == 'efc_D' else 'constraint_equality_connect',
                              dtype=np.float32)
    mass = full_m(model, ref)
    jac, weights = rebuilt.efc_J[:, rows], rebuilt.efc_D[:, rows]
    actual = actual_matrix(curvature.build(model), inputs(mass, jac, weights, active), level, tmp_path)
    np.testing.assert_array_equal(actual, equality_curvature(mass, jac, weights, active), strict=True)
    for env, vector in enumerate(np.array([[2, -1], [-3, 4]], np.float32)):
        expected = mass[env] @ vector
        for row in np.flatnonzero(ref.efc_active[env, rows]):
            direction = ref.efc_J[env, row]
            expected += direction * (ref.efc_D[env, row] * (direction @ vector))
        np.testing.assert_array_equal(actual[env] @ vector, expected, strict=True)


@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_independent_environments(level, tmp_path):
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as curvature

    kernel = curvature.build(loader.put_model(model_with('<connect body1="left" body2="right" anchor="0 0 0"/>')), 2)
    rng = np.random.default_rng(144)
    count = 131
    mass = rng.integers(-9, 10, (count, 2, 2)).astype(np.float32) / 4
    jac = rng.integers(-8, 9, (count, 3, 2)).astype(np.float32) / 8
    weights = rng.integers(0, 8, (count, 3)).astype(np.float32) / 2
    active = rng.integers(0, 2, (count, 3)).astype(bool)
    weights[~active] = np.nan
    expected = equality_curvature(mass, jac, weights, active)
    actual = actual_matrix(kernel, inputs(mass, jac, weights, active), level, tmp_path)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
def test_no_equality_rows(tmp_path):
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as curvature

    kernel = curvature.build(loader.put_model(model_with('')))
    mass = np.array([[[7, 3], [3, 11]]], np.float32)
    data = inputs(mass, np.empty((1, 0, 2), np.float32), np.empty((1, 0), np.float32), np.empty((1, 0), bool))
    np.testing.assert_array_equal(actual_matrix(kernel, data, 1, tmp_path), mass, strict=True)
    np.testing.assert_array_equal(actual_matrix(kernel, data, 2, tmp_path), mass, strict=True)


@pytest.mark.simulator
@pytest.mark.compiled
def test_public_build():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton.newton_equality_curvature import kernel as curvature

    name = curvature.BINDING.segment
    assert _testing.check_capacity(name, 'humanoid', 4) == 4 * _testing.check_capacity(name, 'humanoid', 1)
    assert _testing.check_compiles(name, 'humanoid') > 0
