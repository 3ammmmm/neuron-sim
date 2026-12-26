"""ns.rigid.model_overrides: the starting body tables of the per-environment body override."""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import randomize
from neuron_sim.rigid import solver as rigid_solver
from neuron_sim.rigid.core.body_override_com_pos.static import OVERRIDES
from neuron_sim.rigid.solver import model_overrides
from neuron_sim.runtime import loader

# Body 1 has a full inertia tensor with off-diagonal terms, given in the body frame; body 2 has a
# diagonal inertia in a rotated inertial frame.
FULL = np.array([[0.40, 0.05, -0.03],
                 [0.05, 0.50, 0.02],
                 [-0.03, 0.02, 0.60]])

XML = """
<mujoco><worldbody>
  <body name="trunk" pos="0 0 1"><freejoint/>
    <inertial mass="3" pos=".2 -.1 .3" fullinertia=".4 .5 .6 .05 -.03 .02"/>
    <body name="limb" pos=".6 .3 -.1"><joint axis="1 2 3"/>
      <inertial mass="2" pos=".1 .2 -.05" euler="25 30 45" diaginertia=".2 .3 .4"/>
    </body>
  </body>
</worldbody></mujoco>
"""

NENV = 3
TOLERANCE = {np.float32: {'rtol': 1e-5, 'atol': 1e-6}, np.float64: {'rtol': 1e-10, 'atol': 1e-12}}


@pytest.fixture(scope='module')
def model():
    return loader.put_model(mujoco.MjModel.from_xml_string(XML))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_shapes_and_dtypes(model, dtype):
    values = model_overrides(model, NENV, dtype)
    assert set(values) == set(OVERRIDES)
    assert values['body_mass'].shape == (NENV, model.nbody)
    assert values['body_ipos'].shape == (NENV, model.nbody, 3)
    assert values['body_inertia'].shape == (NENV, model.nbody, 3, 3)
    for value in values.values():
        assert value.dtype == np.dtype(dtype)


def test_defaults_are_one_environment_in_float32(model):
    values = model_overrides(model)
    assert set(values) == set(OVERRIDES)
    assert values['body_mass'].shape == (1, model.nbody)
    for value in values.values():
        assert value.dtype == np.float32


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_mass_and_offset_match_the_model(model, dtype):
    values = model_overrides(model, NENV, dtype)
    for env in range(NENV):
        np.testing.assert_array_equal(values['body_mass'][env], np.asarray(model.body_mass, dtype))
        np.testing.assert_array_equal(values['body_ipos'][env], np.asarray(model.body_ipos, dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_inertia_is_the_central_tensor_in_the_body_frame(model, dtype):
    tolerance = TOLERANCE[dtype]
    inertia = model_overrides(model, NENV, dtype)['body_inertia']
    for env in range(NENV):
        for body in range(model.nbody):
            tensor = inertia[env, body].astype(np.float64)
            np.testing.assert_allclose(tensor, tensor.T, **tolerance)
            np.testing.assert_allclose(np.linalg.eigvalsh(tensor), np.sort(model.body_inertia[body]), **tolerance)
        np.testing.assert_allclose(inertia[env, 1], FULL, **tolerance)
        rotated = inertia[env, 2]
        assert np.abs(rotated - np.diag(np.diag(rotated))).max() > 1e-3


def test_names_pick_a_subset(model):
    values = model_overrides(model, NENV, np.float64, names={'body_mass'})
    assert set(values) == {'body_mass'}
    assert values['body_mass'].shape == (NENV, model.nbody)
    assert model_overrides(model, NENV, np.float64, names=set()) == {}


def test_arrays_are_writable_and_independent_per_environment(model):
    values = model_overrides(model, NENV, np.float64)
    for name, value in values.items():
        assert value.flags.writeable, name
        before = value[1].copy()
        value[0] += 1.0
        np.testing.assert_array_equal(value[1], before)
    again = model_overrides(model, NENV, np.float64)
    np.testing.assert_array_equal(again['body_mass'][0], np.asarray(model.body_mass, np.float64))


def test_randomize_baseline_is_the_first_row(model):
    baseline = randomize._baseline(model, np.float32)
    rows = model_overrides(model, 1, np.float32)
    assert set(baseline) == set(rows)
    for name, value in baseline.items():
        assert value.dtype == np.float32, name
        np.testing.assert_array_equal(value, rows[name][0])


def test_public_name_is_the_solver_function():
    assert 'model_overrides' in ns.rigid.__all__
    assert ns.rigid.model_overrides is rigid_solver.model_overrides
    assert ns.rigid.model_overrides is model_overrides


def _bad_records(dtype):
    """(name, records) pairs that are not physical; each bad value sits in env 1, body 2."""
    cases = []
    for name, change in (('body_mass', lambda value: -1.), ('body_mass', lambda value: np.nan),
                         ('body_ipos', lambda value: np.inf),
                         ('body_inertia', lambda value: value + np.array([[0, .2, 0], [0, 0, 0], [0, 0, 0]])),
                         ('body_inertia', lambda value: np.diag([.1, .1, 1.])),
                         ('body_inertia', lambda value: np.nan)):
        loaded = loader.put_model(mujoco.MjModel.from_xml_string(XML))
        records = model_overrides(loaded, NENV, dtype)
        value = records[name][1, 2]
        records[name][1, 2] = change(value.astype(np.float64) if np.ndim(value) else float(value))
        cases.append((name, records))
    return cases


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('case', range(6))
def test_attach_refuses_records_that_are_not_physical(device, case):
    name, records = _bad_records(np.float32)[case]
    sim = ns.Sim(mujoco.MjModel.from_xml_string(XML), NENV, device, np.float32)
    with pytest.raises(ns.errors.InvalidArgumentError, match=f'{name} of env 1 body 2'):
        sim.attach(ns.rigid.Options(body_override={name: records[name]}))


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
@pytest.mark.parametrize('case', range(6))
def test_write_refuses_records_that_are_not_physical(device, case):
    name, records = _bad_records(np.float32)[case]
    sim = ns.Sim(mujoco.MjModel.from_xml_string(XML), NENV, device, np.float32)
    sim.attach(ns.rigid.Options(body_override=True))
    handle = sim.solver('rigid')
    before = handle.read(name)[name]
    with pytest.raises(ns.errors.InvalidArgumentError, match=f'{name} of env 1 body 2'):
        handle.write(**{name: records[name]})
    np.testing.assert_array_equal(handle.read(name)[name], before)


def test_the_model_records_and_a_massless_body_are_accepted():
    sim = ns.Sim(mujoco.MjModel.from_xml_string(XML), NENV, 'reference', np.float32)
    sim.attach(ns.rigid.Options(body_override=True))
    handle = sim.solver('rigid')
    records = handle.read(*OVERRIDES)
    records['body_mass'][0, 2] = 0
    records['body_inertia'][0, 2] = 0
    handle.write(**records)
    np.testing.assert_array_equal(handle.read('body_mass')['body_mass'], records['body_mass'])


def test_a_refused_write_changes_nothing():
    """A body record of the wrong dtype refuses the whole write: the maximal force given with it is not stored."""
    from tests.constraint.wiring import test_max_point_line as maximal

    nenv = 3
    sim = ns.Sim(maximal.XML, nenv, 'reference')
    joint = ns.constraint.Joint('point_line', (0, 1), maximal.ANCHORS, (1, 0, 0))
    sim.attach(ns.rigid.Options(body_override=True, maximal=ns.rigid.MaximalBodies(
        **maximal.population(nenv), joints=(joint,), beta=maximal.BETA)))
    handle = sim.solver('rigid')
    before = handle.read('force', 'body_mass')
    force = before['force'] + 1
    wrong = np.float32 if before['body_mass'].dtype == np.float64 else np.float64
    with pytest.raises(ValueError, match='body_mass: expected shape'):
        handle.write(force=force, body_mass=before['body_mass'].astype(wrong))
    after = handle.read('force', 'body_mass')
    for name in ('force', 'body_mass'):
        np.testing.assert_array_equal(after[name], before[name], err_msg=name)
    handle.write(force=force, body_mass=before['body_mass'])
    np.testing.assert_array_equal(handle.read('force')['force'], force)
