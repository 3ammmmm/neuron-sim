"""view_material_points as a query: ``sim.query`` against the operator on the stepped state of a double pendulum
with an accelerometer (the step computes ``cacc`` only for such a model), and its refusal on a free-floating prop
without one.

The helpers here (a stepped prop batch, the state as a batch object, body velocities from the operator,
a field-by-field comparison) are shared by the other body-view query tests.
"""

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim
from tests.sensors.wiring.test_imu_specific_force import ACCELEROMETER, swinging
from tests.support import fixtures as testing

DEVICES = ['reference', pytest.param('sim', marks=pytest.mark.simulator)]
POINT_FIELDS = ('xpos', 'xmat', 'subtree_com', 'cvel', 'cacc')


def stepped(device, name='momentum', nenv=3, steps=3):
    """``(mjm, sim)``: a float32 batch of a shipped prop from its keyframe, velocities scaled per environment."""
    mjm = testing.model(name)
    sim = Sim(mjm, nenv, device)
    sim.reset(keyframe=0)
    qvel = sim.read('qvel')['qvel']
    sim.write(qvel=(qvel * (1 + np.arange(nenv, dtype=qvel.dtype))[:, None]).astype(qvel.dtype))
    sim.step(steps)
    return mjm, sim


def batch(sim, *names):
    """The current fields as a batch object with ``nenv`` and ``dtype``."""
    values = sim.read(*names)
    first = next(iter(values.values()))
    return SimpleNamespace(nenv=first.shape[0], dtype=np.dtype(np.float32), **values)


def model(mjm):
    return loader.put_model(mjm).cast(np.float32)


def body_motion(sim, mjm, device, offsets=None):
    """World velocity of every body at ``offsets`` (body axes; origin when None) and world angular velocity."""
    data = batch(sim, *POINT_FIELDS)
    shape = (data.nenv, mjm.nbody)
    ids = np.ascontiguousarray(np.broadcast_to(np.arange(mjm.nbody), shape))
    local = np.zeros((*shape, 3)) if offsets is None else np.broadcast_to(offsets, (*shape, 3))
    points = ops.run('view_material_points', model(mjm), data, ids, np.ascontiguousarray(local, np.float32), None,
                     device=device)
    moving = mjm.body_dofnum[mjm.body_weldid] != 0
    angular = np.where(moving[None, :, None], data.cvel[..., :3], 0).astype(np.float32)
    return points.velocity, angular


def assert_same(got, want, name='result'):
    """Every field (nested tuples and mappings included) bitwise equal."""
    if isinstance(want, Mapping):
        keys = list(want)
    elif isinstance(want, tuple):
        keys = list(getattr(want, '_fields', range(len(want))))
    else:
        np.testing.assert_array_equal(got, want, err_msg=name)
        return
    for index, key in enumerate(keys):
        expected = want[key] if isinstance(want, Mapping) else want[index]
        if isinstance(got, Mapping):
            actual = got[key]
        elif isinstance(key, str):
            actual = getattr(got, key)
        else:
            actual = got[key]
        assert_same(actual, expected, f'{name}.{key}')


@pytest.mark.parametrize('device', DEVICES)
def test_view_material_points_query(device):
    """The query is the operator on the stepped state; the acceleration of the accelerometer's site, in site
    axes, is the accelerometer reading (``cacc`` keeps the accelerometer's gravity convention)."""
    sim = swinging(dtype=np.float32, device=device)
    bodies = sim._model
    imu = 0
    ids = np.array([bodies.site_bodyid[imu], 2, 1, 0])
    offsets = np.array([bodies.site_pos[imu], [.01, 0, -.05], [0, 0, -.25], [1, 1, 1]])
    result = sim.query('view_material_points', body_ids=ids, local_offsets=offsets)
    data = batch(sim, *POINT_FIELDS)
    expected = ops.run('view_material_points', bodies.cast(np.float32), data,
                       np.ascontiguousarray(np.broadcast_to(ids, (data.nenv, 4))),
                       np.ascontiguousarray(np.broadcast_to(offsets, (data.nenv, 4, 3)), np.float32), None,
                       device=device)
    assert_same(result, expected)
    assert result.valid.all()
    assert np.any(result.velocity[:, :3] != 0)

    state = sim.read('site_xmat', 'sensordata')
    reading = np.einsum('eji,ej->ei', state['site_xmat'][:, imu], result.acceleration[:, 0])
    np.testing.assert_allclose(reading, state['sensordata'][:, ACCELEROMETER], rtol=1e-4, atol=1e-4)


def test_view_material_points_needs_the_acceleration_stage():
    """The prop has no accelerometer, force, torque or frame acceleration sensor: the step leaves ``cacc`` unset."""
    _, sim = stepped('reference')
    with pytest.raises(ValueError, match='accelerometer'):
        sim.query('view_material_points', body_ids=np.array([1, 3]))
