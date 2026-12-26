"""The SPH-rigid boundary samples stay on the bodies when a centre-of-mass pass moves ``xipos``.

The samples are stored relative to the model's centre of mass and placed from ``xipos``. With a drawn centre of
mass (``ns.randomize.Options`` with body ranges) ``xipos`` follows the record, so the host step shifts each
sample by the difference between the model's and the record's centre of mass, in body axes.
"""

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim.coupling.sph_rigid.sph_rigid_step import _record_local


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _case(record_ipos):
    model = SimpleNamespace(nbody=2, body_ipos=np.array([[0, 0, 0], [.01, -.02, .03]]))
    xmat = np.stack([np.stack([np.eye(3), _rotation(angle)]) for angle in (.3, -1.1)])
    xpos = np.array([[[0, 0, 0], [.2, .1, .5]], [[0, 0, 0], [-.3, .4, .25]]])
    xipos = xpos + np.einsum('ebij,ebj->ebi', xmat, record_ipos)
    local = np.array([[[.04, 0, 0], [0, .04, 0], [0, 0, 0]], [[0, 0, -.04], [.03, 0, .03], [0, 0, 0]]])
    owners = np.array([[1, 1, 0], [1, 1, 0]], np.int32)
    data = SimpleNamespace(nenv=2, dtype=np.dtype(np.float64), xmat=xmat.reshape(2, 2, 9), xpos=xpos,
                           xipos=xipos, sph_local=local)
    return model, data, owners, xmat


def test_drawn_centre_of_mass_keeps_samples_on_body():
    record = np.array([[[0, 0, 0], [.05, .01, -.02]], [[0, 0, 0], [-.03, .02, .04]]])
    model, data, owners, xmat = _case(record)
    local = _record_local(model, data, owners)
    env = np.arange(2)[:, None]
    placed = data.xipos[env, owners] + np.einsum('esij,esj->esi', xmat[env, owners], local)
    surface = data.xpos[env, owners] + np.einsum('esij,esj->esi', xmat[env, owners],
                                                 model.body_ipos[owners] + data.sph_local)
    assert_allclose(placed[:, :2], surface[:, :2], atol=1e-12)


def test_model_centre_of_mass_leaves_samples_unchanged():
    model, data, owners, _ = _case(np.broadcast_to(np.array([[0, 0, 0], [.01, -.02, .03]]), (2, 2, 3)))
    assert_allclose(_record_local(model, data, owners), data.sph_local, atol=1e-12)
