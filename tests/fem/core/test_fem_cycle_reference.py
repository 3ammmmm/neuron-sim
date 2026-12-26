"""Shared-node FEM tests for the explicit and backward Euler NumPy references."""

import numpy as np
import pytest

from neuron_sim.fem.core.fem_consistent_mass import reference as fem_consistent_mass
from neuron_sim.fem.core import fem_tet_deformation
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.core.fem_nonlinear_step.reference import fem_nonlinear_step
from tests.support.cases.fem_cycle_reference import assemble, backward, explicit

pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _check(name, actual, expected, dtype, scale=None, factor=1):
    assert actual.shape == expected.shape and actual.dtype == dtype, name
    assert np.isfinite(actual).all(), name
    bound = 16 * np.finfo(dtype).eps * factor * (1 + (abs(expected) if scale is None else scale))
    ratio = np.max(abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, name


def _scene(dtype, count):
    reference = np.array([[0, 0, 0], [1, 0, 0], [.25, 1, 0], [0, .25, 1],
                          [.25, 0, -1], [-1, .5, .25]], dtype=dtype)
    tets = np.array([[0, 1, 2, 3], [2, 0, 4, 1], [5, 3, 0, 2]])
    material = np.array([[1, .5, 1.5], [.5, 1, .75], [.125, .25, .375],
                         [.25, .125, .0625], [3, 6, 4]], dtype=dtype)
    env, node, axis = np.indices((count, len(reference), 3))
    position = reference + (((env * 7 + node * 11 + axis * 5) % 23 - 11) / 128).astype(dtype)
    velocity = (((env * 3 + node * 5 + axis * 7) % 19 - 9) / 32).astype(dtype)
    acceleration = (((env + node * 3 - axis * 5) % 13 - 6) / 16).astype(dtype)
    valid = np.ones((count, len(tets)), bool)
    valid[1::4, 1] = False
    position[-1, 2, 0] += dtype(.125)
    return reference, tets, material, position, velocity, acceleration, valid


def _states(actual, expected, position, velocity, fixed, dtype):
    for name, initial in [('position', position), ('velocity', velocity)]:
        field = getattr(actual, name)
        assert field[fixed].tobytes() == initial[fixed].tobytes(), f'fixed {name}'
        _check(name, field, getattr(expected, name), dtype)


def _balance(actual, expected, fixed, dtype, step):
    internal = expected.rows.sum(axis=1)
    scale = abs(expected.rows).sum(axis=1)
    _check('internal', actual.nodal.internal_force, internal, dtype, scale, step)
    _check('net internal', actual.nodal.internal_force.sum(axis=1), np.zeros_like(internal[:, 0]),
           dtype, abs(internal).sum(axis=1), step)
    _check('load', actual.mass_load.nodal_load, expected.load, dtype)
    _check('total', actual.nodal.total_force, internal + expected.load, dtype, scale + abs(expected.load), step)
    _check('reaction', actual.reaction, expected.reaction, dtype, scale + abs(expected.load), step)
    _check('net reaction', actual.reaction.sum(axis=1), expected.reaction.sum(axis=1), dtype,
           abs(expected.reaction).sum(axis=1), step)
    np.testing.assert_array_equal(actual.reaction[~fixed], 0)
    np.testing.assert_array_equal(actual.reaction[fixed], -actual.nodal.total_force[fixed])


@pytest.mark.parametrize('motion', ['translation', 'rotation', 'uniform'])
def test_affine(dtype, motion):
    reference, tets, material, position, velocity, acceleration, valid = _scene(dtype, 1)
    transform = np.eye(3, dtype=dtype)
    if motion == 'rotation':
        transform[:] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    elif motion == 'uniform':
        transform[:] = [[1.125, .25, 0], [0, .875, 0], [.125, 0, 1]]
    position[:] = reference @ transform.T + [.5, -.25, .125]
    velocity[:] = [.125, -.25, .5]
    acceleration.fill(0)
    fixed = np.zeros(position.shape[:2], bool)
    mesh = assemble(reference, tets, material, valid)
    expected = explicit(mesh, position.astype(float), velocity.astype(float), acceleration, valid, fixed, .0625)
    actual = fem_elastic_step(reference, tets, position, velocity, *material, acceleration, valid, fixed, .0625)
    gradient, volume, ratio = fem_tet_deformation.run(reference, tets, position)
    _check('gradient', gradient, np.broadcast_to(transform, gradient.shape), dtype)
    _check('volume', volume, mesh.volume, dtype)
    _check('det', ratio, np.full(ratio.shape, np.linalg.det(transform.astype(float))), dtype)
    _check('strain', actual.strain, expected.strain, dtype)
    _balance(actual, expected, fixed, dtype, 1)
    _states(actual.nodal, expected, position, velocity, fixed, dtype)
    if motion != 'uniform':
        _check('rigid strain', actual.strain, np.zeros_like(expected.strain), dtype)
        _check('rigid force', actual.nodal.internal_force, np.zeros_like(position), dtype)


@pytest.mark.parametrize('locked', [False, True])
def test_stationary_state_with_load(dtype, locked):
    reference, tets, material, position, velocity, acceleration, valid = _scene(dtype, 7)
    fixed = np.full(position.shape[:2], locked)
    dt = .0625 if locked else 0.
    mesh = assemble(reference, tets, material, valid)
    expected = explicit(mesh, position.astype(float), velocity.astype(float), acceleration, valid, fixed, dt)
    actual = fem_elastic_step(reference, tets, position, velocity, *material, acceleration, valid, fixed, dt)
    _balance(actual, expected, fixed, dtype, 1)
    assert actual.nodal.position.tobytes() == position.tobytes()
    assert actual.nodal.velocity.tobytes() == velocity.tobytes()


def _cycle(dtype, count, reorder, fault=None):
    reference, tets, material, position, velocity, acceleration, valid = _scene(dtype, count)
    mesh = assemble(reference, tets, material, valid)
    initial = position.copy()
    current, speed = position.astype(float), velocity.astype(float)
    dt = .0625
    for step in (1, 2):
        fixed = np.zeros(position.shape[:2], bool)
        fixed[np.arange(count), (np.arange(count) + step - 1) % 3] = True
        fixed[::3, 3] = True
        order = [2, 0, 1] if reorder and step == 2 else [0, 1, 2]
        expected = explicit(mesh, current, speed, acceleration, valid, fixed, dt)
        actual = fem_elastic_step(reference, tets[order], initial if fault == 'stale' and step == 2 else position,
                                  velocity, *material[:, order], acceleration, valid[:, order], fixed, dt)
        if fault == 'missing':
            actual.nodal.internal_force[:, 0] -= actual.elastic_force[:, 0, 0] + actual.viscous.element_force[:, 0, 0]
        if fault == 'advance':
            actual.nodal.position[fixed] += dt * velocity[fixed]
        _check('gradient', actual.viscous.gradient, expected.gradient[:, order], dtype)
        _check('strain', actual.strain, expected.strain[:, order], dtype)
        mass = mesh.mass.sum(axis=-1)
        _check('mass', actual.mass_load.nodal_mass, mass, dtype)
        mobile = ~fixed & (mass > 0)
        inverse = np.divide(1, mass, out=np.zeros_like(mass), where=mobile)
        _check('inverse mass', actual.mass_load.inv_mass, inverse, dtype)
        np.testing.assert_array_equal(actual.mass_load.inv_mass[~mobile], 0)
        inertia = fem_consistent_mass.run(reference, tets[order], material[-1, order], velocity, acceleration,
                                          valid[:, order], fixed[..., None])
        _check('momentum', inertia.momentum, mesh.mass @ speed, dtype)
        _check('inertia', inertia.inertia, expected.load, dtype)
        _balance(actual, expected, fixed, dtype, step)
        _states(actual.nodal, expected, position, velocity, fixed, dtype)
        position, velocity = actual.nodal.position, actual.nodal.velocity
        current, speed = expected.position, expected.velocity


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('reorder', [False, True])
def test_two_steps(dtype, count, reorder):
    _cycle(dtype, count, reorder)


@pytest.mark.parametrize(('fault', 'field'), [('missing', 'internal'), ('stale', 'gradient'),
                                             ('advance', 'fixed position')])
def test_reject_fault(dtype, fault, field):
    with pytest.raises(AssertionError, match=field):
        _cycle(dtype, 129, True, fault)


@pytest.mark.parametrize('count', [1, 129])
def test_component_elimination(dtype, count):
    reference, tets, material, position, velocity, external, valid = _scene(dtype, count)
    valid[:] = True
    mesh = assemble(reference, tets, material, valid)
    mass = mesh.mass.sum(axis=-1).astype(dtype)
    current, speed = position.astype(float), velocity.astype(float)
    dt = .0625
    for step in (1, 2):
        env, node, axis = np.indices(position.shape)
        fixed = (env + node + axis + step) % 4 == 0
        fixed[:, 0] = True
        expected, systems, residual = backward(mesh, current, speed, external, valid, fixed, dt)
        actual = fem_nonlinear_step(reference, tets, position, velocity, *material[:2], mass, external,
                                    valid, fixed, dt, 1)
        _states(actual, expected, position, velocity, fixed, dtype)
        _check('reaction', actual.reaction, expected.reaction, dtype, abs(expected.rows).sum(1) + abs(external), step)
        _check('residual', actual.residual, residual, dtype)
        np.testing.assert_array_equal(actual.reaction[~fixed], 0)
        conditions = []
        ratios = []
        for index, (block, target) in enumerate(systems):
            free = ~fixed[index]
            correction = actual.velocity[index, free].astype(float) - velocity[index, free]
            condition = np.linalg.cond(block, np.inf)
            conditions.append(condition)
            scale = abs(block) @ abs(correction) + abs(target)
            bound = 16 * np.finfo(dtype).eps * step
            ratios.append(np.max(abs(block @ correction - target) / (bound * (1 + scale))))
            exact = expected.velocity[index, free] - speed[index, free]
            ratios.append(np.max(abs(correction - exact) / (bound * condition * (1 + abs(exact)))))
        assert np.max(ratios) <= 1
        assert max(conditions) <= 64
        position, velocity = actual.position, actual.velocity
        current, speed = expected.position, expected.velocity
