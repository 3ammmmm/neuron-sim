"""Joint('point_line') in the maximal joint sweep against max_point_line on the same state.

The helpers here build the two-body population of the other maximal joint kind tests.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.constraint.maximal.max_point_line import reference as max_point_line
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.primitives.vector_math import reference as _math

DT = 1 / 32
BETA = 1 / 32
XML = f"""<mujoco><option timestep="{DT}" gravity="0 0 -.4"/>
<worldbody><body><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/>
</body></worldbody></mujoco>"""
ANCHORS = ((.2, .1, -.1), (-.15, .05, .1))
STATE = ('xpos', 'xquat', 'velocity', 'omega', 'mass', 'inertia', 'force', 'torque', 'gravity',
         'fixed', 'kinematic', 'active')


def population(nenv=3, dtype=np.float32):
    """Two free bodies whose anchors are a little apart, each environment at another phase."""
    rng = np.random.default_rng(31)
    phase = np.linspace(.1, .3, nenv)
    axis = np.array([2, -1, 2]) / 3
    xquat = np.stack((_math.axis_angle_to_quat(axis, phase), _math.axis_angle_to_quat(axis[::-1], -phase)), axis=1)
    anchors = np.asarray(ANCHORS)
    xpos = np.zeros((nenv, 2, 3))
    xpos[:, 0] = rng.normal(0, .1, (nenv, 3))
    gap = rng.normal(0, .03, (nenv, 3))
    xpos[:, 1] = xpos[:, 0] + _math.rotate(anchors[0], xquat[:, 0]) - _math.rotate(anchors[1], xquat[:, 1]) + gap
    mass = np.array([2, 1.5])
    inertia = mass[:, None, None] * np.array([[.8, .1, 0], [.1, .7, .05], [0, .05, .9]])
    values = dict(xpos=xpos, xquat=xquat, velocity=rng.normal(0, .2, (nenv, 2, 3)),
                  omega=rng.normal(0, .3, (nenv, 2, 3)), mass=np.broadcast_to(mass, (nenv, 2)),
                  inertia=np.broadcast_to(inertia, (nenv, 2, 3, 3)))
    return {name: np.ascontiguousarray(value, dtype=dtype) for name, value in values.items()}


def attached(joint, nenv=3):
    """A Sim whose rigid topic carries the two-body population joined by ``joint``."""
    sim = ns.Sim(XML, nenv, 'reference')
    sim.attach(ns.rigid.Options(maximal=ns.rigid.MaximalBodies(**population(nenv), joints=(joint,), beta=BETA)))
    return sim


def local(before, value, *shape):
    """A static joint parameter as the sweep hands it to the operator: one copy per environment."""
    dtype = before['xpos'].dtype
    return np.broadcast_to(np.asarray(value, dtype), (len(before['xpos']), *shape))


def check(joint, project, nenv=3):
    """Step once with ``joint``; compare with free motion followed by ``project`` on the same state.

    ``project(before, free, valid)`` returns the projected velocity and omega of both bodies, the
    row impulses (nenv, rows) and no_response.
    """
    sim = attached(joint, nenv)
    solver = sim.solver('rigid')
    before = solver.read(*STATE)
    free = maximal_free_motion.run(before['xpos'], before['xquat'], before['velocity'], before['omega'],
                                   before['mass'], before['inertia'], before['force'], before['torque'],
                                   before['gravity'], DT, before['fixed'], before['kinematic'])
    velocity, omega, rows, no_response = project(before, free, before['active'][:, 0])
    sim.step()
    after = solver.read('xpos', 'velocity', 'omega', 'impulse', 'no_response')
    assert not no_response.any()
    commit = ((free.inv_mass > 0) & ~no_response[:, None])[..., None]
    assert_array_equal(after['velocity'], np.where(commit, velocity, free.velocity))
    assert_array_equal(after['omega'], np.where(commit, omega, free.omega))
    width = min(6, rows.shape[1])
    assert_array_equal(after['impulse'][:, 0, :width], rows[:, :width])
    assert not after['impulse'][:, 0, width:].any()
    assert_array_equal(after['no_response'][:, 0], no_response)
    assert_array_equal(after['xpos'], before['xpos'] + np.float32(DT) * after['velocity'])


def test_point_line_joint():
    axis = (1, 0, 0)

    def project(before, free, valid):
        result = max_point_line.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                    local(before, axis, 3), free.velocity, free.omega, free.inv_inertia,
                                    free.inv_mass, BETA, DT, valid)
        return result.velocity, result.omega, result.impulse, result.no_response

    check(ns.constraint.Joint('point_line', (0, 1), ANCHORS, axis), project)


def test_point_line_term_names_the_rigid_call():
    """max_point_line runs in the rigid maximal sweep; naming it as a constraint term points to that call."""
    with pytest.raises(ValueError, match=r"ns\.rigid\.Options\(maximal=ns\.rigid\.MaximalBodies\(\.\.\., "
                                         r"joints=\(ns\.constraint\.Joint\('point_line'\),\)\)\)"):
        ns.constraint.Options(terms=('max_point_line',))
    with pytest.raises(ValueError, match=r"joints=ns\.constraint\.Sweep\(joints, method='breakable'\)"):
        ns.constraint.Options(terms=(ns.ops.Use('maximal_breakable_joint'),))
