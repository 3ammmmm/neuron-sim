"""Hinge and slider latches in the maximal joint sweep against maximal_joint_latch after the projection."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_hinge import reference as maximal_hinge
from neuron_sim.constraint.maximal.maximal_joint_latch import reference as maximal_joint_latch
from neuron_sim.constraint.maximal.maximal_slider import reference as maximal_slider
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, attached, local
from tests.constraint.wiring.test_maximal_screw import stepped

AXES = ((0, 0, 1), (0, 0, 1))
STATE = ('lock', 'locked', 'latch_target')


def latched(before, free, valid, projected, inactive, axis, hinge):
    """The projected joint followed by the latch on its free axis, as the sweep commits them."""
    assert not inactive.any()
    hold = maximal_joint_latch.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3), projected.velocity,
                                   projected.omega, free.inv_inertia, free.inv_mass, axis, hinge,
                                   before['lock'][:, 0], before['beta'], DT, valid=valid,
                                   was_locked=before['locked'][:, 0], target=before['latch_target'][:, 0])
    keep = hold.no_response[:, None, None]
    rows = np.concatenate((projected.impulse, np.zeros_like(projected.impulse[:, :6 - projected.impulse.shape[1]])),
                          axis=1)
    rows[:, 5] += hold.impulse
    return (np.where(keep, projected.velocity, hold.velocity), np.where(keep, projected.omega, hold.omega), rows,
            inactive, {'locked': hold.locked, 'latch_target': hold.target})


def run_latch(joint, project, nenv=3):
    sim = attached(joint, nenv)
    _, after = stepped(sim, project, *STATE)
    assert not after['locked'].any()
    sim.solver('rigid').write(lock=np.ones((nenv, 1), bool))
    _, after = stepped(sim, project, *STATE)
    assert after['locked'].all()
    stepped(sim, project, *STATE)


def test_hinge_latch():
    def project(before, free, valid):
        hinge = maximal_hinge.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                  local(before, AXES, 2, 3), free.velocity, free.omega, free.inv_inertia,
                                  free.inv_mass, before['beta'], DT, valid)
        return latched(before, free, valid, hinge, hinge.no_response, local(before, AXES[0], 3), True)

    run_latch(ns.constraint.Joint('hinge', (0, 1), ANCHORS, AXES, params={'latch': True}), project)


def test_slider_latch():
    axis = (1, 0, 0)

    def project(before, free, valid):
        slider = maximal_slider.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                    local(before, axis, 3), local(before, (1, 0, 0, 0), 4), free.velocity,
                                    free.omega, free.inv_inertia, free.inv_mass, before['beta'], DT, valid)
        return latched(before, free, valid, slider, ~slider.committed, local(before, axis, 3), False)

    run_latch(ns.constraint.Joint('slider', (0, 1), ANCHORS, axis, params={'latch': True}), project)


def test_lock_needs_a_latch():
    sim = attached(ns.constraint.Joint('hinge', (0, 1), ANCHORS, AXES))
    with pytest.raises(ValueError, match='lock'):
        sim.solver('rigid').write(lock=np.ones((3, 1), bool))
