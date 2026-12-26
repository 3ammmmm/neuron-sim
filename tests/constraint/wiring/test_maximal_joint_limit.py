"""Hinge and slider stops in the maximal joint sweep against maximal_joint_limit after the projection."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.constraint.maximal.maximal_hinge import reference as maximal_hinge
from neuron_sim.constraint.maximal.maximal_joint_limit import reference as maximal_joint_limit
from neuron_sim.constraint.maximal.maximal_slider import reference as maximal_slider
from tests.constraint.wiring.test_max_point_line import ANCHORS, BETA, DT, attached, check, local

# a stop pinned at zero: one side is active in every environment
LIMITS = (0., 0.)
AXES = ((0, 0, 1), (0, 0, 1))


def stopped(before, free, valid, projected, axis, hinge):
    stop = maximal_joint_limit.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3), projected.velocity,
                                   projected.omega, free.inv_inertia, free.inv_mass, axis, hinge, LIMITS, 0, BETA,
                                   DT, valid)
    assert stop.active.any(axis=1).all()
    assert not stop.no_response.any()
    rows = np.concatenate((projected.impulse, (stop.impulse[:, 0] - stop.impulse[:, 1])[:, None]), axis=1)
    return stop.velocity, stop.omega, rows


def test_hinge_stop():
    def project(before, free, valid):
        hinge = maximal_hinge.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                  local(before, AXES, 2, 3), free.velocity, free.omega, free.inv_inertia,
                                  free.inv_mass, BETA, DT, valid)
        return *stopped(before, free, valid, hinge, local(before, AXES[0], 3), True), hinge.no_response

    check(ns.constraint.Joint('hinge', (0, 1), ANCHORS, AXES, params={'limits': LIMITS}), project)


def test_slider_stop():
    axis = (1, 0, 0)

    def project(before, free, valid):
        slider = maximal_slider.run(before['xpos'], before['xquat'], local(before, ANCHORS, 2, 3),
                                    local(before, axis, 3), local(before, (1, 0, 0, 0), 4), free.velocity,
                                    free.omega, free.inv_inertia, free.inv_mass, BETA, DT, valid)
        return *stopped(before, free, valid, slider, local(before, axis, 3), False), ~slider.committed

    check(ns.constraint.Joint('slider', (0, 1), ANCHORS, axis, params={'limits': LIMITS}), project)


def test_stop_params_are_checked():
    with pytest.raises(ValueError, match='needs limits'):
        attached(ns.constraint.Joint('hinge', (0, 1), ANCHORS, AXES, params={'reference': .1}))
