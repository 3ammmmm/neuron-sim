"""Sweep(drift=...) in the maximal step: ball joints projected without beta, then pgs_loop_drift on the pose."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step
from neuron_sim.primitives.vector_math import reference as _math
from tests.constraint.wiring.test_max_point_line import ANCHORS, DT, STATE, local
from tests.constraint.wiring.test_maximal_mixed_joint_step import swept

CONSTANTS = dict(beta=.5, max_speed=1., iterations=4)
JOINTS = (ns.constraint.Joint('ball', (0, 1), ANCHORS),)


def test_pgs_loop_drift_replaces_the_ball_drift_term():
    sim = swept(ns.constraint.Sweep(JOINTS, drift=ops.Use('pgs_loop_drift', **CONSTANTS)))
    solver = sim.solver('rigid')
    before = solver.read(*STATE, 'beta')
    inputs = [before[name] for name in ('xpos', 'xquat', 'velocity', 'omega', 'mass', 'inertia', 'force', 'torque',
                                        'gravity')]
    swept_only, _ = maximal_joint_step.advance(*inputs, DT, JOINTS, np.zeros_like(before['beta']), before['active'],
                                               before['fixed'], before['kinematic'])
    free = maximal_free_motion.run(*inputs, DT, before['fixed'], before['kinematic'])
    rotation = _math.quat_to_mat(before['xquat'])
    still = np.zeros_like(before['xpos'])
    corrected = ops.reference('pgs_loop_drift')(
        swept_only.xpos, swept_only.xquat, still, still.copy(), free.inv_mass,
        rotation.swapaxes(-1, -2) @ free.inv_inertia @ rotation, ((0, 1),), local(before, ANCHORS, 2, 3)[:, None],
        DT, CONSTANTS['beta'], CONSTANTS['max_speed'], CONSTANTS['iterations'], valid=before['active'])
    sim.step()
    after = solver.read('xpos', 'xquat', 'velocity', 'omega', 'impulse')
    assert_array_equal(after['xpos'], corrected.xpos)
    assert_array_equal(after['xquat'], corrected.xquat)
    assert_array_equal(after['velocity'], swept_only.velocity)
    assert_array_equal(after['omega'], swept_only.omega)
    assert_array_equal(after['impulse'], swept_only.impulse)
    assert np.abs(corrected.residual).max() < np.abs(corrected.error).max()


def test_pgs_loop_drift_sweep_refusals():
    drift = ops.Use('pgs_loop_drift', **CONSTANTS)
    with pytest.raises(ValueError, match="'ordered'"):
        swept(ns.constraint.Sweep(JOINTS, method='iterated', drift=drift))
    with pytest.raises(ValueError, match='ball joints'):
        swept(ns.constraint.Sweep((ns.constraint.Joint('hinge', (0, 1), ANCHORS, ((0, 0, 1), (0, 0, 1))),),
                                  drift=drift))
    with pytest.raises(ValueError, match='takes beta, max_speed and iterations'):
        swept(ns.constraint.Sweep(JOINTS, drift=ops.Use('pgs_loop_drift', beta=.5)))
    with pytest.raises(TypeError, match='sweep drift'):
        swept(ns.constraint.Sweep(JOINTS, drift='pgs_loop_drift'))
