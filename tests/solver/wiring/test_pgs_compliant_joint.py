"""pgs_compliant_joint as a row-family solve of method="pgs": connect and weld rows of two free boxes in body space."""

import numpy as np
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.solver.solver import Options
from tests.solver.wiring.test_pgs_anisotropic import free_inputs, stepped

BOXES = '''<body name="a" pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body>
           <body name="b" pos=".5 0 1"><freejoint/><geom type="box" size=".1 .2 .1" mass="2"/></body>'''
JOINTS = '<equality><connect body1="a" body2="b" anchor=".25 0 0"/><weld body1="b"/></equality>'
QPOS = np.array([[0, 0, 1, 1, 0, 0, 0, .5, 0, 1.05, 1, 0, 0, 0]])
QVEL = np.array([[.5, 0, -.25, 0, .5, 0, 0, -.5, 0, .25, 0, 0]])


def body_rows(bodies=BOXES, extra=JOINTS, qpos=QPOS, qvel=QVEL):
    """The free body arguments and the body-space covectors (E,R,B,6) and responses of every assembled row."""
    state, args, linear, angular = free_inputs(bodies, qpos, qvel, extra=extra)
    data, model = state.data, state.model
    covectors = np.zeros((*data.efc_J.shape[:2], model.nbody, 6))
    for body in (1, 2):
        dofs = slice(model.body_dofadr[body], model.body_dofadr[body] + 6)
        transpose = np.concatenate((angular[:, body, dofs], linear[:, body, dofs]), axis=-1)
        covectors[:, :, body] = np.linalg.solve(transpose, data.efc_J[..., dofs].swapaxes(1, 2)).swapaxes(1, 2)
    response = np.empty_like(covectors)
    response[..., :3] = np.einsum('ebij,erbj->erbi', args['inv_inertia'], covectors[..., :3])
    response[..., 3:] = args['inv_mass'][:, None, :, None] * covectors[..., 3:]
    return state, args, covectors, response


def test_pgs_compliant_joint_rows():
    sim = stepped(Options(method='pgs', pgs_rows=('compliant_joint',)), BOXES, QPOS, QVEL, extra=JOINTS)
    state, args, jac, response = body_rows()
    data = state.data
    active = data.efc_active
    assert active.all() and active.shape[1] == 9
    stiffness, damping, impedance = ops.reference('constraint_assemble', 'kbi')(state.model, data.efc_solref,
                                                                                 data.efc_solimp, data.efc_pos_imp)
    mass = 1 / np.einsum('erbi,erbi->er', jac, response)
    result = ops.reference('pgs_compliant_joint')(args['cvel'], jac, response, data.efc_pos - data.efc_margin,
                                                  stiffness * impedance * mass, damping * mass, active, state.dt,
                                                  args['iterations'])
    expected = np.einsum('erv,er->ev', data.efc_J, result.impulse) / state.dt
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected, rtol=1e-9, atol=1e-9)
