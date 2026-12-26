"""Independent implicitfast witnesses for all-muscle hinge/slide fixtures."""

from copy import copy
from dataclasses import dataclass

import mujoco as mj
import numpy as np

import neuron_sim

ARM = str(neuron_sim.asset('actuator/arm26.xml'))
SLIDES = '''<mujoco>
  <option timestep=".007"/>
  <worldbody><body>
    <joint name="first" type="slide" axis="1 0 0" damping="1.25"/>
    <inertial pos="0 0 0" mass=".8" diaginertia="1 1 1"/>
    <body>
      <joint name="second" type="slide" axis="3 4 0" damping="2.5"/>
      <inertial pos="0 0 0" mass=".6" diaginertia="1 1 1"/>
    </body>
  </body></worldbody>
  <tendon><fixed name="pair">
    <joint joint="first" coef="1"/><joint joint="second" coef="-.5"/>
  </fixed></tendon>
  <actuator><muscle tendon="pair" lengthrange="-.25 .25" range=".75 1.25"
    force="40" vmax="1" fvmax="1.5" ctrllimited="true" ctrlrange="0 1"/></actuator>
</mujoco>'''


@dataclass(frozen=True)
class Point:
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    time: float = .123


def model_for(name, dtype, mjref):
    if name == 'actuator':
        model = mj.MjModel.from_xml_path(ARM)
    elif name == 'slides':
        model = mj.MjModel.from_xml_string(SLIDES)
    else:
        raise ValueError(name)
    model.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    return mjref.round_model_f32(model) if dtype == np.float32 else model


def poses(name):
    low, high = (.35, 1.75) if name == 'actuator' else (-.09, .09)
    return np.random.default_rng(1431).uniform(low, high, (3, 2))


def point(model, pose, speed, activation):
    if model.ntendon == 1:
        velocity = np.array([speed, 0.])
    else:
        velocity = speed * np.array([3., -2.])
    act = np.full(model.na, float(activation))
    act[1::2] = 1 - activation
    return Point(pose, velocity, act, np.linspace(.63, .27, model.nu))


def forward(model, initial, dtype, mjref):
    data = mj.MjData(model)
    for field in ('qpos', 'qvel', 'act', 'ctrl'):
        getattr(data, field)[:] = getattr(initial, field).astype(dtype)
    data.time = float(dtype(initial.time))
    mj.mj_forward(model, data)
    if dtype == np.float32:
        mjref.round_data_f32(data)
    return data


def c_exit(model, data):
    result = copy(data)
    mj.mj_implicit(model, result)
    return result


def velocity_curve(model, data):
    params = model.actuator_gainprm
    ranges = model.actuator_lengthrange[model.actuator_outadr]
    scale = (ranges[:, 1] - ranges[:, 0]) / (params[:, 1] - params[:, 0]) * params[:, 6]
    return data.actuator_velocity[model.actuator_outadr] / scale, scale, params[:, 8] - 1


def muscle_matrix(model, data, activation=None):
    """Differentiate the two parabolas using the isometric C gain as amplitude."""
    velocity, scale, limit = velocity_curve(model, data)
    slope = 2 * np.maximum(0, np.minimum(1 + velocity, 1 - velocity / limit)) / scale
    isometric = np.array([
        mj.mju_muscleGain(data.actuator_length[out], 0., model.actuator_lengthrange[out],
                          model.actuator_acc0[out], params[:9])
        for out, params in zip(model.actuator_outadr, model.actuator_gainprm, strict=True)
    ])
    act = data.act if activation is None else activation
    weights = isometric * slope * act[model.actuator_actadr]
    moment = np.zeros((model.nu, model.nv))
    mj.mju_sparse2dense(moment, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind)
    rows = moment[model.actuator_outadr]
    return rows.T @ (weights[:, None] * rows)


def perturbed_matrix(model, data, delta):
    """Differentiate generalized actuator force only, never across a velocity knot."""
    def branches(state):
        velocity, _, limit = velocity_curve(model, state)
        return np.sign(velocity[:, None] - np.column_stack((-np.ones_like(limit), np.zeros_like(limit), limit)))

    center = branches(data)
    if not center.all():
        raise ValueError('velocity knot')
    columns = []
    for offset in delta * np.eye(model.nv):
        forces = []
        for direction in (-1, 1):
            probe = copy(data)
            probe.qvel[:] += direction * offset
            mj.mj_fwdVelocity(model, probe)
            mj.mj_fwdActuation(model, probe)
            if not np.array_equal(branches(probe), center):
                raise ValueError('velocity knot')
            forces.append(probe.qfrc_actuator.copy())
        columns.append((forces[1] - forces[0]) / (2 * delta))
    return np.column_stack(columns)


def reconstruct(model, data, muscle, dtype):
    inertia = np.empty((model.nv, model.nv))
    mj.mj_fullM(model, data, inertia)
    step = dtype(model.opt.timestep)
    derivative = muscle.astype(dtype) - np.diag(model.dof_damping.astype(dtype))
    force = data.qfrc_smooth.astype(dtype) + data.qfrc_constraint.astype(dtype)
    acceleration = np.linalg.solve(inertia.astype(dtype) - step * derivative, force)
    velocity = data.qvel.astype(dtype) + step * acceleration
    return dict(qvel=velocity, qpos=data.qpos.astype(dtype) + step * velocity,
                act=data.act.astype(dtype) + step * data.act_dot.astype(dtype),
                time=dtype(data.time) + step, qacc_warmstart=data.qacc.astype(dtype))
