"""One-step working points sampled from a continuous split-cloth trajectory."""

from types import SimpleNamespace

import mujoco
import numpy as np

from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports as ports
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange.static import BINDING
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as cloth_rigid_exchange
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.cloth.core.cloth_node_step.reference import cloth_node_step
from neuron_sim.cloth.seams.cloth_seam.reference import cloth_seam
from tests.support.cases import cloth_attachment_reference as material

DT = material.DT
MASS = np.array([2, 3], np.float32)
INERTIA = np.array([.5, .75], np.float32)
SOURCE = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"/><worldbody>
    <body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia=".5 .5 .5"/></body>
    <body><freejoint/><inertial pos="0 0 0" mass="3" diaginertia=".75 .75 .75"/></body>
    </worldbody></mujoco>'''
TOPOLOGY = ('cloth_env_id', 'cloth_count', 'cloth_node_id', 'cloth_faces', 'cloth_face_id',
            'cloth_seam_edges', 'cloth_seam_id', 'cloth_seam_active', 'exchange_face_active',
            'exchange_attachment_id', 'exchange_attachment_face', 'exchange_attachment_seam',
            'exchange_body', 'exchange_active')
RIGID = ('exchange_xpos', 'exchange_xquat', 'exchange_body_velocity', 'exchange_omega')
OUTPUTS = (*TOPOLOGY, *ports.WRITES, 'cloth_total_force', 'cloth_position', 'cloth_velocity', *RIGID)


def advance(inputs):
    """Sample the next entrance using the float32 NumPy references, not the acceptance reference."""
    state = SimpleNamespace(**inputs)
    loads = cloth_rigid_exchange.run(**ports.inputs(state))
    seam = cloth_seam(state.cloth_position, state.cloth_velocity, state.cloth_seam_edges[0],
                      material.COORDINATE, 1.5, 0, active=state.cloth_seam_active)
    size = len(state.cloth_count)
    nodes = cloth_node_step(np.empty((0, 3), int), np.empty((size, 0, 3, 3), np.float32),
                            np.empty((0, 4), int), np.empty((size, 0, 4, 3), np.float32),
                            loads.node_force + seam.node_force, state.cloth_mass, state.cloth_position,
                            state.cloth_velocity, state.cloth_fixed, state.cloth_position, DT)
    rigid = maximal_free_motion.run(*(inputs[name] for name in RIGID), MASS,
                                    INERTIA[:, None, None] * np.eye(3, dtype=np.float32),
                                    loads.body_force, loads.body_torque, 0, DT)
    result = {name: inputs[name].copy() for name in TOPOLOGY}
    result.update(zip(ports.WRITES, loads, strict=True))
    result['exchange_active_id'] = loads.active_id.astype(np.int32)
    result.update(cloth_total_force=nodes.total_force, cloth_position=nodes.position, cloth_velocity=nodes.velocity,
                  exchange_xpos=rigid.xpos, exchange_xquat=rigid.xquat,
                  exchange_body_velocity=rigid.velocity, exchange_omega=rigid.omega)
    return result


def _load_terms(fields, loads):
    """Separate contributions for the comparison's one-round summation bounds."""
    terms = {name: np.zeros((fields['active'].shape[1], *loads[name].shape))
             for name in ('node_force', 'body_force', 'body_torque')}
    rows, links = np.nonzero(loads['active_id'] >= 0)
    force = loads['point_force'][rows, links]
    bodies = fields['body'][rows, links]
    arm = loads['target_position'][rows, links] - fields['xpos'][rows, bodies]
    terms['body_force'][links, rows, bodies] = -force
    terms['body_torque'][links, rows, bodies] = np.cross(force, arm)
    faces = fields['attachment_face'][rows, links]
    slots = (fields['face_id'][rows] == faces[:, None]).argmax(axis=1)
    nodes = fields['faces'][rows, slots]
    weights = fields['weights'][rows, links]
    terms['node_force'][links[:, None], rows[:, None], nodes] = weights[..., None] * force[:, None]
    return terms


def reference(inputs):
    """Replay from this entrance by material keys and spherical-body closed forms."""
    state = SimpleNamespace(**inputs)
    data = SimpleNamespace(nenv=len(state.cloth_count), node_id=state.cloth_node_id, count=state.cloth_count,
                           face_id=state.cloth_face_id, seam_id=state.cloth_seam_id,
                           seam_active=state.cloth_seam_active)
    fields = ports.inputs(state)
    loads, seam, _ = material.reference(data, fields)
    total = seam + loads['node_force']
    velocity = np.where(state.cloth_fixed[..., None], 0, fields['velocity'] + DT * total / state.cloth_mass[..., None])
    linear = fields['body_velocity'] + DT * loads['body_force'] / MASS[:, None]
    spin = fields['omega'] + DT * loads['body_torque'] / INERTIA[:, None]
    orientation = fields['xquat'].astype(float)
    delta = np.empty(4)
    for index in np.ndindex(spin.shape[:2]):
        speed = np.linalg.norm(spin[index])
        mujoco.mju_axisAngle2Quat(delta, spin[index] / (speed or 1), DT * speed)
        mujoco.mju_mulQuat(orientation[index], delta, orientation[index].copy())
        mujoco.mju_normalize4(orientation[index])

    expected = {name: inputs[name].copy() for name in TOPOLOGY}
    expected.update({'exchange_' + name: value for name, value in loads.items()})
    expected.update(cloth_total_force=total, cloth_velocity=velocity, cloth_position=fields['position'] + DT * velocity,
                    exchange_body_velocity=linear, exchange_omega=spin, exchange_xquat=orientation,
                    exchange_xpos=fields['xpos'] + DT * linear)
    rules = {}
    for name, value in expected.items():
        if value.dtype.kind == 'f':
            expected[name] = value.astype(np.float32)
            rules[name] = dict(kind='float')
        else:
            rules[name] = dict(kind='exact')
    contributions = _load_terms(fields, loads)
    for name, terms in contributions.items():
        rules['exchange_' + name] = dict(kind='sum', rounds=1, terms=terms)
    rules['cloth_total_force'] = dict(kind='sum', rounds=1, terms=[seam, *contributions['node_force']])
    return expected, rules


def sequence(nenv, seed):
    """Use the cloth attachment reference for topology only after frame zero; transfer motion by fan identity."""
    rng = np.random.default_rng(seed)
    previous = None
    for tick, (data, fields) in enumerate(material.trajectory(nenv, np.float32, bool(seed % 2))):
        inputs = {port: fields[name].copy() for port, name in zip(ports.READS, BINDING.reads, strict=True)}
        for name in ('env_id', 'node_id', 'mass', 'fixed', 'seam_edges'):
            inputs['cloth_' + name] = getattr(data, name).copy()
        for name, value in inputs.items():
            if value.dtype.kind in 'iu':
                inputs[name] = value.astype(np.int32)
        inputs['exchange_attachment_id'][:, 0] += 2**24
        if tick == 4:
            inputs['cloth_seam_active'] ^= True
            inputs['exchange_active'][:, 0] ^= True
        if previous is None:
            inputs['exchange_body_velocity'] += rng.uniform(-.03, .03, (nenv, 2, 3)).astype(np.float32)
        else:
            matches = (data.node_id[:, :, None] == previous['cloth_node_id'][:, None]).all(axis=-1)
            if not np.all(matches.sum(axis=-1) == 1):
                raise ValueError('missing or ambiguous node fan')
            order = matches.argmax(axis=-1)
            for name in ('cloth_position', 'cloth_velocity'):
                inputs[name] = previous[name][np.arange(nenv)[:, None], order]
            for name in RIGID:
                inputs[name] = previous[name]
        previous = advance(inputs)
        yield inputs


def cases(capability, seed):
    """Comparison case descriptors; the extension ports require a cloth-aware runner."""
    for nenv in (128, 129):
        for tick, inputs in enumerate(sequence(nenv, seed)):
            yield dict(name=f'cloth_rigid_{nenv}_{tick}', capability=capability, nenv=nenv, source=SOURCE,
                       inputs=inputs, outputs=OUTPUTS, reference=reference, models={},
                       segments=('cloth_seam', 'cloth_rigid_exchange', 'cloth_node_step', 'maximal_free_motion'))
