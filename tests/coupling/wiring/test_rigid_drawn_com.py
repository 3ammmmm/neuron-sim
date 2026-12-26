"""The links whose step moves deformable nodes against the model's bodies keep their points on the bodies when the
centre of mass is drawn per environment.

The sph-cloth-rigid, sph-cable-rigid, sph-fem-rigid, sph-mpm-rigid, mpm-cloth-rigid and mpm-cable-rigid links
place COM-local points (attachment offsets and anchors, boundary samples) measured from the model's centre of
mass. Under a centre-of-mass pass (``ns.randomize.Options(com=...)``) ``xipos`` follows the drawn record, so
``_rigid.bodies`` gives the operators the model's centre of mass on each body, and ``_rigid.commit`` carries
their moments back to the record centre of mass. Both depend on the pose alone: a Sim with a drawn centre of
mass and a plain Sim in the same pose see the same body points and velocities and get the same generalized
forces from the same loads. With body records the triple's step also reads each environment's record mass and
inertia (``_rigid.with_records``), and the operators move the bodies with them.
"""

from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim.coupling.wiring import _rigid
from neuron_sim.primitives.vector_math.reference import rotate
from neuron_sim.sim import Sim

NENV = 3
DT = 1e-3
XML = f'''<mujoco><option timestep="{DT}" gravity="0 0 0" integrator="Euler"/>
<worldbody><body name="crate" pos="0 0 1"><freejoint/><geom type="box" size=".05 .05 .05" mass="1"/></body>
</worldbody></mujoco>'''
COM = ((0.0, 0.04), (-0.03, 0.03), (0.0, 0.0))


def _posed(options=()):
    sim = Sim(XML, NENV, 'reference')
    if options:
        sim.attach(*options)
    angle = np.linspace(0.2, 1.0, NENV)
    qpos = np.zeros((NENV, 7), np.float32)
    qpos[:, :3] = [0.1, -0.2, 1.0]
    qpos[:, 3], qpos[:, 5] = np.cos(angle / 2), np.sin(angle / 2)
    qvel = np.tile(np.float32([0.3, -0.1, 0.2, 1.0, -2.0, 0.5]), (NENV, 1))
    sim.write(qpos=qpos, qvel=qvel)
    sim.forward()
    return sim


def _pair():
    return _posed(), _posed((ns.randomize.Options(com=COM),))


def test_plain_model_has_no_arm():
    plain, _ = _pair()
    assert _rigid._model_arm(plain._model, plain._data) is None


def test_drawn_record_moves_xipos():
    plain, drawn = _pair()
    assert np.abs(drawn._data.xipos[:, 1] - plain._data.xipos[:, 1]).max() > 1e-3


def test_bodies_follow_the_model_centre_of_mass():
    plain, drawn = _pair()
    data = drawn._data
    arm = _rigid._model_arm(drawn._model, data)
    ipos = np.broadcast_to(np.asarray(drawn._model.body_ipos, data.dtype), data.xpos.shape)
    assert_allclose(data.xipos + arm, data.xpos + rotate(ipos, data.xquat), atol=1e-6)
    seen, expected = _rigid.bodies(drawn._model, data), _rigid.bodies(plain._model, plain._data)
    assert_allclose(seen.xpos, expected.xpos, atol=1e-5)
    assert_allclose(seen.velocity, expected.velocity, atol=1e-5)
    assert_allclose(seen.omega, expected.omega, atol=1e-5)


def test_commit_carries_the_moment_to_the_record():
    plain, drawn = _pair()
    rng = np.random.default_rng(7)
    impulse = rng.uniform(-1, 1, plain._data.xipos.shape).astype(np.float32)
    angular = rng.uniform(-1, 1, plain._data.xipos.shape).astype(np.float32)
    expected = _rigid.commit(plain._model, plain._data, impulse, angular, DT)['qfrc_coupling']
    seen = _rigid.commit(drawn._model, drawn._data, impulse, angular, DT)['qfrc_coupling']
    assert_allclose(seen, expected, rtol=1e-4, atol=1e-4)


def test_com_pass_detection():
    from neuron_sim.io.randomization.randomize_com_entry.static import BINDING
    from neuron_sim.runtime import plan

    items = (plan.StepExtension(BINDING, 'replace_com_pos'),)
    assert _rigid._com_pass(SimpleNamespace(stat={plan.EXTENSION_KEY: items}))
    assert not _rigid._com_pass(SimpleNamespace(stat={}))


def test_record_ports():
    """The mass and inertia ports of the centre-of-mass pass: ``randomize_<name>`` for the randomize pass, the
    record names for ``ns.rigid.Options(body_override=...)``; none without a pass."""
    from neuron_sim.io.randomization.randomize_com_entry.static import BINDING as RANDOMIZE
    from neuron_sim.rigid.core.body_override_com_pos.static import BINDING as OVERRIDE
    from neuron_sim.runtime import plan

    assert _rigid.record_ports((plan.StepExtension(RANDOMIZE, 'replace_com_pos'),)) == (
        'randomize_body_mass', 'randomize_body_inertia')
    assert _rigid.record_ports((plan.StepExtension(OVERRIDE, 'replace_com_pos'),)) == ('body_mass', 'body_inertia')
    assert _rigid.record_ports(()) == ()


def test_with_records_adds_the_ports_once():
    from neuron_sim.coupling.wiring import _carried
    from neuron_sim.rigid.core.body_override_com_pos.static import BINDING as OVERRIDE
    from neuron_sim.runtime import plan

    initial = {'sph_position': np.zeros((NENV, 2, 3), np.float32)}
    item = _carried.extension('sph_cloth_body', _rigid.PHASE, initial, ('sph_position',), lambda m, d: d,
                              reads=_rigid.READS, writes=_rigid.WRITES)
    assert _rigid.with_records(item, ()) is item
    com = plan.StepExtension(OVERRIDE, 'replace_com_pos')
    added = _rigid.with_records(item, (com,))
    assert added.binding.reads == (*item.binding.reads, 'body_mass', 'body_inertia')
    assert added.implementation.binding == added.binding
    assert _rigid.with_records(added, (com,)) is added


def _triple(record_mass=None):
    """The sph-cloth-rigid link of tests.coupling.wiring.test_sph_cloth_body with its attachment on, next to
    ``ns.rigid.Options(body_override={'body_mass': record_mass})`` when given."""
    from tests.cloth.wiring.case import XML as SLIDE
    from tests.coupling.wiring.test_sph_cloth_body import NENV as COUNT
    from tests.coupling.wiring.test_sph_cloth_body import arrays

    given = arrays()
    given['active'] = np.ones((COUNT, 1), bool)
    sim = Sim(SLIDE, COUNT, 'reference')
    options = () if record_mass is None else (ns.rigid.Options(body_override={'body_mass': record_mass}),)
    sim.attach(*options, ns.coupling.Options(ns.coupling.Link('sph', 'cloth', 'rigid', **given)))
    return sim, given


def _record_mass():
    from tests.coupling.wiring.test_sph_cloth_body import NENV as COUNT

    mass = np.zeros((COUNT, 2), np.float32)
    mass[:, 1] = 50. * np.arange(1, COUNT + 1)
    return mass


def test_triple_step_reads_the_records():
    """Attached next to body records, the triple's step reads the record mass and inertia; without, it does not."""
    from neuron_sim.runtime import plan

    def step_reads(sim):
        return next(item.binding.reads for item in plan.declarations(sim._model)
                    if isinstance(item, plan.StepExtension) and item.binding.segment == 'sph_cloth_body')

    plain, _ = _triple()
    assert 'body_mass' not in step_reads(plain)
    recorded, _ = _triple(_record_mass())
    assert {'body_mass', 'body_inertia'} <= set(step_reads(recorded))
    assert _items_follow(recorded)


def _items_follow(sim):
    """The coupling handle keeps the items the attachment composed (the ones the model declares)."""
    from neuron_sim.runtime import plan

    declared = {id(item) for item in plan.declarations(sim._model)}
    return all(id(item) in declared for item in sim.solver('coupling')._items)


def test_triple_bodies_take_the_record_mass_and_inertia():
    sim, _ = _triple(_record_mass())
    sim.forward()
    body = _rigid.bodies(sim._model, sim._data)
    assert_allclose(body.mass, _record_mass())
    assert_allclose(body.inertia, sim._data.body_inertia)


def test_triple_step_moves_the_cloth_with_the_record_mass():
    """One step against the operator given the record masses; the model's mass gives another body motion. (The
    attachment spring-damper is explicit: in one step the cloth moves by the forces of the start of the step,
    which no body mass changes; the bodies take those forces through their mass.)"""
    from neuron_sim import ops
    from neuron_sim.coupling.wiring import cloth_rigid_coupling
    from tests.coupling.wiring.test_sph_cable_body import fluid_density

    sim, given = _triple(_record_mass())
    sim.forward()
    body = _rigid.bodies(sim._model, sim._data)
    sim.step()
    state = sim.solver('coupling').read()
    sph, cloth = given['sph'], given['cloth']
    parameters = {name: value for name, value in given.items() if name not in ('sph', 'cloth')}

    def expected(mass, inertia):
        return ops.reference('sph_cloth_body')(
            pos=sph['position'], vel=sph['velocity'], mass=sph['mass'],
            fluid_density=fluid_density(sph, given['smoothing_length']), valid=sph['valid'],
            node_pos=cloth['position'], node_vel=cloth['velocity'], node_mass=cloth['mass'], fixed=cloth['fixed'],
            dt=sim._data.dtype.type(sim._model.opt.timestep), xpos=body.xpos, xquat=body.xquat,
            body_velocity=body.velocity, omega=body.omega, body_mass=mass, inertia=inertia, body_fixed=body.fixed,
            **parameters)

    recorded = expected(_record_mass(), np.asarray(sim._data.body_inertia, np.float32))
    assert_allclose(state['cloth_velocity'], recorded['node_vel'], rtol=1e-5, atol=1e-6)
    model = expected(*cloth_rigid_coupling.bodies(sim._model, np.dtype(np.float32)))
    assert not np.allclose(model['body_velocity'], recorded['body_velocity'])
