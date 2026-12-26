"""cable_rigid_slider switched on in the cable-rigid link, against the reference on the same state."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step
from neuron_sim.coupling.solver import Link, Options
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim
from tests.chip.coupling.test_cable_rigid_step import MATERIALS, XML, _target
from tests.coupling.wiring.test_cable_rigid_heat import _sim
from tests.coupling.wiring.test_cloth_rigid_coupling import record
from tests.support.cases import cable_rigid_sequence as sequence


def slider(count):
    return dict(arc_length=np.full((count, 1), .25, np.float32), body_id=np.array([1]),
                anchor=np.zeros((1, 3), np.float32), body_inv_mass=np.array([0, 1, 0], np.float32),
                inv_inertia=np.eye(3, dtype=np.float32) * np.array([0, 1, 0], np.float32)[:, None, None])


def test_cable_rigid_slider(monkeypatch):
    calls, original = record(monkeypatch, 'cable_rigid_slider')
    table = slider(3)
    # Body 1 turns on a z hinge through its centre of mass: a slider anchored at the centre of mass pushes
    # through the hinge axis and has no moment about it (zero generalized force). Anchored off the axis, its
    # in-plane push turns the body, so qfrc_coupling differs from the link without the slider.
    table['anchor'] = np.array([[.25, 0., 0.]], np.float32)
    plain = _sim(3)
    sliding = _sim(3, slider=table)
    plain.step()
    sliding.step()
    (args, kwargs), = calls
    expected = original(*args, **kwargs)
    actual = sliding.solver('coupling').read('slider_arc_length', 'qfrc_coupling')
    assert_array_equal(actual['slider_arc_length'], expected.arc_length)
    assert not np.array_equal(actual['qfrc_coupling'], plain.solver('coupling').read('qfrc_coupling')['qfrc_coupling'])
    sliding.solver('coupling').reset()
    assert_array_equal(sliding.solver('coupling').read('slider_arc_length')['slider_arc_length'],
                       table['arc_length'])
    assert cable_rigid_step._SLIDER in sliding._model.stat


def _recorded_sim(count, table):
    """The link of ``_sim`` with the slider, next to per-environment body records that double every body's mass
    (``ns.randomize.mass``): the inertia doubles with it and the centres of mass stay where they are."""
    data = sequence.inputs(count, False, 5)
    target = _target(loader.put_model(loader.compile_source(XML)), next(sequence.frames(data)), 0)
    mounts = tuple(cable_rigid_step.EndpointBinding(int(identity), 5, link + 1, tuple(data['anchor'][0, link]),
                                                    coordinate=float(data['coordinate'][0, link]))
                   for link, identity in enumerate(data['connection_id'][0]))
    sim = Sim(XML, count, 'reference')
    sim.attach(ns.rigid.Options(body_override=True),
               Options(Link('cable', 'rigid', target=target, bindings=MATERIALS, endpoints=mounts,
                            link_stiffness=data['stiffness'] / 4, link_damping=data['damping']), slider=table))
    ns.randomize.mass(sim, (2.0, 2.0))
    sim.write(qpos=data['phase'], qvel=data['spin'])
    sim.solver('coupling').write(target=target, endpoints=mounts, speed=-.125, link_rest_length=.375)
    return sim


def test_cable_rigid_slider_follows_the_body_records(monkeypatch):
    """With every mass doubled by the records, the slider sees half the table's inverse mass and inertia of the
    body it rides on; zero entries stay zero and the anchor, measured from an unmoved centre of mass, stays."""
    calls, _ = record(monkeypatch, 'cable_rigid_slider')
    table = slider(3)
    sim = _recorded_sim(3, table)
    sim.step()
    (args, _), = calls
    body_inv_mass, inv_inertia, anchor = args[8], args[9], args[11]
    assert_allclose(body_inv_mass, np.broadcast_to(table['body_inv_mass'] / 2, (3, 3)), rtol=1e-6)
    assert_allclose(inv_inertia, np.broadcast_to(table['inv_inertia'] / 2, (3, 3, 3, 3)), rtol=1e-6, atol=1e-7)
    assert_allclose(anchor, np.zeros((3, 1, 3)), atol=1e-7)
