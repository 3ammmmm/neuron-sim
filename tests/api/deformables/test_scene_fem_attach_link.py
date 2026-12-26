"""The FEM-rigid link that ``Scene.add_deformable("fem", ..., attach=...)`` builds, on the cpu: it needs no
actuators (its load goes to ``qfrc_coupling``, not ``qfrc_actuator``), and its anchors stay on the body when a
randomized centre of mass moves ``xipos``."""

import numpy as np
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import deformables as nd

CRATE = (0.25, 0.0, 0.5)


def _far_end(points):
    return points[:, 0] >= points[:, 0].max() - 1e-6


def _scene():
    """A plane, a free box with no actuator, and an FEM beam whose far end is tied to the box."""
    scene = ns.Scene(dt=1e-3)
    scene.add_plane()
    crate = scene.add_box((0.1, 0.1, 0.1), name="crate", pos=CRATE, mass=2.0)
    beam = scene.add_deformable("fem", nd.Box((0.4, 0.1, 0.1)), name="beam", resolution=0.05,
                                material=nd.FemElastic(youngs_modulus=2e5), pos=(0.0, 0.0, 0.5),
                                attach=[(_far_end, "crate")])
    return scene, crate, beam


def test_a_free_box_and_an_attached_fem_body_build_and_step_without_actuators():
    scene, crate, beam = _scene()
    sim = scene.build(nenv=2, device="cpu")
    assert sim.mjmodel.nu == 0
    start = crate.get_qpos()
    scene.step(10)
    assert np.isfinite(beam.get_positions()).all()
    assert np.all(crate.get_qpos()[:, 2] < start[:, 2])                 # the box falls with the beam
    loads = sim.read("qfrc_actuator", "qfrc_coupling")
    assert_allclose(loads["qfrc_actuator"], 0.0)                        # no drive, so no actuator force
    assert np.any(loads["qfrc_coupling"] != 0)                          # the beam's pull on the box
    gaps, = beam.attachment_gaps(refresh=True)
    assert gaps.max() < 5e-3


def test_a_randomized_centre_of_mass_keeps_the_anchors_on_the_body():
    scene, _, beam = _scene()
    scene.add_options(ns.randomize.Options(com=(0.02, 0.03), bodies=["crate"]))
    scene.build(nenv=2, device="cpu")
    gaps, = beam.attachment_gaps(refresh=True)
    assert_allclose(gaps, 0.0, atol=1e-6)                               # the tie points at the build
    scene.step(20)
    gaps, = beam.attachment_gaps(refresh=True)
    assert gaps.max() < 5e-3                                            # not pulled 0.03-0.05 m off by the draw
