"""Deformable handles: the attach= entries of a body and the gaps between attached points and their tie points.

An FEM beam on the cpu has its far end tied to a free box (and, in one scene, its near end to a second box).
Right after the build every tie point sits on its node; moving or turning a box opens the gaps by the motion of
the tie points, once a kinematics pass has seen the new box pose."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import deformables as nd
from neuron_sim.errors import InvalidTypeError, NotBuiltError

CRATE = (0.25, 0.0, 0.5)
BLOCK = (-0.25, 0.0, 0.5)


def _far_end(points):
    return points[:, 0] >= points[:, 0].max() - 1e-6


def _near_end(points):
    return points[:, 0] <= points[:, 0].min() + 1e-6


def _scene(attach=None, second=False):
    """A beam 0.4 m long along x, a free box at each end (the second one when ``second``), no ground."""
    scene = ns.Scene(dt=1e-3)
    crate = scene.add_box((0.1, 0.1, 0.1), name="crate", pos=CRATE, mass=2.0)
    block = scene.add_box((0.1, 0.1, 0.1), name="block", pos=BLOCK, mass=2.0) if second else None
    keywords = {} if attach is None else {"attach": attach}
    beam = scene.add_deformable("fem", nd.Box((0.4, 0.1, 0.1)), name="beam", resolution=0.05,
                                material=nd.FemElastic(youngs_modulus=2e5), pos=(0.0, 0.0, 0.5), **keywords)
    return scene, crate, block, beam


def _rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------------------------------------ unbound

def test_attachments_work_on_an_unbound_handle():
    _, _, _, beam = _scene(attach=[(_far_end, "crate")])
    assert not beam.bound
    (mask, name), = beam.attachments
    assert name == "crate"
    assert mask.dtype == np.bool_ and mask.shape == (beam.count,)
    assert_array_equal(mask, _far_end(beam.rest_positions))
    assert mask.any()


def test_attachments_are_copies_in_the_order_given():
    _, _, _, beam = _scene(attach=[(_far_end, "crate"), (_near_end, "block")], second=True)
    assert [name for _, name in beam.attachments] == ["crate", "block"]
    beam.attachments[0][0][:] = False
    assert beam.attachments[0][0].any()


def test_a_body_without_attach_has_no_attachments():
    _, _, _, beam = _scene()
    assert beam.attachments == ()


def test_attachment_gaps_need_the_build():
    _, _, _, beam = _scene(attach=[(_far_end, "crate")])
    with pytest.raises(NotBuiltError, match="'beam' is not built"):
        beam.attachment_gaps()


# ------------------------------------------------------------------------------------------------ built

def test_gaps_are_zero_right_after_the_build():
    scene, _, _, beam = _scene(attach=[(_far_end, "crate")])
    sim = scene.build(nenv=2, device="cpu")
    gaps, = beam.attachment_gaps()
    k = int(beam.attachments[0][0].sum())
    assert gaps.shape == (2, k) and gaps.dtype == sim.dtype
    assert_allclose(gaps, 0.0, atol=1e-6)


def test_moving_the_body_opens_every_gap_by_the_displacement():
    scene, crate, _, beam = _scene(attach=[(_far_end, "crate")])
    sim = scene.build(nenv=2, device="cpu")
    shift = np.array([0.03, -0.04, 0.0])                            # 0.05 m
    crate.set_pos(np.asarray(CRATE) + shift)
    sim.forward()
    gaps, = beam.attachment_gaps()
    assert_allclose(gaps, np.linalg.norm(shift), atol=1e-5)


def test_turning_the_body_moves_the_tie_points_with_it():
    scene, crate, _, beam = _scene(attach=[(_far_end, "crate")])
    sim = scene.build(nenv=1, device="cpu")
    mask = beam.attachments[0][0]
    rest = beam.rest_positions[mask]
    angle = np.pi / 2
    crate.set_quat((np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)))
    sim.forward()
    centre = np.asarray(CRATE)
    tie = centre + (rest - centre) @ _rotation_z(angle).T
    nodes = beam.get_positions()[0][mask]
    gaps, = beam.attachment_gaps()
    assert_allclose(gaps[0], np.linalg.norm(nodes - tie, axis=-1), atol=1e-5)
    assert gaps.max() > 0.01


def test_refresh_runs_the_kinematics_first():
    scene, crate, _, beam = _scene(attach=[(_far_end, "crate")])
    sim = scene.build(nenv=1, device="cpu")
    shift = np.array([0.0, 0.0, 0.02])
    crate.set_pos(np.asarray(CRATE) + shift)
    stale, = beam.attachment_gaps()                                 # the poses of the last kinematics pass
    assert_allclose(stale, 0.0, atol=1e-6)
    fresh, = beam.attachment_gaps(refresh=True)
    assert_allclose(fresh, 0.02, atol=1e-5)
    assert fresh.dtype == sim.dtype


def test_refresh_must_be_a_bool():
    scene, _, _, beam = _scene(attach=[(_far_end, "crate")])
    scene.build(nenv=1, device="cpu")
    with pytest.raises(InvalidTypeError, match="refresh"):
        beam.attachment_gaps(refresh="yes")


def test_env_ids_select_and_order_the_rows():
    scene, crate, _, beam = _scene(attach=[(_far_end, "crate")])
    sim = scene.build(nenv=3, device="cpu")
    shift = np.array([0.05, 0.0, 0.0])
    crate.set_pos(np.asarray(CRATE) + shift, env_ids=[1])
    sim.forward()
    gaps, = beam.attachment_gaps(env_ids=[1, 0])
    k = int(beam.attachments[0][0].sum())
    assert gaps.shape == (2, k)
    assert_allclose(gaps[0], 0.05, atol=1e-5)
    assert_allclose(gaps[1], 0.0, atol=1e-6)


def test_one_array_per_entry_in_order():
    scene, crate, _, beam = _scene(attach=[(_far_end, "crate"), (_near_end, "block")], second=True)
    sim = scene.build(nenv=1, device="cpu")
    crate.set_pos(np.asarray(CRATE) + (0.0, 0.03, 0.0))
    sim.forward()
    far, near = beam.attachment_gaps()
    assert far.shape == (1, int(_far_end(beam.rest_positions).sum()))
    assert near.shape == (1, int(_near_end(beam.rest_positions).sum()))
    assert_allclose(far, 0.03, atol=1e-5)
    assert_allclose(near, 0.0, atol=1e-6)


def test_a_body_without_attach_has_no_gaps():
    scene, _, _, beam = _scene()
    scene.build(nenv=1, device="cpu")
    assert beam.attachment_gaps() == ()
    assert beam.attachment_gaps(refresh=True) == ()
