"""Detection margin of the ellipsoid pair families, on the cpu reference and in the shared pair emitter.

Capsule against ellipsoid honours the pair's margin on every device. Two ellipsoids, and an ellipsoid
against a cylinder, need a zero margin and gap on every device. Sphere against ellipsoid runs EPA for a
center inside the ellipsoid, or within the CCD tolerance of its surface, with or without a margin.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout

FIELDS = ('cand_dist', 'cand_pos', 'cand_frame')
MARGIN = .02


def _model(first, second, margin):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
      <worldbody><body><freejoint/><geom name="first" {first}/></body>
        <body><freejoint/><geom name="second" {second}/></body></worldbody>
      <contact><pair geom1="first" geom2="second" margin="{margin}"/></contact></mujoco>''')


CAPSULE = 'type="capsule" size=".08 .32"'
ELLIPSOID = 'type="ellipsoid" size=".15 .10 .06"'
OTHER = 'type="ellipsoid" size=".08 .14 .06"'
SPHERE = 'type="sphere" size=".1"'
OVAL = 'type="ellipsoid" size=".5 .3 .2"'


def _states(mjm, offsets, dtype):
    states = []
    for offset in offsets:
        state = mujoco.MjData(mjm)
        state.qpos[7:10] = offset
        mujoco.mj_kinematics(mjm, state)
        mujoco.mj_collision(mjm, state)
        states.append(state)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(states), dtype)
    data.geom_xpos[:] = np.stack([state.geom_xpos for state in states]).astype(dtype)
    data.geom_xmat[:] = np.stack([state.geom_xmat for state in states]).reshape(data.geom_xmat.shape).astype(dtype)
    return model, data, states


def _slot(model, family):
    group = next(entry for entry in make_contact_layout(model).families if entry.name == family)
    return group.slots.start


# The ellipsoid's x extent .15 meets the capsule's radius .08: .24 is .01 apart, inside the .02 margin;
# .207 penetrates; .5 is far apart.
CAPSULE_OFFSETS = [(.24, 0, 0), (.207, .009, .11), (.5, 0, 0)]


def test_capsule_ellipsoid_margin_on_cpu():
    mjm = _model(CAPSULE, ELLIPSOID, MARGIN)
    model, data, states = _states(mjm, CAPSULE_OFFSETS, np.float64)
    result = run_segment(model, data, 'narrowphase_capsule_ellipsoid', device='reference')
    slot = _slot(model, 'capsule_ellipsoid')
    assert [state.ncon for state in states] == [1, 1, 0]
    for env, state in enumerate(states):
        if not state.ncon:
            assert result.cand_dist[env, slot] >= CONTACT_INACTIVE_DIST
            continue
        contact = state.contact[0]
        np.testing.assert_allclose(result.cand_dist[env, slot], contact.dist, atol=1e-6)
        np.testing.assert_allclose(result.cand_pos[env, slot], contact.pos, atol=1e-6)
        np.testing.assert_allclose(result.cand_frame[env, slot, 0], contact.frame[:3], atol=1e-6)
    assert 0 < result.cand_dist[0, slot] < MARGIN


@pytest.mark.simulator
def test_capsule_ellipsoid_margin_on_the_simulator():
    mjm = _model(CAPSULE, ELLIPSOID, MARGIN)
    model, data, _ = _states(mjm, CAPSULE_OFFSETS, np.float32)
    want = run_segment(model, data, 'narrowphase_capsule_ellipsoid', device='reference')
    got = run_segment(model, data, 'narrowphase_capsule_ellipsoid', device='sim')
    slot = _slot(model, 'capsule_ellipsoid')
    for name in FIELDS:
        np.testing.assert_allclose(getattr(got, name)[:, slot], getattr(want, name)[:, slot], atol=2e-5,
                                   err_msg=name)
    assert 0 < got.cand_dist[0, slot] < MARGIN


def test_ellipsoid_pair_margin_is_refused_on_cpu():
    mjm = _model(ELLIPSOID, OTHER, MARGIN)
    model, data, _ = _states(mjm, [(.213, .038, -.014)], np.float64)
    with pytest.raises(NotImplementedError, match='ellipsoid_ellipsoid requires zero margin and gap'):
        run_segment(model, data, 'narrowphase_ellipsoid_ellipsoid', device='reference')


@pytest.mark.simulator
def test_ellipsoid_pair_margin_is_refused_by_the_emitter():
    from neuron_sim.contact.narrowphase import seven_family_dispatch as dispatch

    model = loader.put_model(_model(ELLIPSOID, OTHER, MARGIN))
    with pytest.raises(NotImplementedError, match='ellipsoid_ellipsoid requires zero margin and gap'):
        dispatch.build(model, 1, family='ellipsoid_ellipsoid')


@pytest.mark.parametrize('margin', [0., MARGIN])
def test_sphere_center_inside_ellipsoid_with_margin(margin):
    """A deep center runs zero-margin EPA, so the margin does not change the contact."""
    offsets = [(.3, .05, 0), (.45, .02, .01)]
    plain = _states(_model(SPHERE, OVAL, 0.), offsets, np.float64)
    model, data, states = _states(_model(SPHERE, OVAL, margin), offsets, np.float64)
    want = run_segment(*plain[:2], 'narrowphase_sphere_ellipsoid', device='reference')
    got = run_segment(model, data, 'narrowphase_sphere_ellipsoid', device='reference')
    slot = _slot(model, 'sphere_ellipsoid')
    assert all(state.ncon == 1 for state in states)
    assert np.all(got.cand_dist[:, slot] < 0)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(got, name)[:, slot], getattr(want, name)[:, slot], err_msg=name)


@pytest.mark.parametrize('margin', [0., MARGIN])
def test_sphere_center_on_ellipsoid_surface(margin):
    """A center on the surface is not strictly inside; the shallow query hands it to EPA.

    That EPA runs at zero margin with or without one (see test_sphere_center_inside_ellipsoid_with_margin), so
    the contact is MuJoCo's zero-margin one. MuJoCo itself runs EPA on the shapes inflated by the margin: the
    exact depth is the same (the sphere's radius, 0.1), but the iteration-limited EPA stops on another polytope,
    so its distance differs from the zero-margin one by about 1e-4 and its normal by a few hundredths here.
    """
    mjm = _model(SPHERE, OVAL, margin)
    model, data, states = _states(mjm, [(-.5, 0, 0)], np.float64)
    _, _, plain = _states(_model(SPHERE, OVAL, 0.), [(-.5, 0, 0)], np.float64)
    result = run_segment(model, data, 'narrowphase_sphere_ellipsoid', device='reference')
    slot = _slot(model, 'sphere_ellipsoid')
    contact, = plain[0].contact
    np.testing.assert_allclose(result.cand_dist[0, slot], contact.dist, atol=1e-5)
    np.testing.assert_allclose(result.cand_pos[0, slot], contact.pos, atol=1e-5)
    np.testing.assert_allclose(result.cand_frame[0, slot, 0], contact.frame[:3], atol=1e-5)
    inflated, = states[0].contact
    np.testing.assert_allclose(result.cand_dist[0, slot], inflated.dist, atol=2e-4)
    assert result.cand_dist[0, slot] < -.05


def _near_surface(x, y, gap=5e-7):
    """The ellipsoid offset that puts the sphere's center ``gap`` outside OVAL's surface above (x, y)."""
    axes = np.array([.5, .3, .2])
    surface = np.array([x, y, axes[2] * np.sqrt(1 - (x / axes[0]) ** 2 - (y / axes[1]) ** 2)])
    normal = surface / axes ** 2
    return tuple(-(surface + gap * normal / np.linalg.norm(normal)))


# Ellipsoid offsets that put the sphere's center just outside the surface, within ccd_tolerance (1e-6):
# past the +x tip and just beside the +z tip. The last center is clearly apart, as a control.
# The second center is off the z axis on purpose: exactly on it the pose is mirror symmetric in x, the EPA
# polytope has two mirror nearest faces whose distances tie to rounding, and float32 and float64 runs pick
# opposite ones (contact x of +3.6e-4 or -3.6e-4, normal x of -8.4e-3 or +8.4e-3), a tie and not an error.
# MuJoCo's own pick there is rounding too: +3.6e-4 at zero margin, -4.4e-4 with a .02 margin, and a 1e-9 shift
# of the sphere in x moves it to -4.9e-4. test_sphere_center_on_z_tip_matches_mujoco_in_float64 checks that
# the cpu EPA follows MuJoCo's ties at MuJoCo's precision.
NEAR_OFFSETS = [(-.5 - 5e-7, 0, 0), _near_surface(.01, .005), (-.65, 0, 0)]
Z_TIP = (0, 0, -.2 - 5e-7)


def test_sphere_center_on_z_tip_matches_mujoco_in_float64():
    """On the mirror symmetric +z tip pose the EPA faces tie; in float64 cpu breaks the ties as MuJoCo does."""
    model, data, states = _states(_model(SPHERE, OVAL, 0.), [Z_TIP], np.float64)
    result = run_segment(model, data, 'narrowphase_sphere_ellipsoid', device='reference')
    slot = _slot(model, 'sphere_ellipsoid')
    contact, = states[0].contact
    np.testing.assert_allclose(result.cand_dist[0, slot], contact.dist, atol=1e-6)
    np.testing.assert_allclose(result.cand_pos[0, slot], contact.pos, atol=1e-6)
    np.testing.assert_allclose(result.cand_frame[0, slot], contact.frame.reshape(3, 3), atol=1e-6)


@pytest.mark.simulator
@pytest.mark.parametrize('margin', [0., MARGIN])
def test_sphere_center_near_ellipsoid_surface_on_the_simulator(margin):
    """A center within ccd_tolerance outside the surface makes a deep contact on the device too.

    The shallow query does not cover such a center, so the device takes the EPA record, as cpu does. That
    EPA runs at zero margin with or without one, so the contact is MuJoCo's zero-margin one; MuJoCo's own
    EPA on the margin-inflated shapes has the same depth to about 1e-4 but stops on another polytope (see
    test_sphere_center_on_ellipsoid_surface).
    """
    mjm = _model(SPHERE, OVAL, margin)
    model, data, states = _states(mjm, NEAR_OFFSETS, np.float32)
    _, _, plain = _states(_model(SPHERE, OVAL, 0.), NEAR_OFFSETS, np.float64)
    assert [state.ncon for state in states] == [1, 1, 0]
    want = run_segment(model, data, 'narrowphase_sphere_ellipsoid', device='reference')
    got = run_segment(model, data, 'narrowphase_sphere_ellipsoid', device='sim')
    slot = _slot(model, 'sphere_ellipsoid')
    for result in (want, got):
        np.testing.assert_array_equal(result.cand_dist[:, slot] < 0, [True, True, False])
        assert np.all(result.cand_dist[:2, slot] < -.05)
    for name in FIELDS:
        np.testing.assert_allclose(getattr(got, name)[:, slot], getattr(want, name)[:, slot], atol=2e-5,
                                   err_msg=name)
    for env in (0, 1):
        contact, = plain[env].contact
        np.testing.assert_allclose(got.cand_dist[env, slot], contact.dist, atol=1e-4)
        np.testing.assert_allclose(got.cand_frame[env, slot, 0], contact.frame[:3], atol=1e-4)
        inflated, = states[env].contact
        np.testing.assert_allclose(got.cand_dist[env, slot], inflated.dist, atol=2e-4)
