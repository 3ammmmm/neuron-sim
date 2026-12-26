"""nonconvex_contacts with an analytic cone: the cone carrier collides as a cone, not as its box, on every device."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.contact.wiring import _state, nonconvex_mesh
from neuron_sim.sim import Sim

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import surface, text  # noqa: E402

CONTACT = ('ncon', 'contact_cand', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')
# The box (geom 0) carries a cone of radius .3 and height .6, apex up. The decomposed mesh sits far away.
# Both ball centers touch the box (a top corner, a side face) and stay clear of the cone.
CLEAR_OF_THE_CONE = [(.35, .35, .45), (.5, 0, 0)]
# The ball sits on the apex: it touches the cone.
ON_THE_APEX = [(0, 0, .5)]


def scene(cone=True):
    vertices, faces = surface('groove')
    numeric = '<custom><numeric name="neuron_sim_cones" data="0 3"/></custom>' if cone else ''
    return f'''<mujoco>{numeric}<asset><mesh name="part" vertex="{text(vertices)}" face="{text(faces)}"/></asset>
    <worldbody><geom name="carrier" type="box" size=".3 .3 .3"/>
      <geom name="solid" type="mesh" mesh="part" pos="5 5 0"/>
      <body><freejoint/><geom name="ball" type="sphere" size=".25"/></body></worldbody></mujoco>'''


def later_scene(numeric=True):
    """The mesh comes first (MJCF geom 0) and the carrier sits in a later body (MJCF geom 1).

    The decomposition adds the extra mesh pieces to the world body, so the carrier's model geom id is
    larger than its MJCF id; the cone is still named by the MJCF id.
    """
    vertices, faces = surface('groove')
    cones = '<custom><numeric name="neuron_sim_cones" data="1 3"/></custom>' if numeric else ''
    return f'''<mujoco>{cones}<asset><mesh name="part" vertex="{text(vertices)}" face="{text(faces)}"/></asset>
    <worldbody><geom name="solid" type="mesh" mesh="part" pos="5 5 0"/>
      <body><geom name="carrier" type="box" size=".3 .3 .3"/></body>
      <body><freejoint/><geom name="ball" type="sphere" size=".25"/></body></worldbody></mujoco>'''


def _contacts(source, poses, device='cpu', cones=(), carrier=0):
    sim = Sim(source, len(poses), device, options=(ns.contact.Options(nonconvex=True, cones=cones),))
    pieces = np.flatnonzero(sim._model.geom_source == carrier)
    assert pieces.size == 1
    if carrier:
        assert pieces[0] > carrier, 'the carrier must sit at a larger id in the decomposed model'
    qpos = sim.read('qpos')['qpos']
    qpos[:, :3] = poses
    qpos[:, 3:7] = (1, 0, 0, 0)
    sim.write(qpos=qpos)
    sim.forward()
    result = _state.raw(sim, *CONTACT)
    # the step stores piece ids; name the contacts by MJCF geom id, as sim.read reports them
    result['contact_geom'] = nonconvex_mesh.source_geoms(sim._model, result['contact_geom'])
    return result


def _carrier_contacts(result, carrier=0):
    """Per environment, the number of active contacts that involve the carrier (MJCF geom ``carrier``).

    Contacts sit in fixed slots, one per candidate, so active ones are found by ``contact_cand >= 0``
    over every slot, not by a prefix of ``ncon`` slots.
    """
    counts = []
    for env in range(len(result['ncon'])):
        live = (result['contact_cand'][env] >= 0) & (result['contact_dist'][env] < 0)
        touches = np.any(result['contact_geom'][env] == carrier, axis=-1)
        counts.append(int(np.sum(live & touches)))
    return counts


def test_box_without_a_cone_touches_the_ball():
    assert _carrier_contacts(_contacts(scene(cone=False), CLEAR_OF_THE_CONE)) == [1, 1]


def test_cone_carrier_collides_as_a_cone_on_cpu():
    assert _carrier_contacts(_contacts(scene(), CLEAR_OF_THE_CONE)) == [0, 0]
    assert _carrier_contacts(_contacts(scene(), ON_THE_APEX)) == [1]


def test_box_after_the_mesh_without_a_cone_touches_the_ball():
    result = _contacts(later_scene(numeric=False), CLEAR_OF_THE_CONE, carrier=1)
    assert _carrier_contacts(result, carrier=1) == [1, 1]


@pytest.mark.parametrize('how', ['numeric', 'options'])
def test_cone_carrier_after_the_mesh_is_named_by_its_mjcf_id(how):
    """Cone ids are MJCF geom ids on a nonconvex Sim, for the numeric and for Options(cones=...)."""
    source = later_scene(numeric=how == 'numeric')
    cones = () if how == 'numeric' else (ns.contact.Cone(1, .3, .6, 3),)
    assert _carrier_contacts(_contacts(source, CLEAR_OF_THE_CONE, cones=cones, carrier=1), carrier=1) == [0, 0]
    result = _contacts(source, ON_THE_APEX, cones=cones, carrier=1)
    assert _carrier_contacts(result, carrier=1) == [1]
    geoms = result['contact_geom'][0][result['contact_cand'][0] >= 0]
    assert {1, 2} in [set(map(int, pair)) for pair in geoms]


def test_cone_on_a_decomposed_mesh_is_refused():
    with pytest.raises(ValueError, match='cone'):
        _contacts(later_scene(numeric=False), ON_THE_APEX, cones=(ns.contact.Cone(0, .3, .6, 3),), carrier=1)


@pytest.mark.simulator
def test_cone_carrier_matches_between_cpu_and_simulator():
    poses = CLEAR_OF_THE_CONE + ON_THE_APEX
    want = _contacts(scene(), poses)
    got = _contacts(scene(), poses, 'simulator')
    np.testing.assert_array_equal(got['ncon'], want['ncon'])
    np.testing.assert_array_equal(got['contact_cand'], want['contact_cand'])
    for env in range(len(want['ncon'])):
        rows = want['contact_cand'][env] >= 0
        np.testing.assert_array_equal(got['contact_geom'][env, rows], want['contact_geom'][env, rows])
        for name in ('contact_dist', 'contact_pos', 'contact_frame'):
            np.testing.assert_allclose(got[name][env, rows], want[name][env, rows], atol=1e-4, err_msg=name)
    assert _carrier_contacts(got) == [0, 0, 1]
