"""Convex contact kernels at the hull size a gripper needs: two 24-vertex finger meshes, a cube and a floor.

Each finger is a chamfered octagonal prism: three z-layers of a regular octagon stretched to half-sizes
.01 x .005, the outer two layers scaled by .8 so that all 24 vertices lie on the convex hull. The fingers
slide along y under position actuators and start pressed .001 into the sides of a .05 cube that rests on
the floor. GRIPPER_XML is a complete model, also stepped by the whole-step tests.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout

FINGER_MESH = '''
        .008 .00165685 -.025   .00331371 .004 -.025   -.00331371 .004 -.025   -.008 .00165685 -.025
        -.008 -.00165685 -.025   -.00331371 -.004 -.025   .00331371 -.004 -.025   .008 -.00165685 -.025
        .01 .00207107 0   .00414214 .005 0   -.00414214 .005 0   -.01 .00207107 0
        -.01 -.00207107 0   -.00414214 -.005 0   .00414214 -.005 0   .01 -.00207107 0
        .008 .00165685 .025   .00331371 .004 .025   -.00331371 .004 .025   -.008 .00165685 .025
        -.008 -.00165685 .025   -.00331371 -.004 .025   .00331371 -.004 .025   .008 -.00165685 .025'''

GRIPPER_XML = f'''<mujoco model="gripper">
  <compiler autolimits="true"/>
  <asset>
    <mesh name="finger" vertex="{FINGER_MESH}"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size=".5 .5 .05"/>
    <body name="cube" pos="0 0 .025">
      <freejoint/>
      <geom name="cube" type="box" size=".025 .025 .025"/>
    </body>
    <body name="left" pos="0 -.029 .03">
      <joint name="left" type="slide" axis="0 1 0" range="-.01 .02" damping="2"/>
      <geom name="finger_left" type="mesh" mesh="finger"/>
    </body>
    <body name="right" pos="0 .029 .03">
      <joint name="right" type="slide" axis="0 -1 0" range="-.01 .02" damping="2"/>
      <geom name="finger_right" type="mesh" mesh="finger"/>
    </body>
  </worldbody>
  <actuator>
    <position name="left" joint="left" kp="50" ctrlrange="-.01 .02"/>
    <position name="right" joint="right" kp="50" ctrlrange="-.01 .02"/>
  </actuator>
</mujoco>'''

# The same gripper with a free capsule above the cube, for the capsule/convex family.
ROD = '''    <body name="rod" pos="0 0 .075">
      <freejoint/>
      <geom name="rod" type="capsule" size=".008 .03" euler="0 90 0"/>
    </body>
'''
GRIPPER_CAPSULE_XML = GRIPPER_XML.replace('  </worldbody>', ROD + '  </worldbody>')

FINGERS = ('finger_left', 'finger_right')
OVERLAP = .001
SCENES = {
    'narrowphase_convex_convex': ('convex_convex', GRIPPER_XML),
    'narrowphase_plane_convex': ('plane_convex', GRIPPER_XML),
    'narrowphase_capsule_convex': ('capsule_convex', GRIPPER_CAPSULE_XML),
}


def finger_vertices():
    """The 24 finger mesh vertices, in the order GRIPPER_XML lists them, as a (24, 3) array."""
    return np.array(FINGER_MESH.split(), float).reshape(24, 3)


def _geom(mjm, name):
    return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)


def _family_geoms(model, family):
    layout = make_contact_layout(model)
    entry = next(item for item in layout.families if item.name == family)
    return {int(geom) for pair in layout.pair_geom[entry.pairs] for geom in pair}


def _kernel(segment, group):
    from tests.support import kernel_contract_checks as _testing

    family, xml = SCENES[segment]
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm)
    assert {_geom(mjm, name) for name in FINGERS} <= _family_geoms(model, family)
    return _testing._module(segment).build(model, group)


def test_finger_hull_keeps_every_vertex():
    mjm = mujoco.MjModel.from_xml_string(GRIPPER_XML)
    mesh = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_MESH, 'finger')
    assert mjm.mesh_vertnum[mesh] == 24
    assert mjm.mesh_graphadr[mesh] >= 0 and int(mjm.mesh_graph[mjm.mesh_graphadr[mesh]]) == 24
    start = mjm.mesh_vertadr[mesh]
    stored = mjm.mesh_vert[start:start + 24]
    np.testing.assert_allclose(np.sort(np.linalg.norm(stored, axis=1)),
                               np.sort(np.linalg.norm(finger_vertices(), axis=1)), atol=1e-6)


def test_fingers_start_pressed_into_cube():
    mjm = mujoco.MjModel.from_xml_string(GRIPPER_XML)
    data = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, data)
    contact = data.contact
    geoms = {tuple(sorted(pair)) for pair in contact.geom}
    cube, floor = _geom(mjm, 'cube'), _geom(mjm, 'floor')
    for name in FINGERS:
        finger = _geom(mjm, name)
        assert tuple(sorted((floor, finger))) not in geoms, name
        touching = (np.sort(contact.geom, axis=1) == sorted((cube, finger))).all(axis=1)
        assert touching.any(), name
        np.testing.assert_allclose(contact.dist[touching].min(), -OVERLAP, atol=1e-4, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
@pytest.mark.parametrize('segment', SCENES)
def test_capacity(segment, group):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    kernel = _kernel(segment, group)
    report = _testing.instruction_report(kernel)
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY, report


@pytest.mark.compiled
@pytest.mark.parametrize('group', [1, 2])
@pytest.mark.parametrize('segment', SCENES)
def test_compiles(segment, group):
    assert _kernel(segment, group).compile()['seconds'] > 0
