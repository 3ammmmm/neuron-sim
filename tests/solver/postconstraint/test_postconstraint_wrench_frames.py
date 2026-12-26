from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.postconstraint.postconstraint_wrench_frames import Point, Port, build, validate

SCENE = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <geom type="plane" size="2 2 .1"/>
    <body name="base" pos="0 0 .1">
      <joint type="hinge"/><geom size=".11" pos=".1 0 0"/>
      <body name="bridge" pos=".3 0 0">
        <geom size=".12" pos="0 .1 0"/>
        <body name="tip" pos="0 .4 0">
          <joint type="slide"/><geom size=".13" pos=".2 0 0"/>
          <site name="a" pos=".1 .2 .3"/><site name="b" pos="-.2 .1 .4"/>
        </body>
        <body name="sibling" pos="-.4 .2 0">
          <geom size=".14" pos="0 .2 0"/><site name="c" pos=".3 .1 0"/>
        </body>
      </body>
    </body>
    <body name="other" pos="1 0 .1">
      <freejoint/><geom size=".15" pos="0 -.1 0"/><site name="d" pos="0 .3 .1"/>
    </body>
  </worldbody>
  <equality>
    <connect site1="a" site2="c"/>
    <weld body1="tip" body2="other" anchor=".2 .3 .4"/>
  </equality>
  <tendon><spatial><site site="b"/><site site="c"/><site site="d"/></spatial></tendon>
</mujoco>
"""


@pytest.fixture(scope='module')
def bound():
    scene = mujoco.MjModel.from_xml_string(SCENE)
    model = loader.put_model(scene)
    return scene, model, build(model)


@pytest.mark.simulator
@pytest.mark.parametrize(('child', 'parent', 'root'), [
    ('tip', 'bridge', 'base'), ('sibling', 'bridge', 'base'), ('bridge', 'base', 'base'),
    ('base', 'world', 'base'), ('other', 'world', 'other'),
])
def test_transfer(bound, child, parent, root):
    scene, _, frames = bound
    assert len(frames.transfers) == scene.nbody - 1
    index = scene.body(child).id
    edge, = (edge for edge in frames.transfers if edge.read.body == index)
    assert edge.read == Port('cfrc_int', index, 'torque:force')
    assert edge.target == Port('cfrc_int', scene.body(parent).id, 'torque:force')
    assert edge.reference == Point('subtree_com', scene.body(root).id)
    assert edge.shifts == 0


@pytest.mark.simulator
def test_user_loads(bound):
    scene, model, frames = bound
    validate(model, frames)
    assert frames.axes == 'world'
    data = mujoco.MjData(scene)
    mujoco.mj_forward(scene, data)
    assert scene.body('bridge').jntnum == 0
    users = [load for load in frames.applications if load.source == 'user']
    assert len(users) == scene.nbody - 1
    for body, (read, load) in enumerate(zip(frames.reads, users, strict=True), 1):
        assert read == Port('xfrc_applied', body, 'force:torque')
        assert load.indices == (body,)
        assert load.point_fields == ('xipos',)
        assert load.target.body == body
        assert np.any(data.xpos[body] != data.xipos[body])
        if body != scene.body('other').id:
            assert np.any(data.xipos[body] != data.subtree_com[scene.body('base').id])
    for load in frames.applications:
        body = load.target.body
        assert body != 0
        assert load.target == Port('cfrc_ext', body, 'torque:force')
        assert load.body_com == Point('xipos', body)
        assert load.reference == Point('subtree_com', scene.body_rootid[body])
        assert load.shifts == 1


@pytest.mark.simulator
def test_distinct_points(bound):
    scene, _, frames = bound
    loads = {(load.source, *load.indices): load for load in frames.applications}
    assert len(loads) == len(frames.applications)
    for side, site in enumerate(('a', 'c')):
        load = loads['equality_connect', 0, side]
        assert load.target.body == scene.site(site).bodyid[0]
        assert load.point_fields == ('xpos', 'xmat')
        assert load.local_anchor == tuple(scene.site(site).pos)
    for side, body in enumerate(('tip', 'other')):
        load = loads['equality_weld', 1, side]
        assert load.target.body == scene.body(body).id
        assert load.point_fields == ('xpos', 'xmat')
        assert load.local_anchor == tuple(scene.eq_data[1, 3:6] if side == 0 else scene.eq_data[1, :3])
    for wrap, site in enumerate(('b', 'c', 'd')):
        load = loads['tendon', 0, wrap]
        assert load.target.body == scene.site(site).bodyid[0]
        assert load.point_fields == ('ten_wrapadr', 'ten_wrapnum', 'wrap_obj', 'wrap_xpos')
    for geom in range(1, scene.ngeom):
        load = loads['contact', geom]
        assert load.target.body == scene.geom_bodyid[geom]
        assert load.point_fields == ('contact_geom', 'contact_pos')


@pytest.mark.simulator
def test_logical_ports(bound):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint

    scene, model, frames = bound
    kernel = rne_postconstraint.build(model)
    assert tuple(name for name, _ in frames.device_fields) == (*kernel.input_names, 'cacc', 'cfrc_ext', 'cfrc_int')
    fields = dict(frames.device_fields)
    for name in ('xfrc_applied', 'cfrc_ext', 'cfrc_int'):
        assert fields[name] == (scene.nbody, 6)
    for name in ('xipos', 'subtree_com', 'xpos'):
        assert fields[name] == (scene.nbody, 3)
    assert fields['xmat'] == (scene.nbody, 3, 3)
    assert fields['wrap_xpos'] == (scene.nwrap, 6)
    assert fields['contact_pos'][1:] == (3,)
    for load in frames.applications:
        assert set(load.point_fields) <= fields.keys()


@pytest.mark.simulator
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_loaded_cuts(bound, dtype):
    scene, model, frames = bound
    states = []
    for scale in (0, 1, -2):
        state = mujoco.MjData(scene)
        state.qpos[0] = scale * .25
        mujoco.mj_forward(scene, state)
        state.efc_force[:] = 0
        state.qacc[:] = 0
        for name, force in [('tip', (1, 2, 3)), ('sibling', (2, -3, 1)), ('other', (3, 1, -2))]:
            state.xfrc_applied[scene.body(name).id, :3] = np.multiply(scale, force)
        mujoco.mj_rnePostConstraint(scene, state)
        states.append(state)
    data = loader.put_data(scene, states, model, dtype)
    for name, shape in frames.device_fields:
        assert getattr(data, name).shape == (3, *shape)
    assert np.any(data.cfrc_ext[1, scene.body('tip').id, :3])
    total = -data.cfrc_ext.copy()
    for edge in frames.transfers:
        actual = getattr(data, edge.read.field)[:, edge.read.body]
        testing.assert_fields({'cfrc_int': total[:, edge.read.body]}, {'cfrc_int': actual},
                              'rne_postconstraint', dtype=dtype)
        total[:, edge.target.body] += actual
    testing.assert_fields({'cfrc_int': total}, {'cfrc_int': data.cfrc_int}, 'rne_postconstraint', dtype=dtype)


@pytest.mark.simulator
def test_world_only():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    frames = build(model)
    assert frames.reads == frames.applications == frames.transfers == ()
    assert not {'contact_pos', 'wrap_xpos', 'xmat'} & dict(frames.device_fields).keys()
    validate(model, frames)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', [
    'body_origin', 'wrong_root', 'wrong_com', 'skip_offset', 'double_shift', 'wrong_target',
])
def test_reject_application(bound, fault):
    scene, model, frames = bound
    body = scene.body('tip').id
    load = next(item for item in frames.applications if item.source == 'user' and item.target.body == body)
    changes = {
        'body_origin': dict(point_fields=('xpos',)),
        'wrong_root': dict(reference=Point('subtree_com', body)),
        'wrong_com': dict(body_com=Point('xipos', scene.body('bridge').id)),
        'skip_offset': dict(shifts=0),
        'double_shift': dict(shifts=2),
        'wrong_target': dict(target=Port('cfrc_int', body)),
    }
    bad = replace(load, **changes[fault])
    applications = tuple(bad if item is load else item for item in frames.applications)
    with pytest.raises(ValueError, match='applications'):
        validate(model, replace(frames, applications=applications))


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['reverse', 'skip_fixed', 'shift_again', 'world_origin', 'missing', 'duplicate'])
def test_reject_transfer(bound, fault):
    scene, model, frames = bound
    edges = frames.transfers
    edge = next(item for item in edges if item.read.body == scene.body('tip').id)
    changes = {
        'reverse': replace(edge, read=edge.target, target=edge.read),
        'skip_fixed': replace(edge, target=Port('cfrc_int', scene.body('base').id)),
        'shift_again': replace(edge, shifts=1),
        'world_origin': replace(edges[0], reference=Point('subtree_com', 0)),
    }
    if fault == 'missing':
        bad = edges[1:]
    elif fault == 'duplicate':
        bad = (*edges, edge)
    else:
        original = edges[0] if fault == 'world_origin' else edge
        bad = tuple(changes[fault] if item is original else item for item in edges)
    with pytest.raises(ValueError, match='transfers'):
        validate(model, replace(frames, transfers=bad))
