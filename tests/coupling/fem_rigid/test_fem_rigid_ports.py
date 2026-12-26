from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.fem_rigid import fem_rigid_ports as ports
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as exchange
from neuron_sim.fem.core import fem_step_state as fem
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as numpy_ref

NODES = np.array([31, 19, 43, 57, 11])
BODIES = np.array([93, 63, 77, 89, 33])
LINKS = np.array([103, 107, 101, 109])
TABLE = {
    103: (93, [1, 0, 0], {31: .25, 19: .25, 43: .25, 57: .25}),
    107: (63, [0, 2, 0], {31: .125, 19: .25, 43: .125, 11: .5}),
    101: (93, [0, 0, 1], {31: .5, 19: .125, 43: .25, 57: .125}),
    109: (33, [1, 1, 0], {}),
}


def _layouts(order='', dtype=np.float32, count=4):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], dtype)
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    points = np.array([[.25, .25, .25], [.25, .125, -.5], [.125, .25, .125], [5, 6, 7]], dtype)
    anchors = np.array([[1, 0, 0], [0, 2, 0], [0, 0, 1], [1, 1, 0]], dtype)
    declaration = numpy_ref.bind(reference, tets, points[:count], np.tile([0, 1], (count, 1)),
                                 np.array([0, 1, 0, 4])[:count], anchors[:count], 5,
                                 node_id=NODES, element_id=np.array([88, 22]), link_id=LINKS[:count])
    nodes = np.array([4, 1, 3, 0, 2]) if 'n' in order else np.arange(5)
    elements = [1, 0] if 'e' in order else [0, 1]
    corners = [2, 0, 3, 1] if 'c' in order else [0, 1, 2, 3]
    mesh = SimpleNamespace(nnode=5, ntet=2, nmaterial=1, reference=reference[nodes], node_id=NODES[nodes],
                           element_id=np.array([88, 22])[elements], tets=np.argsort(nodes)[tets[elements][:, corners]])
    bodies = BODIES[[2, 4, 1, 3, 0]] if 'b' in order else BODIES
    links = LINKS[[1, 3, 0, 2]] if 'l' in order else LINKS[:count]
    return declaration, mesh, bodies, links


def _case(order='', dtype=np.float32, nenv=3, count=4):
    declaration, mesh, bodies, links = _layouts(order, dtype, count)
    model = ports.bind(declaration, mesh, BODIES, bodies, link_id=links)
    kinds = dict(real=dtype, int=np.int64, bool=bool)
    nodes = fem.FemData(nenv, dtype, **{
        spec.name: np.zeros((nenv, *field_shapes(spec, mesh)[0]), kinds[spec.kind]) for spec in fem.FIELDS})
    nodes.env_id[:] = np.arange(nenv) + 10
    nodes.position[:] = mesh.reference + mesh.node_id[:, None] * np.array([1, 2, 3])
    nodes.velocity[:] = mesh.node_id[:, None] * np.array([2, -1, 0])
    nodes.fixed[:] = mesh.node_id == 31
    rigid = exchange.make_data(model, nenv)
    rigid.xpos[:] = bodies[:, None] * np.array([2, 3, 1])
    rigid.body_velocity[:] = bodies[:, None] * np.array([-1, 2, 1])
    rigid.omega[:] = [1, 2, 3]
    rigid.body_fixed[:] = bodies == 93
    controls = exchange.make_data(model, nenv)
    controls.active[:] = True
    controls.active[1::2] = links != 103
    controls.stiffness[:] = links - 100
    controls.damping[:] = .5
    return model, nodes, rigid, controls, mesh.node_id, bodies, links


def _expected(nodes, rigid, controls, node_ids, body_ids, link_ids):
    node_slot = dict(zip(node_ids, range(5), strict=True))
    body_slot = dict(zip(body_ids, range(5), strict=True))
    point = np.zeros((*controls.active.shape, 3), nodes.dtype)
    speed, anchor, motion, force = (np.zeros_like(point) for _ in range(4))
    nodal, load, torque = (np.zeros_like(nodes.position) for _ in range(3))
    active = np.full(controls.active.shape, -1)
    for slot, key in enumerate(link_ids):
        body, offset, weights = TABLE[key]
        target = body_slot[body]
        arm = np.broadcast_to(np.array(offset, nodes.dtype), (nodes.nenv, 3)).copy()
        arm[rigid.xquat[:, target, 3] == 1, :2] *= -1
        anchor[:, slot] = rigid.xpos[:, target] + arm
        motion[:, slot] = rigid.body_velocity[:, target] + np.cross(rigid.omega[:, target], arm)
        if not weights:
            continue
        for identity, weight in weights.items():
            point[:, slot] += weight * nodes.position[:, node_slot[identity]]
            speed[:, slot] += weight * nodes.velocity[:, node_slot[identity]]
        enabled = controls.active[:, slot]
        active[enabled, slot] = key
        force[:, slot] = enabled[:, None] * (
            controls.stiffness[:, slot, None] * (anchor[:, slot] - point[:, slot])
            + controls.damping[:, slot, None] * (motion[:, slot] - speed[:, slot]))
        for identity, weight in weights.items():
            nodal[:, node_slot[identity]] += weight * force[:, slot]
        load[:, target] -= force[:, slot]
        torque[:, target] -= np.cross(arm, force[:, slot])
    return dict(active_id=active, point_position=point, point_velocity=speed, anchor_position=anchor,
                anchor_velocity=motion, point_force=force, node_force=nodal, body_force=load, body_torque=torque,
                node_reaction=-nodal * nodes.fixed[..., None], body_reaction=-load * rigid.body_fixed[..., None],
                torque_reaction=-torque * rigid.body_fixed[..., None])


@pytest.mark.parametrize('order', ['', 'n', 'e', 'c', 'b', 'l', 'necbl'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_frames(order, dtype):
    model, nodes, rigid, controls, *ids = _case(order, dtype)
    assert_array_equal(model.body_key, ids[1])
    assert_array_equal(model.link_id, ids[2])
    previous = None
    for turn in range(2):
        frame = ports.Frame(model, 3)
        expected = []
        for index in range(3):
            nodes.position[:, 2] += [2, -1, 3]
            nodes.velocity[:, 3] -= [1, 2, 0]
            rigid.xpos[:, 0] += [0, 1, 2]
            rigid.xquat[:] = [0, 0, 0, 1] if (index + turn) % 2 else [1, 0, 0, 0]
            rigid.body_velocity[:] += [2, 3, 1]
            rigid.omega[:] -= [1, 0, 1]
            controls.active[0] = index != turn
            expected.append(_expected(nodes, rigid, controls, *ids))
            data = frame.read(index, nodes, rigid, controls)
            if previous is not None:
                with pytest.raises(ValueError, match='stale'):
                    frame.stage(previous)
            previous = numpy_ref.run(model, data)
            frame.stage(previous)
            previous.node_force.fill(999)
        result = frame.commit()
        for name in exchange.BINDING.writes:
            assert_array_equal(getattr(result, name), np.stack([step[name] for step in expected], axis=1))
        with pytest.raises(ValueError, match='committed'):
            frame.commit()


@pytest.mark.parametrize(('nenv', 'count'), [(0, 4), (129, 4), (3, 0)])
def test_batch(nenv, count):
    model, nodes, rigid, controls, *ids = _case(nenv=nenv, count=count)
    nodes.position[:, 0, 0] += np.arange(nenv)
    frame = ports.Frame(model, 1)
    frame.stage(numpy_ref.run(model, frame.read(0, nodes, rigid, controls)))
    result = frame.commit()
    for name, values in _expected(nodes, rigid, controls, *ids).items():
        assert_array_equal(getattr(result, name), values[:, None])


def test_identical_state_cannot_replay_result():
    model, nodes, rigid, controls, *_ = _case()
    frame = ports.Frame(model, 2)
    first = numpy_ref.run(model, frame.read(0, nodes, rigid, controls))
    frame.stage(first)
    second = frame.read(1, nodes, rigid, controls)
    with pytest.raises(ValueError, match='stale'):
        frame.stage(first)
    frame.stage(numpy_ref.run(model, second))
    assert_array_equal(frame.commit().body_force, np.stack([first.body_force] * 2, axis=1))


def test_invalid_batch_identity():
    model, nodes, rigid, controls, *_ = _case()
    nodes.env_id.fill(5)
    with pytest.raises(ValueError, match='environment'):
        ports.Frame(model, 1).read(0, nodes, rigid, controls)


def test_local_ownership():
    model, nodes, rigid, controls, *_ = _case()
    frame = ports.Frame(model, 2)
    data = frame.read(0, nodes, rigid, controls)
    nodes.position.fill(999)
    assert not np.any(data.position == 999)
    with pytest.raises(ValueError, match='unexpected'):
        frame.read(0, nodes, rigid, controls)
    with pytest.raises(ValueError, match='invalid substep output'):
        frame.stage(data)
    result = numpy_ref.run(model, data)
    frame.stage(result)
    with pytest.raises(ValueError, match='stale'):
        frame.stage(result)
    with pytest.raises(ValueError, match='incomplete'):
        frame.commit()
    with pytest.raises(ValueError, match='unexpected'):
        frame.read(0, nodes, rigid, controls)
    nodes.env_id[:] = nodes.env_id[::-1]
    with pytest.raises(ValueError, match='environment'):
        frame.read(1, nodes, rigid, controls)


@pytest.mark.parametrize('field', ['node_id', 'element_id', 'body_id', 'link_id', 'tets'])
def test_invalid_layout(field):
    declaration, mesh, bodies, links = _layouts('necbl')
    values = {'body_id': bodies, 'link_id': links, **vars(mesh)}[field]
    values[0] = values[1]
    with pytest.raises(ValueError):
        ports.bind(declaration, mesh, BODIES, bodies, link_id=links)


def test_wrong_body_set():
    declaration, mesh, bodies, _ = _layouts('b')
    bodies[2] = 888
    with pytest.raises(ValueError, match='mismatched body'):
        ports.bind(declaration, mesh, BODIES, bodies)


@pytest.mark.parametrize('count', [0, -1, True, 1.5])
def test_invalid_substeps(count):
    with pytest.raises(ValueError, match='positive'):
        ports.Frame(_case()[0], count)
