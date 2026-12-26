from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.cloth_rigid import cloth_attachment_binding as binding
from neuron_sim.coupling.cloth_rigid import cloth_rigid_ports as ports
from neuron_sim.coupling.cloth_rigid.cloth_attachment_binding import (
    Anchor,
    AnchorId,
    Attachment,
    AttachmentId,
    BodySlot,
    FaceId,
    SeamId,
)
from neuron_sim.cloth.core import cloth_step_state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth_batch_state
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as cloth_rigid_exchange
from neuron_sim.cloth.seams.cloth_seam.reference import cloth_seam

ANCHORS = (Anchor(AnchorId(9), BodySlot(1), (0, 0, 1)), Anchor(AnchorId(0), BodySlot(0), (0, 1, 0)))
FREE = Attachment(AttachmentId(0), FaceId(0), AnchorId(0), (1, 0, 0), 2, 0)
GATED = Attachment(AttachmentId(9), FaceId(0), AnchorId(9), (.5, .5, 0), 1, 0, SeamId(0))


def scene(nenv=1, dtype=np.float32, seams=True):
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 2, 0], [2, 2, 0], [0, 3, 0]], dtype)
    mesh = cloth_batch_state.bind(points, points * 0, np.array([[0, 1, 2], [3, 4, 5]]), 1, 1, 6,
                                  seam_sides=[[[0, 0], [1, 0]]] if seams else ())
    model = cloth_step_state.bind(mesh)
    data = cloth_step_state.pack(model, cloth_batch_state.create(mesh, np.arange(nenv) + 10))
    zeros = np.zeros((nenv, 2, 3), dtype)
    rigid = dict(env_id=data.env_id, xpos=zeros, body_velocity=zeros, omega=zeros,
                 xquat=np.broadcast_to(np.array([1, 0, 0, 0], dtype), (nenv, 2, 4)))
    return model, data, rigid


def exchange(table, data, rigid, **kwargs):
    links = table.links(data.env_id[::-1], **kwargs)
    packed = ports.pack(table.model, data, rigid, links)
    return cloth_rigid_exchange.run(**{name: packed[port] for name, port in zip(
        cloth_rigid_exchange.BINDING.reads, ports.READS, strict=True)})


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_independent_release_and_reconnect(nenv, dtype):
    model, data, rigid = scene(nenv, dtype)
    table = binding.bind(model, 2, ANCHORS, [FREE, GATED])
    equal(table.faces, [[0, 1, 2], [3, 4, 5]])
    equal(table.seam_sides, [[[0, 0], [1, 0]]])
    equal(table.attachment_anchor, [1, 0])
    equal(table.attachment_seam, [-1, 0])
    for tick in (0, 1, 2, 3, 0):
        mode = (np.arange(nenv) + tick) % 4
        seam, external = mode % 2 == 0, mode < 2
        current = data.replace(seam_active=seam[:, None])
        if tick % 2:
            current = current.replace(face_id=data.face_id[:, ::-1], faces=data.faces[:, ::-1])
        result = exchange(table, current, rigid, active={AttachmentId(0): external[::-1]})
        stitch = cloth_seam(current.position, current.velocity, current.seam_edges[0], model.binding.coordinate,
                            1, 0, active=current.seam_active)
        equal(result.active_id, np.column_stack((np.where(external, 0, -1), np.where(seam, 9, -1))))
        assert result.node_force.dtype == dtype
        expected = np.zeros_like(data.position)
        expected[external, 0, 1] = 2
        expected[seam, :2] += [-.5, 0, .5]
        equal(result.node_force, expected)
        expected[seam, :2, 1] += 1
        expected[seam, 3:5, 1] -= 1
        equal(result.node_force + stitch.node_force, expected)
        equal(result.body_force[:, 0], external[:, None] * [0, -2, 0])
        equal(result.body_force[:, 1], seam[:, None] * [1, 0, -1])
        equal(result.body_torque[:, 1], seam[:, None] * [0, 1, 0])
        equal(current.seam_active[:, 0], seam)


def test_current_node_slots_and_shared_anchor():
    model, data, rigid = scene(seams=False)
    other = replace(FREE, attachment_id=AttachmentId(2**24 + 1), face=FaceId(1))
    table = binding.bind(model, 2, ANCHORS, [other, FREE])
    order = [3, 4, 5, 0, 1, 2]
    current = data.replace(position=data.position[:, order], node_id=data.node_id[:, order],
                           faces=np.array([[[3, 4, 5], [0, 1, 2]]], np.int32))
    result = exchange(table, current, rigid)
    equal(result.active_id, [[2**24 + 1, 0]])
    equal(result.node_force[0, :, 1], [-2, 0, 0, 2, 0, 0])
    equal(result.body_force, 0)
    assert table.seam_sides.shape == (0, 2, 2)


def test_empty_tables():
    model, data, rigid = scene()
    table = binding.bind(model, 2, [], [])
    assert table.weights.shape == table.local_offset.shape == (0, 3)
    result = exchange(table, data, rigid)
    assert result.active_id.shape == (1, 0)
    equal(result.node_force, 0)


def test_static_tables_are_owned_and_read_only():
    model, _, _ = scene()
    offset = np.array([1, 2, 3])
    table = binding.bind(model, 2, [replace(ANCHORS[1], local_offset=offset)], [FREE])
    offset.fill(0)
    equal(table.local_offset, [[1, 2, 3]])
    for field in vars(table).values():
        if isinstance(field, np.ndarray):
            assert not field.flags.writeable
            assert field.dtype in (np.int32, np.float32)


@pytest.mark.parametrize('change', [dict(attachment_id=SeamId(0)), dict(face=AttachmentId(0)),
                                    dict(seam=AttachmentId(0)), dict(seam=0), dict(anchor=BodySlot(0)),
                                    dict(face=FaceId(2)), dict(seam=SeamId(1)), dict(anchor=AnchorId(1)),
                                    dict(weights=(1, 1, 0)), dict(damping=-1), dict(stiffness=np.nan)])
def test_invalid_attachment(change):
    model, _, _ = scene()
    with pytest.raises(ValueError):
        binding.bind(model, 2, ANCHORS, [replace(FREE, **change)])


@pytest.mark.parametrize('key', [SeamId(0), AnchorId(0), 0, AttachmentId(7)])
def test_wrong_release_namespace(key):
    model, data, _ = scene()
    table = binding.bind(model, 2, ANCHORS, [FREE])
    with pytest.raises(ValueError, match='attachment ID'):
        table.links(data.env_id, active={key: False})


@pytest.mark.parametrize('anchors, links', [(ANCHORS * 2, [FREE]), (ANCHORS, [FREE, FREE]),
                                           ([replace(ANCHORS[1], body=BodySlot(2))], [FREE]),
                                           ([replace(ANCHORS[1], body=AnchorId(0))], [FREE])])
def test_invalid_tables(anchors, links):
    model, _, _ = scene()
    with pytest.raises(ValueError):
        binding.bind(model, 2, anchors, links)


@pytest.mark.parametrize('value', [-1, True, 1.5, 2**31])
def test_invalid_id(value):
    with pytest.raises(ValueError):
        AttachmentId(value)
