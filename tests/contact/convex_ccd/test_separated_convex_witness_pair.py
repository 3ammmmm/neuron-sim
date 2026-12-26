from itertools import product

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as narrowphase_convex_convex
from neuron_sim.contact.convex_ccd.separated_convex_witness_pair import separated_convex_witness_pair
from tests.scenarios import test_box_mesh_rotated_margin_witness as rotated
from tests.contact.convex_ccd import test_convex_separated_margin as separated
from tests.scenarios import test_separated_margin_witness as bracket


def _vertices(model, geom, dtype):
    asset = model.geom_dataid[geom]
    if asset < 0:
        return np.array(list(product((-1, 1), repeat=3)), dtype) * model.geom_size[geom].astype(dtype)
    start = model.mesh_vertadr[asset]
    return model.mesh_vert[start:start + model.mesh_vertnum[asset]].astype(dtype)


def _record(first, second):
    gap = second - first
    distance = np.linalg.norm(gap, axis=-1)
    return dict(contact_dist=distance, contact_pos=(first + second) / 2, contact_frame=gap / distance[..., None])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('swap', [False, True])
def test_rotated_translated_batch(dtype, swap):
    model, data = rotated._source()
    poses, matrices, records = [], [], []
    for index, shift in enumerate(((0, 0, 0), (1, -.25, 2), (-.5, .375, -1))):
        rotation = np.roll(np.eye(3), index, axis=0)
        pos = (data.geom_xpos @ rotation.T + shift).astype(dtype)
        mat = (rotation @ data.geom_xmat.reshape(2, 3, 3)).astype(dtype)
        inputs = dict(geom_size=model.geom_size.astype(dtype), geom_xpos=pos, geom_xmat=mat.reshape(2, 9))
        record = rotated._replay(inputs)
        poses.append(pos)
        matrices.append(mat)
        records.append(dict(contact_dist=record['contact_dist'][0], contact_pos=record['contact_pos'][0],
                            contact_frame=record['contact_frame'][0, :3]))
    left, right = (1, 0) if swap else (0, 1)
    args = [(_vertices(model, geom, dtype), np.stack(poses)[:, geom], np.stack(matrices)[:, geom])
            for geom in (left, right)]
    first, second = separated_convex_witness_pair(*args[0], *args[1], box_a=left == 0, box_b=right == 0)
    assert first.dtype == second.dtype == dtype
    got = _record(second, first) if swap else _record(first, second)
    assert_fields(got, {name: np.stack([row[name] for row in records]) for name in got},
                  'narrowphase_box_mesh', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('mesh,tied', [(True, False), (False, True)], ids=['mesh-mesh', 'parallel-edges'])
def test_separated_reference(dtype, mesh, tied):
    mjm = separated._scene(mesh=mesh, tied=tied)
    model, data, (ref,) = separated._inputs(mjm, [separated.DIAGONAL], dtype, tied)
    result = narrowphase_convex_convex.run(model, data)
    assert ref.ncon == result.ncon.item() == 1
    contact = ref.contact[0]
    assert 0 < contact.dist < contact.includemargin
    args = [(_vertices(mjm, geom, dtype), data.geom_xpos[:, geom], data.geom_xmat[:, geom]) for geom in (0, 1)]
    first, second = separated_convex_witness_pair(*args[0], *args[1], box_a=not mesh)
    got = _record(first[0], second[0])
    slot = np.flatnonzero(result.contact_cand[0] >= 0).item()
    for distance, pos, normal in [(contact.dist, contact.pos, contact.frame[:3]),
                                  (result.contact_dist[0, slot], result.contact_pos[0, slot],
                                   result.contact_frame[0, slot, 0])]:
        midpoint = pos.copy()
        if tied and dtype == np.float32:
            midpoint[2] = np.clip(first[0, 2], -1, 1)
        expected = dict(contact_dist=distance, contact_pos=midpoint, contact_frame=normal)
        assert_fields(got, expected, 'narrowphase_mesh_mesh' if mesh else 'narrowphase_box_mesh', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_witness_outside_margin(dtype):
    model, data, *_ = bracket._world(dtype, .257)
    assert data.ncon == 0
    endpoints = np.empty(6)
    distance = mujoco.mj_geomDistance(model, data, 0, 1, 1, endpoints)
    assert model.pair_margin[0] < distance < 1
    args = [(_vertices(model, geom, dtype), data.geom_xpos[geom].astype(dtype),
             data.geom_xmat[geom].reshape(3, 3).astype(dtype)) for geom in (0, 1)]
    points = separated_convex_witness_pair(*args[0], *args[1], box_a=True)
    assert_fields({'contact_pos': np.stack(points)}, {'contact_pos': endpoints.reshape(2, 3)},
                  'narrowphase_box_mesh', dtype=dtype)
