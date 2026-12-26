"""Select one complete four-contact manifold from parallel prism faces."""

from itertools import combinations

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as segment

HEXAGON = ((2, 0), (1, 2), (-1, 2), (-2, 0), (-1, -2), (1, -2))
RECTANGLE = ((4, 3), (-4, 3), (-4, -3), (4, -3))
SEGMENT = 'narrowphase_mesh_mesh'


def _prism(name, face):
    vertices = ' '.join(f'{east} {north} {height}' for height in (-.5, .5) for east, north in face)
    return f'<mesh name="{name}" vertex="{vertices}"/>'


def _inputs(offset, dtype):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
      {_prism('hex', HEXAGON)}{_prism('rect', RECTANGLE)}</asset><worldbody>
      <geom type="mesh" mesh="hex"/><body><freejoint/><geom type="mesh" mesh="rect"/></body>
      </worldbody></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[:3] = (*offset, .875)
    mujoco.mj_kinematics(mjm, source)
    model = loader.put_model(mjm)
    data = loader.make_data(model, 1, dtype).replace(
        geom_xpos=source.geom_xpos[None].astype(dtype), geom_xmat=source.geom_xmat.reshape(1, 2, 3, 3).astype(dtype))
    source.geom_xpos[:] = data.geom_xpos[0]
    source.geom_xmat[:] = data.geom_xmat[0].reshape(2, 9)
    mujoco.mj_collision(mjm, source)
    assert source.ncon == 4 and np.all(source.contact.dist < 0)
    reference = {f'contact_{name}': getattr(source.contact, name).copy() for name in ('geom', 'pos', 'dist', 'frame')}
    return model, data, reference


def _polygon(offset):
    if offset == (0, 0):
        face = HEXAGON
    else:
        west, south = offset[0] - 4, offset[1] - 3
        face = ((2, 0), (1, 2), (west, 2), (west, south), (2 + south / 2, south))
    return np.column_stack((face, np.full(len(face), .875 / 2)))


def _legal_groups(polygon):
    groups = np.array(list(combinations(range(len(polygon)), 4)))
    first, second, third, fourth = polygon[groups].transpose(1, 0, 2)
    scores = np.cross(third - first, fourth - second)[:, 2] ** 2
    best = scores.max()
    return {tuple(group) for group in groups[best - scores <= 16 * np.finfo(np.float32).eps * best]}


def _ids(positions, polygon):
    return np.linalg.norm(positions[:, None] - polygon, axis=-1).argmin(axis=1)


def _match(actual, reference, polygon, groups, dtype):
    indices = _ids(actual['contact_pos'], polygon)
    selected = tuple(sorted(indices))
    assert selected in groups, f'illegal manifold: {selected}'
    ref_ids = _ids(reference['contact_pos'], polygon)
    if selected == tuple(sorted(ref_ids)):
        order = (indices[:, None] == ref_ids).argmax(axis=1)
        expected = {name: values[order] for name, values in reference.items()}
    else:
        assert dtype == np.float32 and len(groups) > 1, 'must match C manifold'
        expected = {name: np.broadcast_to(values[0], values.shape) for name, values in reference.items()
                    if name != 'contact_pos'}
        testing.assert_fields(reference, expected, SEGMENT)
        expected['contact_pos'] = polygon[indices]
    testing.assert_fields(actual, expected, SEGMENT, dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('offset', [(0, 0), (3.25, 1.25)], ids=['tied', 'unique'])
def test_face_selection(monkeypatch, offset, dtype):
    model, data, reference = _inputs(offset, dtype)
    polygon = _polygon(offset)
    groups = _legal_groups(polygon)
    assert len(groups) == (9 if offset == (0, 0) else 1)
    assert tuple(sorted(_ids(reference['contact_pos'], polygon))) in groups

    counts = []
    reduce_face = segment._reduce

    def observe(poly, valid, edge, ends):
        counts.extend(valid.sum(-1)[~edge].ravel())
        return reduce_face(poly, valid, edge, ends)

    monkeypatch.setattr(segment, '_reduce', observe)
    result = segment.run(model, data)
    assert counts == [len(polygon)]
    mask = result.contact_cand[0] >= 0
    assert result.ncon.item() == mask.sum() == 4
    actual = {name: getattr(result, name)[0, mask].reshape(values.shape) for name, values in reference.items()}
    _match(actual, reference, polygon, groups, dtype)


def test_tied_group_matching():
    polygon = _polygon((0, 0))
    groups = _legal_groups(polygon)
    _, _, reference = _inputs((0, 0), np.float32)
    actual = {name: values[::-1].astype(np.float32) if values.dtype.kind == 'f' else values[::-1]
              for name, values in reference.items()}
    _match(actual, reference, polygon, groups, np.float32)
    for group in groups:
        actual['contact_pos'] = polygon[list(reversed(group))].astype(np.float32)
        _match(actual, reference, polygon, groups, np.float32)
    for invalid in ((0, 0, 2, 4), (0, 1, 2, 3)):
        actual['contact_pos'] = polygon[list(invalid)].astype(np.float32)
        with pytest.raises(AssertionError, match='illegal manifold'):
            _match(actual, reference, polygon, groups, np.float32)
