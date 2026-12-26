from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.rigid.tendons.multi_tendon_wrench import multi_tendon_wrench
from neuron_sim.types import TendonType, WrapType


def path_wrench(points, bodies, load, centers, roots):
    result = np.zeros((len(roots), 6))
    for index in range(1, len(points)):
        start, end = bodies[index - 1:index + 1]
        if start == end:
            continue
        direction = points[index].astype(np.float64) - points[index - 1]
        force = load * (direction / np.linalg.norm(direction))
        for body, point, applied in ((start, points[index - 1], -force), (end, points[index], force)):
            if body:
                arm = point.astype(np.float64) - centers[roots[body]]
                result[body] += np.r_[np.cross(arm, applied), applied]
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 3])
def test_second_load(nenv, dtype):
    model = SimpleNamespace(nbody=5, body_rootid=np.array([0, 1, 1, 3, 4]), site_bodyid=[0, 2, 2, 3],
                            geom_bodyid=[4], wrap_type=[WrapType.SITE, WrapType.SITE, WrapType.SITE,
                                                        WrapType.SPHERE, WrapType.SITE],
                            wrap_objid=[0, 1, 2, 0, 3], wrap_prm=np.zeros(5), tendon_adr=np.array([0, 2]),
                            tendon_num=np.array([2, 3]), tendon_type=np.full(2, TendonType.SPATIAL))
    centers = np.broadcast_to(np.arange(15, dtype=dtype).reshape(5, 3) / 4, (nenv, 5, 3))
    addresses = np.column_stack((np.ones(nenv, dtype=int), 4 + np.arange(nenv)))
    counts = np.full((nenv, 2), 2)
    objects = np.full((nenv, 10), -1)
    positions = np.zeros((nenv, 10, 3), dtype=dtype)
    loads = np.full((nenv, 2), 3, dtype=dtype)
    loads[:, 1] = 0
    first_expected, second_unit = [], []
    for env, (first, second) in enumerate(addresses):
        path1 = np.array([[2, 0, 0], [0, 1, 1]], dtype=dtype)
        path2 = [[0, 2, 1], [1 + env, -1, 3]]
        bodies = [2, 3]
        if env % 2:
            path2[1:1] = [[1, 2, 1], [2, 1, 1]]
            bodies[1:1] = [4, 4]
            objects[env, second + 1:second + 3] = 0
        path2 = np.array(path2, dtype=dtype)
        first_expected.append(path_wrench(path1, [0, 2], loads[env, 0], centers[env], model.body_rootid))
        second_unit.append(path_wrench(path2, bodies, 1, centers[env], model.body_rootid))
        positions[env, first:first + 2] = path1
        positions[env, second:second + len(path2)] = path2
        counts[env, 1] = len(path2)

    inputs = (model, addresses, counts, objects.reshape(nenv, -1, 2), positions.reshape(nenv, -1, 6))
    baseline = multi_tendon_wrench(*inputs, loads, centers)
    assert_fields({'cfrc_ext': baseline}, {'cfrc_ext': first_expected}, 'rne_postconstraint', dtype=dtype)
    for env in range(nenv):
        changed = loads.copy()
        changed[env, 1] = (-1)**env * (env + 2)
        actual = multi_tendon_wrench(*inputs, changed, centers)
        delta = changed[env, 1] * second_unit[env]
        expected = np.array(first_expected)
        expected[env] += delta
        assert_fields({'cfrc_ext': actual}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=dtype)
        assert_fields({'cfrc_ext': actual[env] - baseline[env]}, {'cfrc_ext': delta}, 'rne_postconstraint', dtype=dtype)
        assert np.sign(actual[env, 3, 3]) == np.sign(expected[env, 3, 3])
        other = np.arange(nenv) != env
        np.testing.assert_array_equal(actual[other], baseline[other])
