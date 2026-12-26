"""cloth_seam_friction_heat on the sliding stitches of the cloth step: Options(stitch='sliding', friction_heat=True)."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.cloth.seams.cloth_sliding_seam import reference as sliding_seam
from tests.cloth.wiring import case
from tests.cloth.wiring.test_cloth_sliding_seam import PARAMETERS as SLIDING

STITCHES = {**SLIDING, 'friction': 2.}
HEAT = dict(effusivity=np.array([[1., 3.]]), heat_fraction=.75)
FIELDS = {'cloth_slip': .125, 'cloth_temperature': np.array([300., 310., 320., 330.], np.float32),
          'cloth_heat_capacity': 2.}


def stepped(**options):
    model, snapshot = case.panel()
    return case.stepped(model, snapshot, stitch='sliding', **options)[1:]


def test_cloth_seam_friction_heat_sliding_stitches():
    before, after = stepped(friction_heat=True, fields=FIELDS,
                            parameters={'cloth_sliding_seam': STITCHES, 'cloth_seam_friction_heat': HEAT})
    values = dict(STITCHES)
    rails = values.pop('rails')
    knots = tuple(np.asarray(side, np.float32) for side in values['knots'])
    base, neutral = np.asarray(values['coordinate'], np.float32).T
    for row, count in enumerate(before['count']):
        edges = tuple(case.slot_of(before, row, rail) for rail in rails)
        sliding = ops.reference('cloth_sliding_seam')(
            before['position'][row:row + 1], before['velocity'][row:row + 1], edges, **values,
            slip=before['cloth_slip'][row:row + 1], fixed=before['fixed'][row:row + 1])
        assert sliding.sliding.all()
        pairs, coordinate = [], []
        for nodes, grid, location in zip(edges, knots, (base, neutral + sliding.slip[0]), strict=True):
            index, fraction = sliding_seam._locate(grid, location)
            pairs.append(nodes[index[:, None] + np.arange(2)])
            coordinate.append(fraction)
        tangent = sliding.tangent
        force = (sliding.point_force[:, :, 0] * tangent).sum(axis=-1, keepdims=True) * tangent
        expected = ops.reference('cloth_seam_friction_heat')(
            sliding.point_velocity, force, np.stack(pairs, axis=1), np.stack(coordinate, axis=1),
            before['cloth_temperature'][row:row + 1, :count], before['cloth_heat_capacity'][row:row + 1, :count],
            HEAT['effusivity'], np.float32(case.DT), sliding=sliding.sliding, heat_fraction=HEAT['heat_fraction'])
        assert expected.heat.any()
        assert_array_equal(after['cloth_temperature'][row, :count], expected.temperature[0])
        assert_array_equal(after['cloth_slip'][row], sliding.slip[0])
    assert_array_equal(after['cloth_heat_capacity'], before['cloth_heat_capacity'])
    _, plain = stepped(fields={'cloth_slip': FIELDS['cloth_slip']}, parameters={'cloth_sliding_seam': STITCHES})
    for name in ('position', 'velocity', 'external_force', 'cloth_slip'):
        assert_array_equal(after[name], plain[name])
    case.check_motion(before, after)


def test_cloth_seam_friction_heat_needs_sliding_stitches():
    model, snapshot = case.panel()
    with pytest.raises(ValueError, match="stitch='sliding'"):
        case.attached(model, snapshot, friction_heat=True, parameters={'cloth_seam_friction_heat': HEAT},
                      fields={name: FIELDS[name] for name in ('cloth_temperature', 'cloth_heat_capacity')})
