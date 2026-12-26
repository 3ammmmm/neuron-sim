"""Contact friction written into fixed slots, against contact assembly and the C records.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.scatter_contact_friction import scatter_contact_friction
from tests.contact.hfield.test_contact_group_slot_map import _group
from tests.contact.slots.test_uncapped_contact_friction_owner import expected_slots, friction_inputs


def _exchange(model, sources, dtype, capped=None):
    layout = make_contact_layout(model)
    data = loader.make_data(model, len(sources), dtype).replace(
        geom_xpos=np.asarray([source.geom_xpos for source in sources], dtype=dtype),
        geom_xmat=np.asarray([source.geom_xmat.reshape(-1, 3, 3) for source in sources], dtype=dtype))
    assembled = contact_assemble.run(model, data)
    groups = [_group(layout, sources, assembled, dim, None if dim == capped else dim)
              for dim in np.unique(layout.contact_dim)]
    inverse, forward = contact_group_slot_map([source.ncon for source in sources], layout.ncon_max, groups)
    packed = np.full((*forward.shape, 5), np.nan, dtype=dtype)
    for env, source in enumerate(sources):
        packed[env, :source.ncon] = source.contact.friction
    template = assembled.contact_friction.copy()
    template[inverse >= 0] = np.nan
    result = scatter_contact_friction(packed, forward, template)
    np.testing.assert_array_equal(result[inverse < 0], assembled.contact_friction[inverse < 0])
    return result, inverse, forward


def _compare(actual, expected, dtype):
    testing.assert_fields({'contact_friction': actual}, {'contact_friction': expected}, 'contact_assemble', dtype=dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_different_holes(dtype):
    mjm, model, sources = friction_inputs(dtype)
    slots = expected_slots(mjm, model)
    result, inverse, forward = _exchange(model, sources, dtype)
    for env, source in enumerate(sources):
        ordered = [slots[tuple(contact.geom)][1] for contact in source.contact]
        rows = np.flatnonzero(source.contact.dim == 3)
        assert sorted(ordered[row] for row in rows) == ([2, 3] if env == 0 else [1, 3])
        assert np.all(source.contact.friction[rows[0]] != source.contact.friction[rows[1]])
        np.testing.assert_array_equal(forward[env], ordered)
        identity = np.full(len(slots), -1)
        identity[ordered] = np.arange(source.ncon)
        np.testing.assert_array_equal(inverse[env], identity)
        _compare(result[env, ordered], source.contact.friction, dtype)

    with pytest.raises(AssertionError, match='contact_friction:'):
        _compare(sources[0].contact.friction[2].astype(dtype), sources[0].contact.friction[inverse[0, 2]], dtype)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_truncated_records(dtype):
    bodies = ''.join(f'<body pos="{index} 0 0"><joint/><geom name="s{index}"/></body>' for index in range(3))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{index}" friction="{values}"/>' for index, values in enumerate(
        ['1 2 3 4 5', '6 7 8 9 10', '11 12 13 14 15']))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom size=".125" contype="0" conaffinity="0"/>
        <joint type="slide" axis="0 0 1"/></default><custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><geom name="floor" type="plane" size="4 4 .125"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    sources = []
    for heights in ((.09, .09, .03), (.10, .05, .02), (.5, .5, .5)):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(heights, dtype=dtype)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    assert [source.ncon for source in sources] == [3, 3, 0]
    model = loader.put_model(mjm)
    result, inverse, forward = _exchange(model, sources, dtype, capped=3)
    for env, source in enumerate(sources[:2]):
        depth = source.contact.dist
        ranked = np.argsort(depth, kind='stable')
        selected = inverse[env]
        if env == 0 and dtype == np.float32:
            assert depth[ranked[0]] < depth[ranked[1]] == depth[ranked[2]]
            assert selected.shape == (2,) and selected[0] == ranked[0] and selected[1] in ranked[1:]
        else:
            np.testing.assert_array_equal(selected, ranked[:2])
        identity = np.full(source.ncon, -1)
        identity[selected] = [0, 1]
        np.testing.assert_array_equal(forward[env], identity)
        _compare(result[env], source.contact.friction[selected], dtype)
    np.testing.assert_array_equal(inverse[2], -1)
    np.testing.assert_array_equal(forward[2], -1)
    empty, inverse, forward = _exchange(model, sources[2:], dtype, capped=3)
    assert forward.shape == (1, 0)
    np.testing.assert_array_equal(inverse, [[-1, -1]])
    np.testing.assert_array_equal(empty[0], result[2])
