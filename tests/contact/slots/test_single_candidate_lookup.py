import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.single_candidate_lookup import candidate_position
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble


def scene(shapes, pairs, cap=None):
    bodies = ''.join(f'<body pos="{index} 0 0"><joint type="slide" axis="0 0 1"/>'
                     f'<geom name="s{index}" type="{shape}" size=".25 .125"/></body>'
                     for index, shape in enumerate(shapes))
    custom = '' if cap is None else f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>'
    contacts = ''.join(f'<pair geom1="{first}" geom2="{second}" condim="{dim}"/>' for first, second, dim in pairs)
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>{custom}<default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="5 5 .1"/>{bodies}</worldbody>
        <contact>{contacts}</contact></mujoco>''')
    model = loader.put_model(mjm)
    return mjm, model, make_contact_layout(model)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dims', [(3, 3, 3, 3), (3, 1, 3, 1)], ids=['first_empty', 'preceding_group'])
def test_c_contact_slots(dims, dtype):
    mjm, model, layout = scene(['sphere'] * len(dims), [('floor', f's{idx}', dim) for idx, dim in enumerate(dims)])
    heights = [[1, .11, .12, 1], [.13, 1, 1, .14], [1] * 4, [.11, .12, .13, .14]]
    sources = []
    for values in heights:
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(values, dtype=dtype)
        sources.append(source)
    poses = testing.staged(mjm, sources, 'mj_kinematics')
    result = contact_assemble.run(model, loader.put_data(mjm, poses, model, dtype))
    assert result.contact_dist.dtype == dtype
    for env, source in enumerate(testing.staged(mjm, sources, 'mj_forward')):
        expected = np.full(layout.ncon_max, -1)
        assert source.ncon == sum(height < .25 for height in heights[env])
        for contact in source.contact:
            first, second = contact.geom
            candidate = second - 1
            assert first == 0 and contact.dim == dims[candidate]
            position = candidate_position(layout, first, second, contact.dim)
            assert position == dims[:candidate].count(contact.dim)
            assert candidate_position(layout, second, first, contact.dim) == position
            slot = slot_of_candidate(layout, contact.dim, position)
            expected[slot] = candidate
            np.testing.assert_array_equal(result.contact_geom[env, slot], contact.geom)
        np.testing.assert_array_equal(result.contact_cand[env], expected)


def test_multi_candidate_range():
    _, _, layout = scene(['capsule', 'sphere', 'sphere'], [('floor', 's0', 3), ('s1', 's2', 3)])
    assert candidate_position(layout, 0, 1, 3) is None
    assert candidate_position(layout, 2, 3, 3) == 2


def test_ambiguous_identity():
    _, _, layout = scene(['sphere'], [('floor', 's0', 3)] * 2)
    assert candidate_position(layout, 0, 1, 3) is None


def test_capped_and_missing():
    _, _, layout = scene(['sphere'] * 3, [('floor', 's0', 3), ('floor', 's1', 3), ('floor', 's2', 1)], cap=1)
    assert candidate_position(layout, 0, 1, 3) is None
    assert candidate_position(layout, 0, 3, 1) == 0
    assert candidate_position(layout, 0, 1, 1) is None
    assert candidate_position(layout, 1, 2, 3) is None
