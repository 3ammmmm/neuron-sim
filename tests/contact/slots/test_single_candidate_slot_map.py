import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.slots.single_candidate_slot_map import single_candidate_slot_map
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.contact.slots.test_single_candidate_lookup import scene


def sphere_scene(dims, cap=None):
    return scene(['sphere'] * len(dims), [('floor', f's{index}', dim) for index, dim in enumerate(dims)], cap)


def check_frame(mjm, layout, heights, dtype, active, identities):
    capacity = mjm.nv
    pairs = np.full((len(heights), capacity, 2), -99, dtype=np.int32)
    counts = []
    forward = np.full(pairs.shape[:2], -1)
    inverse = np.full((len(heights), layout.ncon_max), -1)
    for env, values in enumerate(heights):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(values, dtype=dtype)
        mujoco.mj_forward(mjm, source)
        counts.append(source.ncon)
        pairs[env, :source.ncon] = source.contact.geom
        for record, contact in enumerate(source.contact):
            assert contact.dim == 3
            slot = identities[tuple(sorted(contact.geom))]
            forward[env, record] = slot
            inverse[env, slot] = record
        assert set(np.flatnonzero(inverse[env] >= 0)) == active[env]

    slots, records = single_candidate_slot_map(layout, 3, pairs, counts)
    for actual, expected in ((slots, forward), (records, inverse)):
        assert np.issubdtype(actual.dtype, np.integer)
        np.testing.assert_array_equal(actual, expected)
    for env, count in enumerate(counts):
        np.testing.assert_array_equal(records[env, slots[env, :count]], np.arange(count))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_retire_first_pair(dtype):
    mjm, _, layout = sphere_scene([3, 3, 3])
    identities = {(0, 1): 0, (0, 2): 1, (0, 3): 2}
    heights = [[.123, 1., .157], [1., .139, 1.]]
    check_frame(mjm, layout, heights, dtype, [{0, 2}, {1}], identities)
    heights[0][0] = 1.
    check_frame(mjm, layout, heights, dtype, [{2}, {1}], identities)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_empty_and_full_group_after_other_dim(dtype):
    mjm, _, layout = sphere_scene([3, 1, 3, 3])
    check_frame(mjm, layout, [[1.] * 4, [.111, 1., .122, .133]], dtype, [set(), {1, 2, 3}],
                {(0, 1): 1, (0, 3): 2, (0, 4): 3})


@pytest.mark.parametrize('kind', ['capped', 'multi_candidate'])
def test_reject_unsupported_group_even_if_empty(kind):
    if kind == 'capped':
        _, _, layout = sphere_scene([3, 3], cap=1)
    else:
        _, _, layout = scene(['sphere', 'capsule'], [('floor', 's0', 3), ('floor', 's1', 3)])
    with pytest.raises(ValueError, match='uncapped group'):
        single_candidate_slot_map(layout, 3, np.empty((1, 0, 2), dtype=int), [0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_explicit_pair_precedes_implicit_slots(dtype):
    bodies = ''.join(f'<body pos="{index} 0 0"><joint type="slide" axis="0 0 1"/>'
                     f'<geom name="s{index}" size=".25" contype="0" conaffinity="1"/></body>' for index in range(3))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <geom name="floor" type="plane" size="5 5 .1" contype="1" conaffinity="0"/>{bodies}
        </worldbody><contact><pair geom1="floor" geom2="s2"/></contact></mujoco>''')
    layout = make_contact_layout(loader.put_model(mjm))
    check_frame(mjm, layout, [[.11, .250000001, .13]], dtype, [{0, 1, 2} if dtype == np.float32 else {0, 1}],
                {(0, 3): 0, (0, 1): 1, (0, 2): 2})
