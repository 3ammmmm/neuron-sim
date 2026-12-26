import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.hfield.contact_group_slot_map import contact_group_slot_map
from neuron_sim.contact.slots.contact_margin_to_slots import contact_margin_to_slots
from tests.contact.hfield.test_contact_group_slot_map import _group


@pytest.fixture(params=[np.float32, np.float64])
def scene(request):
    dtype = request.param
    margins = (.02, .05, .09)
    bodies = ''.join(f'<body pos="{slot} 0 0"><joint/><geom name="ball{slot}"/></body>'
                     for slot in range(3))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{slot}" margin="{margin}" gap=".015"/>'
                    for slot, margin in enumerate(margins))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom size=".125" contype="0" conaffinity="0"/>
        <joint type="slide" axis="0 0 1"/></default><worldbody><geom name="floor" type="plane" size="4 4 .125"/>
        {bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    mjm.pair_margin[:] = mjm.pair_margin.astype(dtype)
    mjm.pair_gap[:] = mjm.pair_gap.astype(dtype)
    return dtype, mjm, make_contact_layout(loader.put_model(mjm)), [mujoco.MjData(mjm) for _ in range(2)]


def _check_frame(scene, poses):
    dtype, mjm, layout, sources = scene
    for source, pose in zip(sources, poses, strict=True):
        source.qpos[:] = np.asarray(pose, dtype=dtype)
        mujoco.mj_forward(mjm, source)
    counts = [source.ncon for source in sources]
    group = _group(layout, sources, None, 3, 3)
    inverse, _ = contact_group_slot_map(counts, layout.ncon_max, [group])
    packed = np.full((len(sources), max(counts)), np.nan, dtype=dtype)
    for env, source in enumerate(sources):
        packed[env, :source.ncon] = source.contact.includemargin
    result = contact_margin_to_slots(packed, inverse)
    assert result.dtype == dtype and result.shape == (2, 3)
    pairs = [(mjm.geom('floor').id, mjm.geom(f'ball{slot}').id) for slot in range(3)]
    for env, source in enumerate(sources):
        rows = {tuple(pair): row for row, pair in enumerate(source.contact.geom)}
        expected_rows = np.array([rows.get(pair, -1) for pair in pairs])
        np.testing.assert_array_equal(inverse[env], expected_rows)
        expected = [source.contact.includemargin[row] if row >= 0 else 0.0 for row in expected_rows]
        testing.assert_fields({'contact_includemargin': result[env]}, {'contact_includemargin': np.array(expected)},
                              'contact_assemble', dtype=dtype)
        np.testing.assert_array_equal(result[env, expected_rows < 0], 0)
    return inverse


def test_holes_move_with_frame(scene):
    first = _check_frame(scene, ((.14, .5, .14), (.5, .14, .14)))
    second = _check_frame(scene, ((.14, .14, .5), (.14, .5, .14)))
    np.testing.assert_array_equal(first < 0, [[False, True, False], [True, False, False]])
    np.testing.assert_array_equal(second < 0, [[False, False, True], [False, True, False]])


def test_override_then_empty(scene):
    dtype, mjm, _, sources = scene
    mjm.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_OVERRIDE
    mjm.opt.o_margin = dtype(.0625)
    inverse = _check_frame(scene, ((.14, .14, .14), (.5, .5, .5)))
    np.testing.assert_array_equal(inverse < 0, [[False] * 3, [True] * 3])
    assert np.all(sources[0].contact.includemargin != mjm.pair_margin)
    np.testing.assert_array_equal(_check_frame(scene, ((.5,) * 3, (.5,) * 3)), -1)
