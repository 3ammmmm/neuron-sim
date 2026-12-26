"""Explicit plane–sphere friction ownership in uncapped slots."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble


def friction_inputs(dtype):
    """Return a precision-matched C model, host model and forwarded C environments."""
    dims = (3, 1, 3, 3)
    bodies = ''.join(f'<body pos="{index} 0 0"><joint type="slide" axis="0 0 1"/>'
                     f'<geom name="s{index}" size="{.131 + .017 * index}"/></body>'
                     for index in range(len(dims)))
    pairs = []
    for index, dim in enumerate(dims):
        friction = ' '.join(str((index + 1) * value) for value in (.731, .413, .051, .023, .017))
        pairs.append(f'<pair geom1="floor" geom2="s{index}" condim="{dim}" friction="{friction}"/>')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="6 6 .1"/>{bodies}</worldbody>
      <contact>{''.join(pairs)}</contact></mujoco>''')
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    mjm.pair_friction[:] = mjm.pair_friction.astype(dtype)
    sources = []
    for heights in ((.461, .127, .102, .151), (.093, .129, .493, .112)):
        source = mujoco.MjData(mjm)
        source.qpos[:] = np.asarray(heights, dtype=dtype)
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    return mjm, loader.put_model(mjm), sources


def expected_slots(mjm, model):
    """Map geom pairs to (candidate, slot), counting holes and preceding condim groups."""
    layout = make_contact_layout(model)
    assert layout.ncon_max == layout.ncand == mjm.npair
    slots = {}
    for candidate, (first, second, dim) in enumerate(zip(mjm.pair_geom1, mjm.pair_geom2, mjm.pair_dim, strict=True)):
        position = np.count_nonzero(mjm.pair_dim[:candidate] == dim)
        slots[tuple(sorted((first, second)))] = candidate, slot_of_candidate(layout, dim, position)
    return slots


def assert_friction_owners(result, sources, slots, dtype):
    """Check all slot identities and compare each active slot to its C contact by geom pair."""
    candidates = np.full((len(sources), len(slots)), -1, dtype=np.int32)
    active = []
    geoms = []
    friction = []
    for env, source in enumerate(sources):
        for contact in source.contact:
            candidate, slot = slots[tuple(sorted(contact.geom))]
            assert candidates[env, slot] == -1
            candidates[env, slot] = candidate
            active.append((env, slot))
            geoms.append(contact.geom.copy())
            friction.append(contact.friction.copy())
    indices = tuple(np.asarray(active).T)
    want = dict(ncon=np.array([source.ncon for source in sources]), contact_cand=candidates,
                contact_geom=geoms, contact_friction=friction)
    got = dict(ncon=result.ncon, contact_cand=result.contact_cand, contact_geom=result.contact_geom[indices],
               contact_friction=result.contact_friction[indices])
    testing.assert_fields(got, want, 'contact_assemble', dtype=dtype)


@pytest.fixture(params=[np.float64, np.float32])
def assembled(request):
    dtype = request.param
    mjm, model, sources = friction_inputs(dtype)
    data = loader.make_data(model, len(sources), dtype).replace(
        geom_xpos=np.stack([source.geom_xpos for source in sources]).astype(dtype),
        geom_xmat=np.stack([source.geom_xmat.reshape(-1, 3, 3) for source in sources]).astype(dtype))
    return contact_assemble.run(model, data), sources, expected_slots(mjm, model), dtype


def test_assembled_friction_owners(assembled):
    result, sources, slots, dtype = assembled
    occupied = [{slots[tuple(contact.geom)][1] for contact in source.contact if contact.dim == 3} for source in sources]
    first, middle, last = sorted(set.union(*occupied))
    assert first > 0 and occupied == [{middle, last}, {first, last}]
    assert_friction_owners(result, sources, slots, dtype)


def test_swapped_friction_rejected(assembled):
    result, sources, slots, dtype = assembled
    contacts = [contact for contact in sources[0].contact if contact.dim == 3]
    first, second = [slots[tuple(contact.geom)][1] for contact in contacts]
    assert np.all(contacts[0].friction != contacts[1].friction)
    friction = result.contact_friction.copy()
    friction[0, [first, second]] = friction[0, [second, first]]
    with pytest.raises(AssertionError, match='contact_friction:'):
        assert_friction_owners(result.replace(contact_friction=friction), sources, slots, dtype)
