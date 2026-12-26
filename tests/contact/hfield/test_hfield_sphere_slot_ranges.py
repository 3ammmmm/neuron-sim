import numpy as np
import pytest

from neuron_sim.contact.hfield.hfield_sphere_slot_ranges import hfield_sphere_slot_ranges
from neuron_sim.contact.core.mesh import HField


@pytest.mark.parametrize(('pair_assets', 'start'), [
    pytest.param((), 7, id='empty'),
    pytest.param((0,), 0, id='rectangular'),
    pytest.param((1, 1), 5, id='shared'),
    pytest.param((1, 0, 1), 13, id='interleaved'),
])
def test_prism_slots(pair_assets, start):
    shapes = ((3, 5), (4, 2))
    hfields = tuple(HField(np.zeros(shape), np.ones(4)) for shape in shapes)
    ranges, next_slot = hfield_sphere_slot_ranges(hfields, pair_assets, start)

    identities = []
    for pair, asset in enumerate(pair_assets):
        rows, cols = shapes[asset]
        identities.append([(pair, row, col, tri) for row in range(rows - 1)
                           for col in range(cols - 1) for tri in (0, 1)])
    expected = [identity for group in identities for identity in group]
    sentinel = object()
    slots = [sentinel] * (start + len(expected) + 1)
    for pair_slots, group in zip(ranges, identities, strict=True):
        for slot, identity in zip(pair_slots, group, strict=True):
            assert slots[slot] is sentinel, (slot, identity, slots[slot])
            slots[slot] = identity
    assert slots == [sentinel] * start + expected + [sentinel]
    assert next_slot == len(slots) - 1
