"""Chamber tables through sim.tool('scene_cloth_chambers') against the unit on the material mesh."""

from numpy.testing import assert_array_equal

from neuron_sim.cloth.core.scene_cloth_chambers import load_cloth_chambers
from tests.cloth.wiring.case import SHELL_FACES, SHELL_POINTS, attached, shell

INSIDE = dict(name='inside', faces=[(0, 1), (1, 1), (2, 1), (3, 1)], pressure=120000, temperature=300)
VENT = dict(face=2, source='inside', target=None, area=.125)


def test_scene_cloth_chambers_tool():
    model, snapshot = shell()
    sim = attached(model, snapshot)
    table = sim.tool('scene_cloth_chambers', chambers=[INSIDE], openings=[VENT])
    expected = load_cloth_chambers(SHELL_POINTS, SHELL_FACES, [INSIDE], [VENT])
    assert table.names == expected.names == ('inside',)
    for name in ('face_offsets', 'face_ids', 'face_signs', 'face_sides', 'pressure0', 'temperature0',
                 'opening_faces', 'opening_endpoints', 'opening_area'):
        assert_array_equal(getattr(table, name), getattr(expected, name), strict=True, err_msg=name)
    assert_array_equal(table.face_sides, [[0, -1]] * 4)
