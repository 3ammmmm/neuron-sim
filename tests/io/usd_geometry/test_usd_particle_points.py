import numpy as np
import pytest

from neuron_sim.io.usd_geometry.usd_particle_points import parse_usd_particle_points


def _one(body, metadata=''):
    record, = parse_usd_particle_points(f'#usda 1.0\n{metadata}\ndef Points "Dust" {{ {body} }}')
    return record


@pytest.mark.parametrize(('body', 'source'), [
    ('''
        int64[] ids = [9007199254740993, -7, 9007199254740992]
        point3f[] points = [(4,0,-2), (8,1,0), (0,6,2)]
        vector3f[] velocities = [(1,2,3), (-4,5,0), (0,0,-8)]
        float[] widths = [4,0,2] (interpolation = "vertex")
    ''', [1, 2, 0]),
    ('''
        float[] widths = [2,4,0,]; # reordered rows
        vector3f[] velocities = [(0,0,-8), (1,2,3), (-4,5,0)]
        point3f[] points = [(0,6,2), (4,0,-2), (8,1,0)]
        int64[] ids = [9007199254740992, 9007199254740993, -7]
    ''', [2, 0, 1]),
])
def test_identity_table(body, source):
    record = _one(body, '(metersPerUnit = 2.5e-1\ntimeCodesPerSecond = 60\nframesPerSecond = 24)')
    assert record.path == '/Dust'
    assert record.ids.dtype == np.int64
    np.testing.assert_array_equal(record.ids, [-7, 9007199254740992, 9007199254740993])
    np.testing.assert_array_equal(record.source_index, source)
    for actual, expected in (
        (record.position, [[2, .25, 0], [0, 1.5, .5], [1, 0, -.5]]),
        (record.velocity, [[-1, 1.25, 0], [0, 0, -2], [.25, .5, .75]]),
        (record.widths, [0, .5, 1]),
    ):
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, expected)


def test_defaults():
    record = _one('point3f[] points = [(100, -50, 25), (0, 0, 0)]')
    np.testing.assert_array_equal(record.ids, [0, 1])
    np.testing.assert_array_equal(record.source_index, [0, 1])
    np.testing.assert_array_equal(record.position, [[1, -.5, .25], [0, 0, 0]])
    np.testing.assert_array_equal(record.velocity, np.zeros((2, 3), dtype=np.float32), strict=True)
    assert record.widths is None


@pytest.mark.parametrize('metadata', ['', '(interpolation = "constant")'])
def test_constant_width_and_per_second_velocity(metadata):
    record = _one('''
        point3f[] points = [(0,0,0), (0,0,0)]
        vector3f[] velocities = [(100,-200,50), (25,0,0)]
        float[] widths = [75]
    ''' + metadata)
    np.testing.assert_array_equal(record.velocity, [[1, -2, .5], [.25, 0, 0]])
    np.testing.assert_array_equal(record.widths, [.75, .75])
    record.widths[0] = 0
    assert record.widths[1] == .75
    assert not hasattr(record, 'mass') and not hasattr(record, 'material')


@pytest.mark.parametrize('extra', ['', 'float[] widths = []', 'float[] widths = [5]'])
def test_empty_set(extra):
    record = _one('point3f[] points = [] int64[] ids = [] vector3f[] velocities = [] ' + extra)
    assert record.position.shape == record.velocity.shape == (0, 3)
    assert record.ids.shape == record.source_index.shape == (0,)
    if extra:
        assert record.widths.shape == (0,)
    else:
        assert record.widths is None


def test_multiple_sources_are_independent():
    text = '''#usda 1.0
    (metersPerUnit = 1)
    def Xform "West" {
        def Points "Rain" { point3f[] points = [(1,2,3)] int64[] ids = [8] float[] widths = [2] }
    }
    def Scope "East" {
        def Points "Rain" { point3f[] points = [(4,5,6)] int64[] ids = [8] float[] widths = [3] }
    }
    '''
    west, east = parse_usd_particle_points(text)
    assert (west.path, east.path) == ('/West/Rain', '/East/Rain')
    for field in ('ids', 'source_index', 'position', 'velocity', 'widths'):
        getattr(west, field)[:] = -10
    np.testing.assert_array_equal(east.ids, [8])
    np.testing.assert_array_equal(east.source_index, [0])
    np.testing.assert_array_equal(east.position, [[4, 5, 6]])
    np.testing.assert_array_equal(east.velocity, [[0, 0, 0]])
    np.testing.assert_array_equal(east.widths, [3])
    fresh, _ = parse_usd_particle_points(text)
    np.testing.assert_array_equal(fresh.position, [[1, 2, 3]])


@pytest.mark.parametrize(('extra', 'message'), [
    ('int64[] ids = [3,3]', 'duplicate ids'),
    ('int64[] ids = [3]', 'ids length'),
    ('int64[] ids = [0,9223372036854775808]', 'ids outside'),
    ('int64[] ids = [1.5,0]', 'ids'),
    ('int[] ids = [1,2]', 'type.*ids'),
    ('vector3f[] velocities = [(1,2,3)]', 'velocities length'),
    ('vector3f[] velocities = [(0,0,0),(1,inf,3)]', 'velocities'),
    ('vector3f[] velocities = [(0,0,0),(1,1e80,3)]', 'velocities.*finite'),
    ('float[] widths = [1,2,3]', 'widths length'),
    ('float[] widths = []', 'widths length'),
    ('float[] widths = [1] (interpolation = "varying")', 'widths length'),
    ('float[] widths = [1,2] (interpolation = "constant")', 'widths length'),
    ('float[] widths = [-1]', 'widths.*nonnegative'),
    ('float[] widths = [nan]', 'widths'),
    ('float[] widths = [1e500]', 'widths.*finite'),
    ('point3f[] points = []', 'duplicate.*points'),
])
def test_invalid_arrays(extra, message):
    with pytest.raises(ValueError, match='/Dust: ' + message):
        _one('point3f[] points = [(0,0,0),(1,1,1)] ' + extra)


@pytest.mark.parametrize('body', ['', 'point3f[] points = [(1,2)]', 'point3f[] points = [(nan,1,2)]',
                                  'point3f[] points = [(0,1,1e42)]', 'point3f[] points = [(1,2,3)'])
def test_bad_points(body):
    with pytest.raises(ValueError, match='/Dust: .*points'):
        _one(body)


@pytest.mark.parametrize('scale', ['0', '-1', 'inf', '1e500'])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match='metersPerUnit'):
        _one('point3f[] points = []', f'(metersPerUnit = {scale})')


def test_duplicate_paths():
    with pytest.raises(ValueError, match='duplicate prim: /Rain'):
        parse_usd_particle_points('#usda 1.0\n' + 'def Points "Rain" { point3f[] points = [] }\n' * 2)


@pytest.mark.parametrize('field', ['points.timeSamples', 'xformOp:translate', 'references'])
def test_unsupported_dynamic_or_composed_data(field):
    with pytest.raises(NotImplementedError):
        _one(f'point3f[] {field} = []')
