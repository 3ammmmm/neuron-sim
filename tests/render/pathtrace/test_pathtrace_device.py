"""Lane layout and device-resident buffers of the resident path tracer: the ``Lanes`` packing against the tile order
of the ray kernels, tables and padding, and ``Residency`` in the NKI simulator with the film kernel.
"""

from itertools import batched

import numpy as np
import pytest

from neuron_sim.render.pathtrace.pathtrace_device.static import LANES, Lanes
from neuron_sim.runtime.layout_render import RAY_LANES, ray_tiles

_LAYOUTS = [(1, 5, 1), (2, 128, 1), (2, 300, 4), (3, 129, 2), (4, 64, 8), (0, 10, 2), (2, 0, 1)]


def _rays(nenv, count, width=3, seed=0):
    """Values that name their ray: channel 0 is ``1000 * env + pixel + 1``, the others are random."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(-1.0, 1.0, (nenv, count, width)).astype(np.float32)
    values[..., 0] = 1000 * np.arange(nenv)[:, None] + np.arange(count)[None, :] + 1
    return values


def test_lanes_constant_matches_ray_tiles():
    assert LANES == RAY_LANES == 128


@pytest.mark.parametrize('nenv,count,G,per_env,tiles,batches', [
    (1, 5, 1, 1, 1, 1), (2, 128, 1, 1, 2, 2), (2, 129, 1, 2, 4, 4), (3, 300, 4, 3, 9, 3), (0, 10, 2, 1, 0, 0),
    (2, 0, 4, 0, 0, 0), (5, 1, 8, 1, 5, 1),
])
def test_lanes_counts(nenv, count, G, per_env, tiles, batches):
    lanes = Lanes(nenv, count, G)
    assert (lanes.per_env, lanes.tiles, lanes.batches) == (per_env, tiles, batches)


@pytest.mark.parametrize('arguments,error', [
    ((1, 5, 0), ValueError), ((-1, 5, 1), ValueError), ((1, -5, 1), ValueError), ((1, 5, 1.5), TypeError),
    ((True, 5, 1), TypeError), (('2', 5, 1), TypeError),
])
def test_lanes_checks_its_fields(arguments, error):
    with pytest.raises(error):
        Lanes(*arguments)


def test_lanes_takes_numpy_integers_and_is_frozen():
    lanes = Lanes(np.int64(2), np.int32(7), np.int64(2))
    assert lanes == Lanes(2, 7, 2) and type(lanes.nenv) is int and type(lanes.G) is int
    with pytest.raises(AttributeError):
        lanes.G = 4


@pytest.mark.parametrize('nenv,count,G', _LAYOUTS)
def test_pack_unpack_round_trip(nenv, count, G):
    lanes = Lanes(nenv, count, G)
    values = _rays(nenv, count)
    packed = lanes.pack(values)
    assert packed.shape == (lanes.batches, LANES, G, 1, 3) and packed.dtype == np.float32
    assert packed.flags.c_contiguous
    np.testing.assert_array_equal(lanes.unpack(packed, 3), values)
    flat = values[..., 0]
    packed = lanes.pack(flat)
    assert packed.shape == (lanes.batches, LANES, G, 1, 1)
    np.testing.assert_array_equal(lanes.unpack(packed), flat)


@pytest.mark.parametrize('nenv,count,G', _LAYOUTS)
def test_order_equals_ray_tiles_then_batched(nenv, count, G):
    lanes = Lanes(nenv, count, G)
    pnt = _rays(nenv, count, seed=1)
    vec = _rays(nenv, count, seed=2)
    packed, env_of, pixel_of, valid = lanes.pack(pnt), lanes.env_of(), lanes.pixel_of(), lanes.valid()
    launches = list(batched(ray_tiles(pnt, vec), G))
    assert len(launches) == lanes.batches
    for launch, batch in enumerate(launches):
        for group in range(G):
            if group >= len(batch):
                assert env_of[launch, group] == -1
                assert np.all(pixel_of[launch, :, group] == -1) and np.all(valid[launch, :, group] == 0)
                assert np.all(packed[launch, :, group] == 0)
                continue
            tile = batch[group]
            np.testing.assert_array_equal(packed[launch, :, group, 0], tile.pnt)
            assert env_of[launch, group] == tile.env
            expected = np.where(tile.valid, tile.start + np.arange(LANES), -1)
            np.testing.assert_array_equal(pixel_of[launch, :, group], expected)
            np.testing.assert_array_equal(valid[launch, :, group, 0, 0], tile.valid.astype(np.float32))


def test_lane_formula():
    lanes = Lanes(3, 300, 4)
    pixel_of, env_of = lanes.pixel_of(), lanes.env_of()
    for launch in range(lanes.batches):
        for group in range(lanes.G):
            tile = launch * lanes.G + group
            if tile >= lanes.tiles:
                continue
            assert env_of[launch, group] == tile // lanes.per_env
            for lane in (0, 1, 127):
                pixel = (tile % lanes.per_env) * LANES + lane
                assert pixel_of[launch, lane, group] == (pixel if pixel < lanes.count else -1)


def test_padding_takes_the_fill_and_is_invalid():
    lanes = Lanes(2, 130, 4)
    packed = lanes.pack(np.ones((2, 130, 2)), fill=-7.0)
    valid = lanes.valid()
    assert valid.shape == (lanes.batches, LANES, 4, 1, 1) and valid.dtype == np.float32
    padding = valid[..., 0, 0] == 0
    assert padding.sum() == lanes.batches * LANES * 4 - 260
    assert np.all(packed[padding] == -7.0) and np.all(packed[~padding] == 1.0)
    assert np.array_equal(padding, lanes.pixel_of() < 0)
    np.testing.assert_array_equal(lanes.unpack(valid), np.ones((2, 130)))


def test_pack_dtype_keeps_int32_bit_patterns():
    lanes = Lanes(1, 3, 1)
    words = np.array([[1, 2**31 + 5, 2**32 - 1]], np.uint32)
    packed = lanes.pack(words.view(np.int32), dtype=np.int32)
    assert packed.dtype == np.int32
    np.testing.assert_array_equal(lanes.unpack(packed).view(np.uint32), words)


def test_unpack_takes_kernel_tile_shapes():
    lanes = Lanes(2, 200, 2)
    values = _rays(2, 200)
    rows = lanes.pack(values).reshape(lanes.batches, LANES, 2, 3, 1)
    np.testing.assert_array_equal(lanes.unpack(rows, 3), values)
    with pytest.raises(ValueError, match='width'):
        lanes.unpack(rows)
    with pytest.raises(ValueError):
        lanes.unpack(rows, 2)
    with pytest.raises(ValueError):
        lanes.unpack(rows[:, :64])
    with pytest.raises(ValueError):
        lanes.unpack(rows[:1])


def test_pack_checks_shape():
    lanes = Lanes(2, 5, 1)
    with pytest.raises(ValueError):
        lanes.pack(np.zeros((2, 6)))
    with pytest.raises(ValueError):
        lanes.pack(np.zeros(10))
    with pytest.raises(ValueError):
        lanes.pack(np.zeros((2, 5, 3, 1)))


@pytest.mark.parametrize('nenv,count,G', [(1, 5, 1), (3, 129, 2), (2, 300, 4), (0, 4, 2)])
def test_tables_follow_the_environment_of_each_group(nenv, count, G):
    lanes = Lanes(nenv, count, G)
    rng = np.random.default_rng(3)
    values = rng.uniform(-1.0, 1.0, (nenv, 4, 9))
    broadcast = lanes.tables(values)
    per_lane = lanes.tables(values, lanes=LANES)
    assert broadcast.shape == (lanes.batches, 1, G, 4, 9) and broadcast.dtype == np.float32
    assert per_lane.shape == (lanes.batches, LANES, G, 4, 9) and per_lane.flags.c_contiguous
    env_of = lanes.env_of()
    for launch in range(lanes.batches):
        for group in range(G):
            env = env_of[launch, group]
            expected = np.zeros((4, 9), np.float32) if env < 0 else values[env].astype(np.float32)
            np.testing.assert_array_equal(broadcast[launch, 0, group], expected)
            np.testing.assert_array_equal(per_lane[launch, :, group], np.broadcast_to(expected, (LANES, 4, 9)))


def test_tables_check_their_arguments():
    lanes = Lanes(2, 5, 1)
    with pytest.raises(ValueError):
        lanes.tables(np.zeros((3, 4, 9)))
    with pytest.raises(ValueError):
        lanes.tables(np.zeros((2, 4)))
    with pytest.raises(ValueError):
        lanes.tables(np.zeros((2, 4, 9)), lanes=64)
    with pytest.raises(ValueError):
        lanes.tables(np.zeros((2, 4, 9)), lanes=True)


def test_index_tables_dtypes_and_shapes():
    lanes = Lanes(2, 130, 2)
    assert lanes.env_of().shape == (lanes.batches, 2) and lanes.env_of().dtype == np.int64
    assert lanes.pixel_of().shape == (lanes.batches, LANES, 2) and lanes.pixel_of().dtype == np.int64
    np.testing.assert_array_equal(lanes.env_of(), [[0, 0], [1, 1]])
    assert np.sort(lanes.pixel_of()[lanes.pixel_of() >= 0]).tolist() == sorted(list(range(130)) * 2)


def test_empty_layouts():
    for lanes in (Lanes(0, 5, 2), Lanes(3, 0, 1)):
        assert lanes.pack(np.zeros((lanes.nenv, lanes.count, 3))).shape == (0, LANES, lanes.G, 1, 3)
        assert lanes.unpack(np.zeros((0, LANES, lanes.G, 1, 3)), 3).shape == (lanes.nenv, lanes.count, 3)
        assert lanes.valid().shape == (0, LANES, lanes.G, 1, 1)
        assert lanes.env_of().shape == (0, lanes.G)
        assert lanes.tables(np.zeros((lanes.nenv, 2, 3))).shape == (0, 1, lanes.G, 2, 3)


# Residency in the NKI simulator, with the film kernels


def _film(nenv=2, count=200, G=2, seed=0):
    rng = np.random.default_rng(seed)
    total = rng.uniform(0.0, 4.0, (nenv, count, 3)).astype(np.float32)
    value = rng.uniform(0.0, 2.0, (nenv, count, 3)).astype(np.float32)
    mask = rng.random((nenv, count)) < 0.7
    return Lanes(nenv, count, G), total, value, mask


def _loaded(lanes, total, value, mask):
    from neuron_sim.render.pathtrace.pathtrace_device.kernel import Residency

    resident = Residency('sim')
    resident.put('total', lanes.pack(total))
    resident.put('value', lanes.pack(value))
    resident.put('valid', lanes.pack(mask.astype(np.float32)))
    return resident


_PORTS = {'total': 'total', 'value': 'value', 'valid': 'valid'}


@pytest.mark.simulator
def test_residency_run_and_get_match_the_reference():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel as film
    from neuron_sim.render.pathtrace.pathtrace_film import reference

    lanes, total, value, mask = _film()
    resident = _loaded(lanes, total, value, mask)
    assert resident.device == 'sim'
    assert resident.uploads == 3 * lanes.batches
    assert resident.bytes_in == 4 * lanes.batches * LANES * lanes.G * (3 + 3 + 1)
    resident.run(film.build('accumulate', lanes.G), _PORTS, {'total': 'next'})
    assert resident.launches == lanes.batches and resident.downloads == 0
    result = resident.get('next')
    assert result.shape == (lanes.batches, LANES, lanes.G, 1, 3) and result.dtype == np.float32
    assert resident.downloads == lanes.batches and resident.bytes_out == result.nbytes
    np.testing.assert_array_equal(lanes.unpack(result, 3), reference.accumulate(total, value, mask))
    np.testing.assert_array_equal(lanes.unpack(resident.get('total'), 3), total)


@pytest.mark.simulator
def test_residency_swap_and_buffer_reuse():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel as film
    from neuron_sim.render.pathtrace.pathtrace_film import reference

    lanes, total, value, mask = _film(3, 129, 2, seed=1)
    resident = _loaded(lanes, total, value, mask)
    kernel = film.build('accumulate', lanes.G)
    expected = total
    for _ in range(3):
        resident.run(kernel, _PORTS, {'total': 'next'})
        resident.swap('total', 'next')
        expected = reference.accumulate(expected, value, mask)
    assert resident.names() == ('total', 'value', 'valid', 'next')
    assert resident.uploads == 3 * lanes.batches and resident.launches == 3 * lanes.batches
    np.testing.assert_allclose(lanes.unpack(resident.get('total'), 3), expected, rtol=1e-6)
    resident.run(film.build('resolve', lanes.G, count=3, exposure=2.0), {'total': 'total'}, {'linear': 'linear'})
    np.testing.assert_allclose(lanes.unpack(resident.get('linear'), 3),
                               reference.resolve(expected, 3, 2.0), rtol=1e-6)
    resident.drop('next', 'linear')
    assert resident.names() == ('total', 'value', 'valid')
    with pytest.raises(KeyError):
        resident.get('next')
    resident.drop()
    assert resident.names() == ()


@pytest.mark.simulator
def test_residency_runs_some_launches():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel as film

    lanes, total, value, mask = _film(2, 300, 2, seed=2)
    resident = _loaded(lanes, total, value, mask)
    kernel = film.build('accumulate', lanes.G)
    with pytest.raises(ValueError, match='already holds'):
        resident.run(kernel, _PORTS, {'total': 'next'}, batches=[0])
    resident.put('next', lanes.pack(np.full_like(total, -1.0), fill=-1.0))
    resident.run(kernel, _PORTS, {'total': 'next'}, batches=[1])
    assert resident.launches == 1
    result = resident.get('next')
    reference = lanes.pack(np.where(mask[..., None], total + value, total))
    np.testing.assert_array_equal(result[1], reference[1])
    assert np.all(result[0] == -1.0) and np.all(result[2:] == -1.0)
    with pytest.raises(IndexError):
        resident.run(kernel, _PORTS, {'total': 'next'}, batches=[lanes.batches])


@pytest.mark.simulator
def test_residency_checks_tile_bytes_and_ports():
    from neuron_sim.render.pathtrace.pathtrace_film import kernel as film

    lanes, total, value, mask = _film(1, 100, 1)
    resident = _loaded(lanes, total, value, mask)
    kernel = film.build('accumulate', 1)
    resident.put('narrow', lanes.pack(value[..., :2]))
    with pytest.raises(ValueError, match='value'):
        resident.run(kernel, {**_PORTS, 'value': 'narrow'}, {'total': 'next'})
    resident.put('words', lanes.pack(value, dtype=np.int32))
    with pytest.raises(ValueError, match='value'):
        resident.run(kernel, {**_PORTS, 'value': 'words'}, {'total': 'next'})
    resident.put('rows', lanes.pack(value).reshape(lanes.batches, LANES, 1, 3, 1))
    resident.run(kernel, {**_PORTS, 'value': 'rows'}, {'total': 'next'})
    with pytest.raises(ValueError, match='missing'):
        resident.run(kernel, {'total': 'total', 'value': 'value'}, {'total': 'next'})
    with pytest.raises(ValueError, match='unknown'):
        resident.run(kernel, {**_PORTS, 'colour': 'value'}, {'total': 'next'})
    with pytest.raises(ValueError, match='unknown'):
        resident.run(kernel, _PORTS, {'linear': 'next'})
    with pytest.raises(ValueError, match='swap'):
        resident.run(kernel, _PORTS, {'total': 'total'})
    with pytest.raises(KeyError):
        resident.run(kernel, {**_PORTS, 'value': 'absent'}, {'total': 'next'})
    with pytest.raises(KeyError):
        resident.swap('total', 'absent')
    with pytest.raises(KeyError):
        resident.drop('absent')
    other = Lanes(2, 100, 1)
    resident.put('wide', other.pack(np.zeros((2, 100, 3))))
    with pytest.raises(ValueError, match='launch counts'):
        resident.run(kernel, {**_PORTS, 'value': 'wide'}, {'total': 'next'})
    with pytest.raises(TypeError):
        resident.put('', lanes.pack(value))
    with pytest.raises(ValueError):
        resident.put('scalar', np.float32(1.0))


@pytest.mark.simulator
def test_residency_counts_scope_launches_and_stays_in_the_simulator():
    from neuron_sim.render.pathtrace.pathtrace_device.kernel import Residency
    from neuron_sim.render.pathtrace.pathtrace_film import kernel as film
    from neuron_sim.runtime import executor

    lanes, total, value, mask = _film(2, 130, 2)
    kernel = film.build('accumulate', lanes.G)
    with executor.using('sim') as scope:
        resident = Residency()
        assert resident.device == 'sim'
        for name, array in (('total', total), ('value', value), ('valid', mask.astype(np.float32))):
            resident.put(name, lanes.pack(array))
        resident.run(kernel, _PORTS, {'total': 'next'})
    assert scope.launches == lanes.batches
    with executor.using('trn') as scope:
        resident.run(kernel, _PORTS, {'total': 'next'})
    assert scope.launches == 0 and resident.launches == 2 * lanes.batches
    assert Residency('simulator').device == 'sim'
    with pytest.raises(ValueError):
        Residency('cpu')


@pytest.mark.simulator
def test_residency_empty_buffers():
    from neuron_sim.render.pathtrace.pathtrace_device.kernel import Residency

    lanes = Lanes(0, 10, 2)
    resident = Residency('sim')
    resident.put('total', lanes.pack(np.zeros((0, 10, 3))))
    assert resident.get('total').shape == (0, LANES, 2, 1, 3)
    assert resident.uploads == 0 and resident.downloads == 0


@pytest.mark.simulator
def test_fit_halves_until_every_builder_fits():
    from neuron_sim.render.pathtrace.pathtrace_device.kernel import Residency
    from neuron_sim.runtime import conv

    seen = []

    def limited(limit):
        def builder(G):
            seen.append(G)
            if G > limit:
                raise conv.CapacityError(f'G={G} does not fit')
            return G
        return builder

    assert Residency.fit([limited(8), limited(8)]) == 8
    assert Residency.fit([limited(8), limited(2)]) == 2
    assert Residency.fit([limited(64)], largest=12) == 8
    assert Residency.fit([], largest=4) == 4
    seen.clear()
    with pytest.raises(conv.CapacityError):
        Residency.fit([limited(0)], largest=4)
    assert seen == [4, 2, 1]
    with pytest.raises(ValueError):
        Residency.fit([limited(8)], largest=0)
