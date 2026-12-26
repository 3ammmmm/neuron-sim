"""Cross-check native launch addresses and independent row-major pixel labels.
"""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.render.core.raster_camera_bindings import build
from tests.render.core.test_raster import OUTPUTS, scene

# build traces the raster leaf ports with the NKI compiler frontend, so every test needs nki
pytestmark = pytest.mark.simulator

EYES = {
    'front': '<camera name="front" pos="0 0 4" resolution="19 9" fovy="45"/>',
    'back': '<camera name="back" pos="1 0 4" xyaxes="1 0 0 0 -1 0" resolution="19 9" fovy="80"/>',
}
PLANE = '<geom type="plane" size="1 1 .1"/>'


@pytest.fixture(scope='module')
def pair():
    return scene(''.join(EYES.values()) + PLANE, np.float32, 3)[2:]


@pytest.fixture(scope='module')
def other():
    world = ('<camera pos="-2 0 4" resolution="10 17" fovy="60"/>'
             '<geom type="plane" size="0 0 .1"/>' + PLANE)
    return scene(world, np.float64)[2]


@pytest.fixture(scope='module')
def plan(pair, other):
    return build((pair[0], other), 3)


@pytest.mark.parametrize('module', ['_raster_setup', 'raster'])
def test_real_leaf_ports(pair, plan, module):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster

    module = {'_raster_setup': _raster_setup, 'raster': raster}[module]
    model, data = pair
    camera = plan.cameras[0]
    leaf = module.build(model)
    setup = module is _raster_setup
    spec = camera.setup if setup else camera.image
    assert spec.sbuf_peak == leaf.sbuf_peak
    assert tuple(port.name for port in spec.outputs) == leaf.writes
    assert tuple(name for name in spec.sources if name in leaf.reads) == leaf.reads
    args = next(leaf.batches(data))
    values = leaf.simulate_batch(*args)
    for ports, arrays in ((spec.inputs, args), (spec.outputs, values)):
        for port, array in zip(ports, arrays, strict=True):
            assert (port.shape, port.dtype) == (array.shape, array.dtype)
    if setup:
        assert camera.spans == leaf.spans and camera.batch_size == leaf.batch_size
        assert camera.capacity == values[0].shape[-1]
        assert np.all(values[3][0:6:2].sum(axis=-1) > 0)
        assert not values[3][1:6:2].any()
        assert np.all(values[0][1:6:2] == -1)
        for frame in plan.frames[::3]:
            packet = frame.coefficients(0, 0)
            launch, *key = packet.address
            assert launch == 0
            primitive = frame.primitive(values[0][tuple(key)])
            assert frame.resolve(0, 0, primitive, packet) == 0
    else:
        assert tuple(port.name for port in spec.outputs[:4]) == OUTPUTS
        assert camera.counter == leaf.counter


def test_camera_swap_and_pose_sources(pair):
    swapped = scene(EYES['back'] + EYES['front'] + PLANE, np.float32)[2]
    original = build(pair[0], 1)
    reverse = build(swapped, 1)
    assert not np.array_equal(*[cam.coordinates for cam in original.cameras])
    for cam, frame in enumerate(reverse.frames):
        previous = original.cameras[1 - cam]
        assert frame.pose == (0, 0, cam)
        np.testing.assert_array_equal(frame.camera.coordinates, previous.coordinates)
        np.testing.assert_array_equal(frame.camera.directions, previous.directions)
        np.testing.assert_array_equal(swapped.cam_pos[cam], previous.model.cam_pos[1 - cam])
        assert frame.start == cam * 171


def test_native_batches(pair):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster

    model, _ = pair
    plan = build(model, 129)
    setup, image = _raster_setup.build(model), raster.build(model)
    data = scene(''.join(EYES.values()) + PLANE, np.float32, 129)[3]
    positions = data.cam_xpos.copy()
    positions[:, :, 0] = np.arange(258).reshape(129, 2)
    batch = data.replace(cam_xpos=positions)
    fronts, images = tuple(setup.batches(batch)), tuple(image.batches(batch))
    for label, frame in enumerate(plan.frames):
        launch, row, group = frame.setup_address
        args = fronts[launch]
        assert args[2][row, group, 0, 0] == label
        np.testing.assert_array_equal(args[4][row, group], frame.camera.coordinates)
        launch, member = frame.image_address
        args = images[launch]
        assert args[2][0, member, 0, 0] == label
        np.testing.assert_array_equal(args[5][:, member], frame.camera.directions.transpose(1, 0, 2))


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('nenv', [1, 3, 9])
def test_round_trip_labels(pair, other, reverse, nenv):
    sources = (pair[0], other)
    sizes = [(19, 9), (19, 9), (10, 17)]
    if reverse:
        sources = sources[::-1]
        sizes.reverse()
    plan = build(sources, nenv)
    assert plan.size == nenv * 512
    labels = np.full(plan.size, -1)
    expected = []
    for number, (width, height) in enumerate(sizes * nenv):
        frame = plan.frames[number]
        assert frame.env == number // 3
        assert (frame.camera.width, frame.camera.height) == (width, height)
        assert frame.start == len(expected)
        for row, col in np.ndindex(height, width):
            tile = row // 8 * ((width + 15) // 16) + col // 16
            lane = row % 8 * 16 + col % 16
            label = number * 4096 + tile * 128 + lane
            expected.append(label)
            address = frame.target(tile, lane)
            assert labels[address] == -1
            labels[address] = label
            assert plan.locate(address) == (frame, tile, lane)
            assert frame.image_index(tile, lane) == (frame.image_address[0], lane, frame.image_address[1], tile)
        assert frame.stop == len(expected)
    np.testing.assert_array_equal(labels, expected)


def test_scene_identity(plan):
    front, back, side = plan.frames[:3]
    assert [frame.pose for frame in (front, back, side)] == [(0, 0, 0), (0, 0, 1), (1, 0, 0)]
    for frame, geom in ((front, 0), (back, 0), (side, 1)):
        last = frame.camera.capacity - 1
        assert frame.resolve(0, last, frame.primitive(0), frame.coefficients(0, last)) == geom
    assert side.resolve(0, 0, side.primitive(2), side.coefficients(0, 0)) == 0


@pytest.mark.parametrize('name,channels', tuple(zip(OUTPUTS, (1, 1, 3, 3), strict=True)))
def test_field_intervals(plan, name, channels):
    for env in range(3):
        for cam, (start, stop) in enumerate(((0, 171), (171, 342), (342, 512))):
            frame = plan.frames[env * 3 + cam]
            assert frame.field_range(name) == range((env * 512 + start) * channels, (env * 512 + stop) * channels)
    with pytest.raises(ValueError, match='image field'):
        plan.frames[0].field_range('overflow_count')


@pytest.mark.parametrize('other_frame', [1, 2, 3])
@pytest.mark.parametrize('swap', ['coefficients', 'primitive'])
def test_reject_foreign_owner(plan, other_frame, swap):
    frame, foreign = plan.frames[0], plan.frames[other_frame]
    primitive = (foreign if swap == 'primitive' else frame).primitive(0)
    packet = (foreign if swap == 'coefficients' else frame).coefficients(0, 0)
    with pytest.raises(ValueError, match='foreign'):
        frame.resolve(0, 0, primitive, packet)


@pytest.mark.parametrize('tile,slot', [(0, 1), (1, 0)])
def test_reject_shifted_packet(plan, tile, slot):
    frame = plan.frames[0]
    with pytest.raises(ValueError, match='coefficient'):
        frame.resolve(0, 0, frame.primitive(0), frame.coefficients(tile, slot))


@pytest.mark.parametrize('tile,lane', [(1, 3), (2, 16), (3, 127), (-1, 0), (4, 0), (0, -1), (0, 128)])
def test_no_edge_write(plan, tile, lane):
    with pytest.raises(ValueError):
        plan.frames[0].image_index(tile, lane)


@pytest.mark.parametrize('index', [1, 3, 8])
def test_no_frame_overlap(plan, index):
    frames = list(plan.frames)
    frames[index] = replace(frames[index], start=frames[index - 1].stop - 1)
    with pytest.raises(ValueError, match='overlap'):
        replace(plan, frames=tuple(frames))


def test_exclusive_limits(plan):
    frame = plan.frames[0]
    for address in (-1, plan.size):
        with pytest.raises(ValueError):
            plan.locate(address)
    for local in (-1, 2):
        with pytest.raises(ValueError):
            frame.primitive(local)
    with pytest.raises(ValueError):
        frame.coefficients(0, frame.camera.capacity)
