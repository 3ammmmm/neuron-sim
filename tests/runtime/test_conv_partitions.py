"""The launch loop of a kernel that spans P SBUF partitions per environment, against host models.

``Kernel.partitions`` (P) defaults to 1, which keeps today's layout, launch count and build key. With P > 1
``Kernel.batches`` lays each input out by its port's tile and a launch covers ``128 / P`` environments, so
``ceil(nenv * P / 128)`` launches cover the batch; ``Kernel.simulate`` reads the outputs back the same way.
The last tests run a per-element kernel on wide tiles in the NKI simulator and compare it with NumPy.
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.runtime.layout import Placement
from neuron_sim.types import make_data_class

COUNT = 10
NAMES = ('test_points', 'test_speed', 'test_limit', 'test_out', 'test_copy', 'test_low')


def _data(nenv):
    base = np.arange(nenv, dtype=np.float32)[:, None]
    values = dict(test_points=(base[:, :, None] * 100 + np.arange(COUNT * 3, dtype=np.float32).reshape(COUNT, 3)),
                  test_speed=base * 10 + np.arange(2, dtype=np.float32),
                  test_limit=-base - np.arange(2, dtype=np.float32),
                  test_out=np.zeros((nenv, COUNT, 3), np.float32),
                  test_copy=np.zeros((nenv, 2), np.float32),
                  test_low=np.zeros((nenv, 2), np.float32))
    return make_data_class(NAMES)(nenv, np.float32, **values)


def _kernel(P, function=None, G=1):
    from neuron_sim.runtime import conv

    rows = layout.wide_rows(COUNT, P)
    shapes = ((128, rows * 3), (128, 2), (128 // P, 2)) if P > 1 else ((128, G * COUNT * 3), (128, G * 2),
                                                                      (128, G * 2))
    tiles = {'test_points': 'wide', 'test_limit': 'compact', 'test_out': 'wide', 'test_low': 'compact'}
    options = dict(partitions=P, port_tiles=tiles) if P > 1 else {}
    return conv.Kernel('test_wide', ('test_points', 'test_speed', 'test_limit'), ('test_out', 'test_copy', 'test_low'),
                       G, {'Vector': 3}, 64, function, shapes, **options)


@pytest.mark.simulator
def test_context_partitions():
    from neuron_sim.runtime import conv

    assert conv.Context(2).partitions == 1
    cx = conv.Context(1, partitions=4)
    assert cx.partitions == 4 and cx.wide_rows(10) == 3 and cx.wide_rows(8) == 2
    tile = cx.temp(cx.wide_rows(10), 3)
    assert cx.shapes[tile.slot] == (128, 1, 3, 3)
    with pytest.raises(ValueError, match='G and P cannot both exceed 1'):
        conv.Context(2, partitions=2)
    with pytest.raises(ValueError, match='divides 128'):
        conv.Context(1, partitions=3)


@pytest.mark.simulator
@pytest.mark.parametrize('G', [1, 2])
def test_one_partition_is_unchanged(G):
    kernel = _kernel(1, G=G)
    assert kernel.partitions == 1 and kernel.port_tiles == {} and kernel.port_fills == {}
    assert kernel.placement('test_points') is layout.DEFAULT_PLACEMENT
    assert kernel.batch_envs == 128 * G
    assert kernel._placement_key() == ()
    assert len(kernel.build_key) == 10
    data = _data(300)
    batch = 128 * G
    batches = list(kernel.batches(data))
    assert len(batches) == -(-300 // batch)
    for number, args in enumerate(batches):
        indices = np.arange(number * batch, (number + 1) * batch)
        indices[indices >= 300] = 0
        for name, shape, array in zip(kernel.reads, kernel.shapes, args, strict=True):
            np.testing.assert_array_equal(array, getattr(data, name)[indices].reshape(shape))


@pytest.mark.simulator
def test_build_key_names_the_layout():
    plain, wide = _kernel(1), _kernel(4)
    assert plain.build_key[-1] != wide.build_key[-1]
    assert wide.build_key[-1][:2] == ('partitions', 4)
    other = _kernel(4)
    other.port_tiles = {**other.port_tiles, 'test_speed': 'compact'}
    assert other.build_key != wide.build_key


@pytest.mark.simulator
def test_kernel_checks_its_layout():
    """Layout options are checked when the kernel is made, naming the segment and the port."""
    from neuron_sim.runtime import conv

    def make(G=1, **options):
        return conv.Kernel('test_wide', ('test_points',), ('test_out',), G, {'Vector': 1}, 64, None, (), **options)

    with pytest.raises(ValueError, match='test_wide: G 2, partitions 4'):
        make(2, partitions=4)
    with pytest.raises(ValueError, match='test_wide: G 1, partitions 3'):
        make(partitions=3)
    with pytest.raises(ValueError, match="test_wide: port test_points has tile 'env'"):
        make(partitions=4, port_tiles={'test_points': 'env'})
    with pytest.raises(ValueError, match="test_wide: port test_points has tile 'wdie'"):
        make(partitions=4, port_tiles={'test_points': 'wdie'})
    with pytest.raises(ValueError, match='test_wide: port test_out has a fill but is not a "wide" port'):
        make(partitions=4, port_tiles={'test_points': 'wide'}, port_fills={'test_out': 0.0})
    with pytest.raises(ValueError, match='test_wide: port test_points: tile fill cannot be NaN'):
        make(partitions=4, port_tiles={'test_points': 'wide'}, port_fills={'test_points': float('nan')})
    kernel = make(partitions=4, port_tiles={'test_points': 'wide'}, port_fills={'test_points': -1})
    assert kernel.placement('test_points') == Placement(4, 'wide', -1.0)
    assert kernel.placement('test_out') == Placement(4, 'replicated')
    assert make(2).partitions == 1


@pytest.mark.simulator
@pytest.mark.parametrize('P,nenv', [(4, 70), (4, 32), (128, 3), (2, 1)])
def test_wide_batches(P, nenv):
    kernel = _kernel(P)
    envs = 128 // P
    rows = layout.wide_rows(COUNT, P)
    assert kernel.batch_envs == envs
    assert kernel.placement('test_points') == Placement(P, 'wide')
    assert kernel.placement('test_speed') == Placement(P, 'replicated')
    assert kernel.placement('test_limit') == Placement(P, 'compact')
    data = _data(nenv)
    batches = list(kernel.batches(data))
    assert len(batches) == layout.batch_count(nenv, 1, P) == -(-nenv * P // 128)
    for number, (points, speed, limit) in enumerate(batches):
        assert points.shape == (128, rows * 3) and speed.shape == (128, 2) and limit.shape == (envs, 2)
        indices = np.arange(number * envs, (number + 1) * envs)
        indices[indices >= nenv] = 0
        grid = points.reshape(128, rows, 3)
        for local, env in enumerate(indices):
            for element in range(rows * P):
                expected = data.test_points[env, element if element < COUNT else 0]
                np.testing.assert_array_equal(grid[local * P + element % P, element // P], expected)
            np.testing.assert_array_equal(speed[local * P:(local + 1) * P],
                                          np.broadcast_to(data.test_speed[env], (P, 2)))
            np.testing.assert_array_equal(limit[local], data.test_limit[env])


def _host_model(P):
    """What the kernel computes, applied to its physical arguments: per element, so the layout carries it."""
    def launch(points, speed, limit):
        return 2 * points, speed + 1, limit - 1
    return launch


@pytest.mark.simulator
@pytest.mark.parametrize('P,nenv', [(4, 70), (128, 3), (64, 5)])
def test_simulate_reads_outputs_back(P, nenv, monkeypatch):
    kernel = _kernel(P)
    launches = []

    def simulate_batch(*args):
        launches.append(args)
        return _host_model(P)(*args)

    monkeypatch.setattr(kernel, 'simulate_batch', simulate_batch)
    data = _data(nenv)
    result = kernel.simulate(data)
    assert len(launches) == layout.batch_count(nenv, 1, P)
    np.testing.assert_array_equal(result.test_out, 2 * data.test_points)
    np.testing.assert_array_equal(result.test_copy, data.test_speed + 1)
    np.testing.assert_array_equal(result.test_low, data.test_limit - 1)
    np.testing.assert_array_equal(result.test_points, data.test_points)


@pytest.mark.simulator
def test_dispatch_counts_partition_launches(monkeypatch):
    from neuron_sim.runtime import conv

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco><option timestep="0.5"/></mujoco>'))
    kernel = _kernel(4)
    monkeypatch.setattr(kernel, 'simulate_batch', _host_model(4))
    monkeypatch.setattr(conv.ops, 'locate', lambda name, role: SimpleNamespace(build=lambda m, G: kernel))
    data = _data(70)
    result, info = conv.run_segment(model, data, 'test_wide')
    assert info['instructions'] == {'Vector': 3 * 3}
    np.testing.assert_array_equal(result.test_out, 2 * data.test_points)


def _scale_kernel(P):
    """One per-element kernel on a wide tile: ``test_out = 2 * test_points``, built with ``Context(1, P)``."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv

    cx = conv.Context(1, partitions=P)
    source = cx.temp(cx.wide_rows(COUNT), 3)
    result = cx.binary('scale', source, 2.0)
    shapes, ops, index = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def scale(points):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=points)
        conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[index])
        return out

    options = dict(partitions=P, port_tiles={'test_points': 'wide', 'test_out': 'wide'}) if P > 1 else {}
    return conv.Kernel('test_wide_scale', ('test_points',), ('test_out',), 1, cx.instructions, cx.peak, scale,
                       (shapes[0],), **options)


@pytest.mark.simulator
@pytest.mark.parametrize('P,nenv', [(1, 5), (4, 5), (4, 70), (128, 2)])
def test_wide_tile_kernel_matches_numpy(P, nenv):
    kernel = _scale_kernel(P)
    assert kernel.shapes[0] == (128, 1, layout.wide_rows(COUNT, P), 3)
    data = _data(nenv)
    result = kernel.simulate(data)
    np.testing.assert_array_equal(result.test_out, 2 * data.test_points)


@pytest.mark.simulator
def test_partitions_agree_with_one_partition():
    data = _data(7)
    expected = _scale_kernel(1).simulate(data).test_out
    for P in (2, 8, 128):
        np.testing.assert_array_equal(_scale_kernel(P).simulate(data).test_out, expected, err_msg=str(P))
