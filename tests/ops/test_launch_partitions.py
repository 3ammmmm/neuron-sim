"""``ns.ops.launch`` on a kernel that spans P = 4 partitions per environment.

One launch covers 128 / P = 32 environments. Each input is laid out by its port's placement and each output
tile is put back into environments with ``Placement.join``, so row k of every result is environment k. The
first tests use a NumPy stand-in for the kernel and need no toolchain; the last compares ``ops.launch`` with
``Kernel.simulate`` on a ``conv.Kernel`` in the simulator.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.ops import adapters
from neuron_sim.runtime import layout
from neuron_sim.runtime.layout import Placement

P = 4
COUNT = 10
ROWS = layout.wide_rows(COUNT, P)
ENVS = 128 // P


class _WideKernel:
    """A stand-in with the launch interface of ``conv.Kernel`` with P = 4 and tiles in the ``Context`` form."""

    segment = 'test_wide'
    G = 1
    partitions = P
    reads = ('x', 'm')
    writes = ('x', 'y', 's', 'c')
    input_names = None
    output_names = None
    port_tiles = {'x': 'wide', 'y': 'wide', 's': 'replicated', 'c': 'compact'}
    shapes = ((128, 1, ROWS, 3), (128, 1, 2))
    batch_envs = ENVS

    def __init__(self, flat=False):
        self.flat = flat
        self.launches = 0

    def placement(self, port):
        return Placement(P, self.port_tiles.get(port, 'replicated'))

    def batches(self, d):
        for start in range(0, d.nenv, ENVS):
            indices = np.arange(start, start + ENVS)
            indices[indices >= d.nenv] = 0
            yield tuple(np.ascontiguousarray(self.placement(name).spread(getattr(d, name)[indices]),
                                             dtype=np.float32).reshape(shape)
                        for name, shape in zip(self.reads, self.shapes, strict=True))

    def simulate_batch(self, x, m):
        self.launches += 1
        y = x + 1
        if self.flat:
            y = y.reshape(128, -1)
        return 2 * x, y, 3 * m, 5 * m[::P]


def _ports(nenv):
    env = np.arange(nenv, dtype=np.float32)[:, None, None]
    x = env * 100 + np.arange(COUNT * 3, dtype=np.float32).reshape(COUNT, 3)
    m = np.arange(nenv, dtype=np.float32)[:, None] * 10 + np.arange(2, dtype=np.float32)
    return x, m


@pytest.mark.parametrize('nenv', [1, 32, 37, 70])
def test_launch_returns_one_row_per_environment(nenv):
    kernel = _WideKernel()
    x, m = _ports(nenv)
    result = ops.launch(kernel, device='simulator', x=x, m=m)
    assert kernel.launches == -(-nenv // ENVS)
    np.testing.assert_array_equal(result['x'], 2 * x)
    np.testing.assert_array_equal(result['s'], 3 * m)
    np.testing.assert_array_equal(result['c'], 5 * m)
    assert result['y'].shape == (nenv, ROWS * P, 3)
    np.testing.assert_array_equal(result['y'][:, :COUNT], x + 1)
    # A wide output with no input of the same name keeps its padding: copies of the first element here.
    np.testing.assert_array_equal(result['y'][:, COUNT:], np.repeat(x[:, :1] + 1, ROWS * P - COUNT, axis=1))


def test_a_flat_wide_output_without_its_tail_is_refused():
    x, m = _ports(5)
    with pytest.raises(ValueError, match='the wide output y'):
        adapters.launch_ports(_WideKernel(flat=True), {'x': x, 'm': m})


def test_partitions_one_keeps_the_old_reshape():
    tile = np.arange(128 * 2 * 3, dtype=np.float32).reshape(128, 2, 3)
    np.testing.assert_array_equal(adapters._per_environment(tile, 2), tile.reshape(256, 3))


@pytest.mark.simulator
def test_launch_matches_kernel_simulate():
    from neuron_sim.runtime import conv
    from neuron_sim.types import make_data_class

    def function(x, m):
        return 2 * x, 3 * m, 5 * m.reshape(128, 2)[::P]

    tiles = {'x': 'wide', 'out': 'wide', 'copy': 'replicated', 'low': 'compact'}
    kernel = conv.Kernel('test_wide', ('x', 'm'), ('out', 'copy', 'low'), 1, {'Vector': 3}, 64, None,
                         ((128, 1, ROWS, 3), (128, 1, 2)), partitions=P, port_tiles=tiles)
    kernel.simulate_batch = lambda *args: function(*args)
    nenv = 45
    x, m = _ports(nenv)
    names = ('x', 'm', 'out', 'copy', 'low')
    data = make_data_class(names)(nenv, np.float32, x=x, m=m, out=np.zeros_like(x), copy=np.zeros_like(m),
                                  low=np.zeros_like(m))
    simulated = kernel.simulate(data)
    launched = adapters.launch_ports(kernel, {'x': x, 'm': m})
    np.testing.assert_array_equal(launched['copy'], simulated.copy)
    np.testing.assert_array_equal(launched['low'], simulated.low)
    np.testing.assert_array_equal(launched['out'][:, :COUNT], simulated.out)
    assert SimpleNamespace(**launched).out.shape == (nenv, ROWS * P, 3)
