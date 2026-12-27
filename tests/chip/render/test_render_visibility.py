"""Per-camera conservative bounding box culling with stable packing of visible instances on Trainium.

The simulator cases of tests/render/export/test_render_visibility.py, launched on a NeuronCore. Its ``run`` fixture
counts simulator calls there; here it counts the launches on the chip.
"""

import numpy as np
import pytest

from neuron_sim.render.export.render_visibility.reference import render_visibility
from tests.chip.render import entry
from tests.render.export import test_render_visibility as cases

pytestmark = pytest.mark.chip


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator)])
def run():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export.render_visibility import kernel as visibility

    def check(args, group=1):
        with np.errstate(invalid='ignore'):
            expected = render_visibility(*args)
        if group == 1:
            before = entry.launches()
            result = visibility.render_visibility(*args)
            assert entry.launches() - before == (len(args[0]) + 127) // 128
            for name, actual, reference in zip(expected._fields, result, expected, strict=True):
                cases.compare(name, actual, reference)
            return result

        spec, data = visibility.bind(*args)
        kernel = visibility.build(spec, G=group)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches = [kernel.simulate_batch(*inputs) for inputs in kernel.batches(data)]
        assert len(batches) == (data.nenv + 128 * group - 1) // (128 * group)
        result = []
        for name, parts, reference in zip(expected._fields, zip(*batches, strict=True), expected, strict=True):
            host = getattr(data, name)
            physical = np.concatenate(parts).reshape(-1, *host.shape[1:])
            padding = physical[data.nenv:]
            np.testing.assert_array_equal(padding, np.broadcast_to(physical[0], padding.shape))
            actual = physical[tuple(slice(length) for length in reference.shape)]
            if name == 'visible':
                cases.compare(name, actual, reference.astype(np.int32))
                actual = actual.astype(bool)
            else:
                cases.compare(name, actual, reference)
            result.append(actual)
        return visibility.RenderVisibility(*result)

    return check


entry.replay(cases.__name__, globals())
