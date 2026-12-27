"""Two-frame screen-space motion of packed renderer instances matched by identity, on Trainium.

The simulator cases of tests/render/export/test_render_motion.py, launched on a NeuronCore. ``test_motion`` counts
simulator calls there; here it counts the launches on the chip.
"""

import numpy as np
import pytest

from tests.chip.render import entry
from tests.render.export import test_render_motion as cases

pytestmark = pytest.mark.chip


@pytest.mark.simulator
@pytest.mark.parametrize('case', cases.CASES)
def test_motion(case):
    from neuron_sim.render.export.render_motion import kernel as motion

    args = cases.scene(case)
    expected = cases.reference(args)
    before = entry.launches()
    with np.errstate(invalid='ignore'):
        if case == 'grouped':
            spec, data = motion.bind(*args)
            result = motion.build(spec, G=2).simulate(data)
            actual = motion.RenderMotion(*(getattr(result, name) for name in expected._fields))
        else:
            actual = motion.render_motion(*args)
    assert entry.launches() - before == (len(args[0].count) + 127) // 128
    cases.check_readback(case, actual, expected)


entry.replay(cases.__name__, globals())
