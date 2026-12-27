"""First-order directional lighting sampled from a regular world-space probe lattice on Trainium.

The simulator cases of tests/render/lighting/test_light_probe_grid.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_light_probe_grid', globals())
