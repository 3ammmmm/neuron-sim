"""World-anchored, rotation-stable directional shadow cascades on Trainium.

The simulator cases of tests/render/lighting/test_shadow_stable_cascades.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.lighting.test_shadow_stable_cascades', globals())
