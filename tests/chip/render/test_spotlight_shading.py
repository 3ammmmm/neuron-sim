"""Spotlight cone weights, percentage-closer shadows and linear direct lighting of surface points on Trainium.

The simulator cases of tests/render/lighting/test_spotlight_shading.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Each skipped test swaps a kernel helper in place to show the check detects it; the compiled program is
# cached by build key, so on the chip it would run the unmodified kernel.
replay('tests.render.lighting.test_spotlight_shading', globals(), skip=('test_wrong_diffuse_port',))
