"""Runtime latitude-longitude environment lighting for float32 pixel batches on Trainium.

The simulator cases of tests/render/lighting/test_environment_lighting.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Each skipped test swaps a kernel helper in place to show the check detects it; the compiled program is
# cached by build key, so on the chip it would run the unmodified kernel.
replay('tests.render.lighting.test_environment_lighting', globals(), skip=('test_detect_corruption',))
