"""Project dynamic cubemaps onto nine real harmonics and recover diffuse light on Trainium.

The simulator cases of tests/render/lighting/test_environment_diffuse.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Each skipped test swaps a kernel helper in place to show the check detects it; the compiled program is
# cached by build key, so on the chip it would run the unmodified kernel.
replay('tests.render.lighting.test_environment_diffuse', globals(), skip=('test_nki_detect_fixed_coefficients',))
