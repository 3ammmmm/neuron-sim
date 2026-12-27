"""Thin-surface shading with independent front and back materials and opposite-side transmission on Trainium.

The simulator cases of tests/render/core/test_two_sided_material.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Each skipped test swaps a kernel helper in place to show the check detects it; the compiled program is
# cached by build key, so on the chip it would run the unmodified kernel.
replay('tests.render.core.test_two_sided_material', globals(), skip=('test_nki_wrong_cross',))
