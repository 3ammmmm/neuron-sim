"""Screen-space level-of-detail selection with hysteresis for visible renderer instances on Trainium.

The simulator cases of tests/render/export/test_render_instance_lod.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Each skipped test swaps a kernel helper in place to show the check detects it; the compiled program is
# cached by build key, so on the chip it would run the unmodified kernel.
replay('tests.render.export.test_render_instance_lod', globals(), skip=('test_corruption',))
