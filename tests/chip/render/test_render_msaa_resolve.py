"""Resolve linear multisample buffers with one masked record update per sample slot on Trainium.

The simulator cases of tests/render/texture/test_render_msaa_resolve.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

# Each skipped test swaps a kernel helper in place to show the check detects it; the compiled program is
# cached by build key, so on the chip it would run the unmodified kernel.
replay('tests.render.texture.test_render_msaa_resolve', globals(), skip=('test_nki_reject_split_record',))
