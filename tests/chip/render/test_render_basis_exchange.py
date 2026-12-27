"""Exchange the world units and axes of a batched external-renderer frame on Trainium.

The simulator cases of tests/render/export/test_render_basis_exchange.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_basis_exchange', globals())
