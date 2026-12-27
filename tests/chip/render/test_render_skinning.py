"""Linear blend skinning of an external bind mesh from current rigid body poses on Trainium.

The simulator cases of tests/render/export/test_render_skinning.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_skinning', globals())
