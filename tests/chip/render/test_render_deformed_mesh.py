"""World positions, unit normals and bounds of one deforming external mesh per environment on Trainium.

The simulator cases of tests/render/export/test_render_deformed_mesh.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_deformed_mesh', globals())
