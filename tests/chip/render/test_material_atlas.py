"""Runtime material and mip rectangle lookup for packed RGB atlases on Trainium.

The simulator cases of tests/render/texture/test_material_atlas.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.texture.test_material_atlas', globals())
