"""Sample two committed rigid pose batches in current instance order on Trainium.

The simulator cases of tests/render/export/test_render_pose_sample.py, launched on a NeuronCore.
"""

import pytest

from tests.chip.render.entry import replay

pytestmark = pytest.mark.chip

replay('tests.render.export.test_render_pose_sample', globals())
