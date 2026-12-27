"""pbd_directional_damping on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.core import test_pbd_directional_damping as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
