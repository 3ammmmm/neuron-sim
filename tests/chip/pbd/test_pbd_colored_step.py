"""pbd_colored_step on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.scheduling import test_pbd_colored_step as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
