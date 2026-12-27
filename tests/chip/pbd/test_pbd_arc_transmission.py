"""pbd_arc_transmission on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.chains import test_pbd_arc_transmission as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
