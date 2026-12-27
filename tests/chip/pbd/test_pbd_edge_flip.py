"""pbd_edge_flip on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.scheduling import test_pbd_edge_flip as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
