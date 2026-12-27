"""pbd_hanging_nodes on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.scheduling import test_pbd_hanging_nodes as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
