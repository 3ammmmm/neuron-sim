"""pbd_overlap_clusters on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.shape import test_pbd_overlap_clusters as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
