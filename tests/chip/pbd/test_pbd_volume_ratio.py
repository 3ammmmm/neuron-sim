"""pbd_volume_ratio on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.shape import test_pbd_volume_ratio as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
