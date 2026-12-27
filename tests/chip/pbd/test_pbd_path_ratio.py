"""pbd_path_ratio on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.chains import test_pbd_path_ratio as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
