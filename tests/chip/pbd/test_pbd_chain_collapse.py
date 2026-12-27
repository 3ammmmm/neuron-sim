"""pbd_chain_collapse on Trainium: its simulator tests with every kernel launch on the chip."""

from tests.pbd.chains import test_pbd_chain_collapse as unit
from tests.support.chip_rerun import export

globals().update(export(unit))
