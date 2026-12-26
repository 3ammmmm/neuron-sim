"""Shared heightfield cell corners, in counterclockwise order from lower left."""

import numpy as np

CELL_CORNERS = np.array(((0, 0), (1, 0), (1, 1), (0, 1)), dtype=np.int32)
CELL_CORNERS.flags.writeable = False
