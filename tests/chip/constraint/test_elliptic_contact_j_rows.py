"""elliptic_contact_j_rows on a NeuronCore: the simulator cases of tests/constraint/contact_rows/test_elliptic_contact_j_rows.py with every kernel launch
on the chip, against the same reference and the same tolerances."""

import pytest

from tests.support.chip_replay_constraint import replay

pytestmark = pytest.mark.chip

globals().update(replay('tests.constraint.contact_rows.test_elliptic_contact_j_rows'))
