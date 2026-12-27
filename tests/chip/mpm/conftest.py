"""Chip modules of this folder that set CHIP_RERUN run simulator kernel cases on the NeuronCore."""

from tests.support import chip_rerun_cases as chip_rerun


def pytest_collection_modifyitems(config, items):
    chip_rerun.install()
    chip_rerun.select(items)
