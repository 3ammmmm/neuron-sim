"""Chip modules of this folder that set CHIP_RERUN run simulator kernel cases on the NeuronCore."""

from tests.support import chip_rerun_cases as chip_rerun


def pytest_collection_modifyitems(config, items):
    # A conftest collection hook sees the items of the whole session; it only acts in a chip run, where the toolchain
    # it imports is installed.
    if not config.getoption('--chip'):
        return
    chip_rerun.install()
    chip_rerun.select(items)
