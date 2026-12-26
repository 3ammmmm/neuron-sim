"""Cell-sorted SPH step with one environment over the 128 partitions: the device kernels of ``sph_sorted_step``'s
contract (radix sort, cell ranges and block lists, padded neighbour lists, density, forces and the step)."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="sph_wide_step",
    summary="Cell-sorted SPH step over 128 partitions per environment: radix sort, block lists, neighbour lists, "
            "density, forces and integration with a skin-based re-sort.",
    reference=(),
    kernel=("build", "STAGES", "SEGMENTS"),
    static=("BLOCK", "PARTITIONS", "NONE", "TABLE", "FLUID", "CACHE", "SCRATCH", "DIGIT_BITS", "BIG",
            "DEFAULT_SOURCES", "MAX_SOURCES", "column", "Layout", "passes", "offsets", "layout", "physical_keys",
            "block_lists", "sources_needed", "scratch_shapes", "slot_table", "fluid_table", "key_blocks",
            "cache_blocks"),
    host=(),
    device_entry=None,
    status="reference",
    internal=True,
    pattern="ports",
)
