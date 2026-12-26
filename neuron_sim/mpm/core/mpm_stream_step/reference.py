"""Reference model of the streamed elastic PIC step: the bucketed transfer model, block by block in the streamed order.

The streamed step (``mpm_stream_step.kernel``) computes every per-particle value with the emitters of the wide step
(``mpm_wide_step.kernel``), so those are the same bits. Its node sums add one block of particles at a time into the
grid: per block, one matrix-engine chain over the stencil nodes and the block's item rows, then one add into the
node sums. ``mpm_spatial_step.reference`` models exactly that order brick by brick; this model hands it the blocks
as bricks (``static.as_bricks``):

- Several bricks: a block is one bucket, so the streamed step adds in the order of the wide step with the same
  bricks, and this model is ``mpm_spatial_step.reference.run`` with those bricks.
- One brick: each block is a brick whose window is the whole grid. The wide step adds every particle row in one
  chain; the streamed step adds block after block, so the two agree to float32 rounding, and this model gives the
  streamed order.

What differs from ``mpm_step_entry.reference.run`` is what differs for the wide step (``mpm_spatial_step.reference``):
node sums in another order, strays flagged, a non-finite transfer source giving NaN where the reference may hold an
infinity.

Not supported: fiber reinforcement. float32 only, as on the device.
"""

from neuron_sim.mpm.core.mpm_spatial_step import reference as bucketed
from neuron_sim.mpm.core.mpm_stream_step import static


def run(model, data, plan=None):
    """One step of the streamed step's model; returns the stepped batch.

    ``plan`` is a ``static.Stream`` (default: the model's, ``static.of``). With several bricks ``data`` must be in
    their slot order (``mpm_spatial_step.host.prepare``).
    """
    plan = static.of(model) if plan is None else plan
    static.check(plan)
    return bucketed.run(model, data, static.as_bricks(plan))
