"""Path traced frames made inside the step loop: the store behind ``PathTrace(every=N)`` and the term
``pathtrace_frames`` of the render topic.
"""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name='pathtrace_frames',
    summary='Path trace every camera after every N-th step and keep the latest frame and the temporal '
            'denoising history for sim.query and Camera.render.',
    host=('Frames',),
    status='reference',
    internal=False,
    pattern='host',
)
