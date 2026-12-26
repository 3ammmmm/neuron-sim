"""Host glue that connects SPH operators to an attached simulation.

One module per operator, named after it, holds the ``entry`` of that operator's row in
``neuron_sim.sph.solver.OPERATORS``: it reads the SPH state, converts layouts, calls the operator
and returns the outputs the row writes back. ``_frame`` evaluates the fields of the current
frame that several of them read.
"""
