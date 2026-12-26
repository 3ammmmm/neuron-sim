"""Host glue that connects contact operators to a simulation through the option table.

One module per operator, named after it, holds ``run``, the ``entry`` of that operator's row in
``neuron_sim.contact.solver.OPERATORS``: it reads the simulation state, converts layouts, calls the
operator and returns what the row writes back or what the query returns. ``_state`` holds the layout
conversions several of them share.
"""
