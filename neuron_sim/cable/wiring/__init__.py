"""Host glue of the cable option table: one module per operator, named after it, holds the ``entry`` of
that operator's row in ``neuron_sim.cable.solver.OPERATORS`` and converts layouts only. A module of a row
that an ``Options`` field selects holds instead the emitter that the cable advance inserts in place of the
step operator the row replaces (``_insert`` has their shared pieces)."""
