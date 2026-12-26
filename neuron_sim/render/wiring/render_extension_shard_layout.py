"""Element addresses of the simulation's render images and tables for whole-environment launches across cores."""


def run(sim, shards, dynamic_tables=()):
    """Return the ``RenderLayout`` of the simulation's batch partitioned into ``shards``.

    ``shards`` is the complete partition of the environments, as ``assign_shards`` returns it;
    ``dynamic_tables`` names the material tables that each launch carries on its own.
    """
    from neuron_sim.render.lighting import render_extension_shard_layout

    return render_extension_shard_layout.build(sim._model, sim._data.nenv, shards, dynamic_tables=dynamic_tables)
