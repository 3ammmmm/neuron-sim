"""Environment-local copies of the attached PGS solve fields and committed history for one shard.

``sim.tool('pgs_shard_layout', ids=(...))`` resolves the PGS layout of the simulation's model with
``pgs_shard_layout.build``, selects the environments ``ids`` (in that order; ``G`` tiles per partition
row, default 1) and returns ``CopyPlan.gather`` of the current frame: a shard batch of the PGS solve
inputs with its ``global_ids``. ``sim.tool('pgs_shard_layout', ids=(...), batch=shard)`` puts the
committed PGS histories of such a shard batch back into the selected environments with
``CopyPlan.scatter(..., history_only=True)`` and writes them for the next step; it returns the written
histories. Needs ``Options(method='pgs')``; a PGS variant's extra reads and state are copied with the
rest, and its carried state is written back with the histories. The shard batch holds ``contact_geom`` in
model geom ids (the convex pieces of decomposed meshes), as the PGS solve reads it.
"""

import numpy as np

from neuron_sim.runtime import launcher, layout, loader, plan, step_extension
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.solver.pgs import pgs_shard_layout
from neuron_sim.solver.wiring import _read


def _frame(sim, names):
    """A host batch of the simulation's model holding copies of ``names``; other fields are blank."""
    state = {spec.name for item in plan.declarations(sim._model) if isinstance(item, plan.StepExtension)
             for spec in item.state}
    names = tuple(dict.fromkeys(names))
    values = _read.read(sim, *(name for name in names if name not in state))
    if state.intersection(names):
        values.update((name, value) for name, value in step_extension.read_state(sim).items() if name in names)
    blank = launcher.bind_batch(sim._model, loader.make_data(sim._model, sim._data.nenv, sim._data.dtype),
                                **_blank_inputs(sim))
    return blank.replace(**values)


def _blank_inputs(sim):
    """Blank arrays for the inputs of declared render chains (raster_uv with texture), which bind_batch needs."""
    model, nenv, dtype = sim._model, sim._data.nenv, np.dtype(sim._data.dtype)
    kinds = {'real': dtype, 'int': np.int32, 'bool': np.bool_, 'uint32': np.uint32, 'uint64': np.uint64}
    return {spec.name: np.full((nenv, *layout.field_shapes(spec, model)[0]), spec.zero, kinds[spec.kind])
            for item in plan.declarations(model) if isinstance(item, RenderChain) for spec in item.inputs}


def run(sim, ids, G=1, batch=None):
    solver = sim.solver('solver')
    if solver.options.method != 'pgs':
        raise ValueError("pgs_shard_layout: copies the PGS solve; attach ns.solver.Options(method='pgs')")
    copy = pgs_shard_layout.build(sim._model).select(sim._data.nenv, ids, G=G)
    if batch is None:
        return copy.gather(_frame(sim, copy.layout.reads))
    data = copy.scatter(batch, _frame(sim, copy.layout.history), history_only=True)
    histories = {name: getattr(data, name) for name in copy.layout.history}
    solver.write(**histories)
    return histories
