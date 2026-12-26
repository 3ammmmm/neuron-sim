"""Whole-frame archives of the TGS solve at a step boundary (tgs_restart).

With ``Options(method="tgs", tgs_exit=True)`` the TGS solve keeps the exit of its last step as extra
state ``tgs_exit_*``: the substep clock (``tgs_exit_entry``, ``tgs_exit_end``), the committed COM
motion of every body (``tgs_exit_xpos``, ``tgs_exit_xquat``, ``tgs_exit_cvel``, angular first) and the
body motion after each substep (``tgs_exit_path_xpos``, ``tgs_exit_path_xquat``,
``tgs_exit_path_linear``, ``tgs_exit_path_angular``). The other parts of the step's trace (contact and
joint rows) are not kept.

``sim.tool('tgs_restart')`` returns the archive of ``tgs_restart.save`` for the last step: the committed
body motion and every declared extension state, checked against the kept exit (complete substep clock,
commit equal to the last substep). ``sim.tool('tgs_restart', archive=archive)`` restores it with
``tgs_restart.restore``: by default the bodies' committed motion is mapped back to ``qpos`` and ``qvel``
the way the TGS step commits it, written, and kinematics, contacts and constraint rows are computed
again (``sim.forward()``); restore checks that this reassembly reproduces the archived motion up to
floating-point rounding (a few dozen epsilons of the archive's precision; a NaN must stay NaN in the same
place). The restored frame carries the reassembled motion. The archive's extension state is then written
for the next step and returned.

Saving works on devices ``"cpu"`` and ``"simulator"``, as every TGS variant. Restoring works on device
``"cpu"`` only: on the simulator the recomputed frame comes from the kernels, which match the host solve
only within a kernel tolerance far wider than rounding, so the check cannot hold; restoring there raises
``NotImplementedError``.
An archive saved on the simulator can be restored into a ``"cpu"`` Sim of the same model.

Render inputs of declared chains (``raster_uv`` with the texture pass) are not archived; restore keeps the
current ones.
"""

import copy
import dataclasses
from collections.abc import Mapping
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from neuron_sim.runtime import launcher, layout, plan, step_extension
from neuron_sim.runtime.attach import write_state
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.solver.core.iterative_step_state import TGSExit
from neuron_sim.solver.tgs import tgs_restart
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as integrated
from neuron_sim.solver.tgs.tgs_integrated_solve.static import joint_groups


class Path(NamedTuple):
    """The body motion of the TGS trace after each substep (env, body, substep, ...)."""

    xpos: np.ndarray
    xquat: np.ndarray
    linear: np.ndarray
    angular: np.ndarray


_CLOCK = ('tgs_exit_entry', 'tgs_exit_end')
_COMMIT = {'tgs_exit_xpos': 3, 'tgs_exit_xquat': 4, 'tgs_exit_cvel': 6}
_PATH = {'tgs_exit_path_xpos': 3, 'tgs_exit_path_xquat': 4, 'tgs_exit_path_linear': 3, 'tgs_exit_path_angular': 3}


def fields(substeps):
    """The extra state that keeps the exit of a TGS step with ``substeps`` substeps."""
    specs = [FieldSpec(name, (substeps,), 'real', 'solve', name) for name in _CLOCK]
    specs += [FieldSpec(name, ('nbody', width), 'real', 'solve', name) for name, width in _COMMIT.items()]
    specs += [FieldSpec(name, ('nbody', substeps, width), 'real', 'solve', name) for name, width in _PATH.items()]
    return tuple(specs)


def record(exit_state):
    """Hook of the TGS solve: the state fields of one step's ``TGSExit``."""
    trace = exit_state.trace
    values = (exit_state.entry, exit_state.end, exit_state.xpos, exit_state.xquat, exit_state.cvel,
              trace.xpos, trace.xquat, trace.linear, trace.angular)
    return {name: np.array(value) for name, value in zip((*_CLOCK, *_COMMIT, *_PATH), values, strict=True)}


def _exit(state):
    trace = Path(*(state[name] for name in _PATH))
    return TGSExit(state['tgs_exit_entry'], state['tgs_exit_end'], state['tgs_exit_xpos'], state['tgs_exit_xquat'],
                   state['tgs_exit_cvel'], trace)


def _reassemble(sim):
    """Map committed COM motion back to qpos and qvel as the TGS step commits it, then compute the frame again.

    With per-environment body records (``ns.rigid.Options(body_override=...)``, ``ns.randomize.Options``) the
    step commits with each environment's record centre of mass, so the mapping uses it too. It is read from
    the batch's record fields, not from the current pose, so a row that diverged since the save is mapped the
    same way.
    """
    # Imported on use, as iterative_step_state does, to keep the solver package free of an import cycle.
    from neuron_sim.rigid.core.body_override_com_pos.static import records as body_records

    def reassemble(xpos, xquat, cvel):
        current = sim._data
        model = sim._model.cast(current.dtype)
        drawn = body_records(sim._model, current)
        # integrated._generalized reads only the centre of mass in the body frame, the third entry.
        found = None if drawn is None else (drawn[0], None, drawn[1])
        qpos, qvel = integrated._generalized(model, current, joint_groups(model),
                                             SimpleNamespace(xpos=xpos, xquat=xquat, cvel=cvel), found)
        sim.write(qpos=qpos, qvel=qvel)
        sim.forward()
        rows = make_constraint_layout(sim._model)
        base = {name: getattr(sim._data, name).copy() for name in layout.table(sim._model)}
        for name in ('efc_type', 'efc_id'):
            base[name] = np.broadcast_to(getattr(rows, name), base[name].shape).copy()
        return layout.data_class()(sim._data.nenv, sim._data.dtype, **base)

    return reassemble


def run(sim, archive=None):
    options = sim.solver('solver').options
    if not options.tgs_exit:
        raise ValueError('tgs_restart: needs the exit of the TGS step; attach '
                         'ns.solver.Options(method="tgs", tgs_exit=True)')
    model = sim._model
    if archive is None:
        state = step_extension.read_state(sim)
        if not np.any(state['tgs_exit_end']):
            raise ValueError('tgs_restart: no TGS step has run since the options were attached or the last reset')
        data = SimpleNamespace(nenv=sim._data.nenv, dtype=np.dtype(sim._data.dtype), **state)
        return tgs_restart.save(model, data, _exit(state), substeps=options.substeps)
    if sim._device != 'reference':
        raise NotImplementedError('tgs_restart: restoring an archive runs on device "cpu" only; on the simulator '
                                  'the frame is recomputed by the kernels, which do not reproduce the archived '
                                  'motion up to rounding (saving works there)')
    _check_batch(sim, archive)
    inputs = {spec.name: np.array(getattr(sim._data, spec.name)) for item in plan.declarations(model)
              if isinstance(item, RenderChain) for spec in item.inputs}
    # The reassembly writes qpos and qvel and runs forward before restore checks it: it works on a copy of the
    # Sim's batch, and a restore that raises leaves the Sim's own batch, last run and accounting (which the
    # forward resets and refills) as they were.
    previous, last = sim._data, sim.__dict__.get('_last_run')
    recorder = sim._recorder
    kept = copy.deepcopy(recorder)
    sim._data = _own_arrays(previous)
    try:
        restored = tgs_restart.restore(model, archive, _reassemble(sim), inputs=inputs)
        names = [spec.name for item in plan.declarations(model) for spec in getattr(item, 'state', ())]
        values = {name: getattr(restored, name) for name in names}
        write_state(sim, **values)
    except BaseException:
        sim._data, sim._last_run = previous, last
        # The same Recorder object is kept (the launcher and any view hold it); only its contents go back.
        vars(recorder).clear()
        vars(recorder).update(vars(kept))
        sim._recorder = recorder
        launcher.set_recorder(recorder)
        raise
    return values


def _check_batch(sim, archive):
    """Refuse an archive that is not a mapping, or one saved with another batch size or precision."""
    if not isinstance(archive, Mapping):
        raise ValueError(f'tgs_restart: archive must be the mapping returned by save, not {type(archive).__name__}')
    position = archive.get('xpos')
    if not isinstance(position, np.ndarray) or position.ndim != 3:
        raise ValueError('tgs_restart: archive has no batched xpos; pass the mapping returned by save')
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    if position.shape[0] != nenv or position.dtype != dtype:
        raise ValueError(f'tgs_restart: the archive holds {position.shape[0]} environments in {position.dtype}; '
                         f'this Sim has {nenv} in {dtype.name}')


def _own_arrays(data):
    """A copy of host Data ``data`` whose writable arrays are its own.

    Read-only broadcasts (large fields ``loader.make_data`` left at their start value) stay shared: a write
    to one gives the writing batch its own array first (``Sim._store``), so ``data`` never changes.
    """
    owned = {field.name: np.array(getattr(data, field.name)) for field in dataclasses.fields(data)
             if field.name not in ('nenv', 'dtype') and getattr(data, field.name).flags.writeable}
    return data.replace(**owned)
