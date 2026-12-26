"""Opt-in elastic PIC advance for a fixed MPM topology on Sim.

A model that declares more than one partition per environment for its MPM step (the numeric ``mpm_partitions``,
which ``scene.build`` declares for a scene whose step does not fit one SBUF partition) runs the wide step of
``mpm_wide_step`` on the simulator and trainium. :func:`prepare` applies that P to the model's stored fields
(``runtime.layout.with_partitions``); :func:`enable` and the MPM Options do it before they bind. cpu keeps one
environment per row whatever the model declares.
"""

from copy import copy
from dataclasses import replace

import numpy as np

from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout as _layout
from neuron_sim.runtime import plan as _plan
from neuron_sim.runtime import step_extension

OPERATOR = Operator(
    name="step_mpm",
    summary="Opt-in elastic PIC advance for a fixed MPM topology on Sim.",
    reference=(),
    kernel=(),
    static=(),
    host=("extension", "prepare", "enable"),
    device_entry=None,
    status="chip",
    internal=False,
)


def _run(model, data):
    """The host form of the elastic advance (``mpm_step_entry.reference.run``)."""
    from neuron_sim.mpm.core.mpm_step_entry import reference

    return reference.run(model, data)


def _build(model, G=1):
    """The device form of the elastic advance (``mpm_step_entry.kernel.build``, the wide step here)."""
    from neuron_sim.mpm.core.mpm_step_entry import kernel

    return kernel.build(model, G)


# The code of the elastic advance of a wide step that keeps its own bucket order. Its binding also writes the
# moved inputs and ``particle_id`` (``mpm_step_state.REBUCKETED``), so the modules that declare the plain
# binding do not match it; the step finds this code through the declared extension. A module-level constant,
# so two declarations of the same layout compare equal.
_REBUCKETED = _plan.Implementation(binding=replace(state.REBUCKETED, segment='mpm_step_entry'), run=_run,
                                   build=_build)


def extension(layout, *, stencil=True):
    """Declare history as read/write and all scratch as write-only.

    ``stencil`` checks the eight-neighbor trilinear stencil. A caller whose selected transfer needs
    another stencil width passes False and checks the width itself.
    """
    if layout.materials is not None:
        raise NotImplementedError('mpm_step_entry static binding does not expose fiber ports')
    if stencil and layout.dimensions.nparticle and layout.dimensions.nneighbor != 8:
        raise ValueError('trilinear PIC requires eight neighbors')
    binding = replace(layout.binding, segment='mpm_step_entry')
    implementation = _REBUCKETED if layout.binding == state.REBUCKETED else None
    return step_extension.StepExtension(binding, 'advance', layout.fields, implementation=implementation)


def prepare(model, device):
    """``model`` with the partitions per environment of its MPM step applied to its stored fields.

    On the simulator and trainium (``device`` "sim" or "trn") a model whose MPM step spans P > 1 partitions
    (``mpm_wide_step.static.partitions``) gets ``runtime.layout.with_partitions(model, P)``, so its wide fields
    are stored as the wide step reads them. Otherwise, and on cpu, it returns ``model`` itself.

    Raises
    ------
    ValueError
        The model already stores its fields with another P > 1, which another topic chose for its kernels.
    """
    partitions = wide.partitions(model)
    if partitions == 1 or device not in ('sim', 'trn'):
        return model
    stored = _layout.partitions(model)
    if stored not in (1, partitions):
        raise ValueError(f'the MPM step spans {partitions} partitions per environment ({wide.PARTITIONS}), but '
                         f'the model already stores its fields with {stored} ({_layout.PARTITIONS}), chosen for '
                         'another topic; one model stores one P')
    return _layout.with_partitions(model, partitions)


def _bind_resident(model, data):
    """Hand the bound leaf and its output slots to the public step scheduler.

    The slots are kept under the binding the step declares (:func:`extension`): the plain binding, or the
    binding of a wide step that keeps its own bucket order, which writes more fields. The step looks them up
    under that binding, and the port view maps qualified field names with it.
    """
    from neuron_sim.mpm.core import mpm_resident
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime import launcher

    binding = replace(state.build(model, 1, np.float32).binding, segment=mpm_resident.BINDING.segment)
    bound = mpm_resident.bind(model, launcher.port_view(model, data, binding))
    leaf, = bound.program.steps
    kernel = leaf.kernel
    model.cache((_device.__name__, kernel.segment, 'build'), lambda: kernel)
    if bound.batches:
        call, = bound.calls
        key = (_device.__name__, kernel.segment, data.nenv, kernel.G)
        model.cache(key, lambda: _device._Executable(call, kernel))
        data.spare['extension', binding] = {
            name: bound.tensors(value) for name, value in bound.program.commits.items()
        }


def enable(sim, values, axes):
    """Validate and copy a complete MPM frame; read results with read_state(sim).

    On the simulator and trainium a model that declares ``mpm_partitions`` above 1 is prepared first
    (:func:`prepare`), so the wide step and the stored fields use the same partitions per environment.
    """
    layout = state.build(sim._model, sim._data.nenv, sim._data.dtype)
    advance = extension(layout)
    layout.validate(values, axes)
    pending = copy(sim)
    pending._model = prepare(sim._model, sim._device)
    step_extension.enable(pending, advance, **values)
    if sim._device == 'trn':
        _bind_resident(pending._model, pending._data)
    sim._model, sim._data = pending._model, pending._data
    if '_step_initial' in pending.__dict__:
        # The host reset table lives on the object step_extension.enable was given; carry it back.
        sim._step_initial = pending._step_initial
