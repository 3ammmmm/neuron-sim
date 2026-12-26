"""Indexed reset for a Sim configured by step_pose_export.enable.

Use reset instead of Sim.reset, then step_pose_export.read for a detached
snapshot. The next step advances each row from its own (generation, frame).
Readers must compare generation first: frame zero supersedes all older frames.
"""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import launcher
from neuron_sim.render.export import step_pose_export
from neuron_sim.types import make_data_class

OPERATOR = Operator(
    name="reset_pose_publication",
    summary="Indexed reset of a pose-exporting Sim that commits physics and the first published frames together.",
    reference=(),
    kernel=(),
    static=(),
    host=("republish", "reset", "world_transforms"),
    device_entry=None,
    status="chip",
    internal=True,
)

def _batch(model):
    """The pose export binding ``model`` declares and the batch class of its ports.

    Next to a centre-of-mass pass (randomized or overridden body records) the binding also reads the body
    records (``step_pose_export.declare``).
    """
    binding = step_pose_export.declared(model)
    if binding is None:
        raise ValueError('pose export is not enabled')
    ports = tuple(dict.fromkeys(binding.reads + binding.writes))
    return binding, ports, model.cache((__name__, binding), lambda: make_data_class(ports))


def republish(model, data, selected, *, device):
    """Return post-reset Data with new first frames, without editing the input.

    Pass the indexed reset's Data (including the previous pose carry) and
    selected mask exactly once. Empty selection leaves the last commit intact.
    Only publication fields change; physics caches stay invalid until forward.
    """
    step_pose_export._objects(model)
    if launcher.bind_batch(model, data) is not data:
        raise ValueError('expected a pose-enabled batch')
    selected = np.asarray(selected)
    if selected.dtype != np.bool_ or selected.shape != (data.nenv,):
        raise ValueError('selected must be a boolean vector matching the batch')
    rows = np.flatnonzero(selected)
    if not rows.size:
        return data

    binding, names, cls = _batch(model)
    ports = {name: getattr(data, name)[rows] for name in names}
    ports['pose_reset'] = np.ones(rows.size, bool)
    batch = cls(rows.size, data.dtype, **ports)
    published = launcher.run_segment(model, batch, binding.segment, device=device)
    if not published.pose_updated.all():
        raise RuntimeError('incomplete reset publication')
    updates = {}
    for name in binding.writes:
        value = getattr(data, name).copy()
        if name == 'pose_updated':
            value.fill(False)
        value[rows] = getattr(published, name)
        updates[name] = value
    return data.replace(**updates)


def _resident_publish(sim, selected):
    """Stage the endpoint's buffer swaps so a failed retry cannot overwrite a published frame."""
    spare = sim._data.spare.copy()
    for key, pool in spare.items():
        if isinstance(key, tuple) and key[:1] == ('extension',):
            spare[key] = pool.copy()
    sim._data = sim._data.replace(spare=spare)
    tensors = sim._data.tensors
    previous = tensors['pose_reset']
    tensors['pose_reset'] = selected
    try:
        step_pose_export._endpoint(sim, reset_only=True)
    finally:
        tensors['pose_reset'] = previous


def reset(sim, env_ids=None, *, initial=None, keyframe=None, qpos=None, qvel=None):
    """Commit physics and publication together; return selected and request_index.

    As in indexed_reset_step, initial is a same-model full batch, overrides
    follow request order. On trn IDs must be unique and initial resident;
    on cpu and simulator the last request wins. Pose history is never taken
    from initial. Previously read frames remain independent.
    """
    step_pose_export._objects(sim._model)
    if sim._device == 'trn':
        from neuron_sim.io.reset import step_index_reset

        return step_index_reset.reset(sim, env_ids, initial=initial, keyframe=keyframe, qpos=qpos, qvel=qvel)
    if getattr(type(initial), '_step_owner', None) is not None:
        launcher.bind_batch(sim._model, initial)
    if sim._device == 'sim':
        from neuron_sim.io.reset.indexed_reset_step.kernel import indexed_reset_step
    elif sim._device == 'reference':
        from neuron_sim.io.reset.indexed_reset_step.reference import indexed_reset_step
    else:
        raise NotImplementedError('pose reset requires device cpu, simulator or trainium')

    result = indexed_reset_step(sim._model, sim._data, env_ids, initial=initial, keyframe=keyframe,
                                qpos=qpos, qvel=qvel)
    sim._data = republish(sim._model, result.data, result.selected, device=sim._device)
    return result.selected, result.request_index


def world_transforms(frame):
    """Detached [env, object, 4, 4] local-to-world matrices in frame.objects order."""
    matrices = np.zeros((*frame.xpos.shape[:2], 4, 4), frame.xpos.dtype)
    matrices[..., :3, :3] = frame.xmat
    matrices[..., :3, 3] = frame.xpos
    matrices[..., 3, 3] = 1
    return matrices
