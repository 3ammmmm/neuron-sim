"""Detached whole-frame TGS archives for the same model and environment order."""

from collections.abc import Mapping

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.runtime.launcher import bind_batch
from neuron_sim.runtime.render_chain import RenderChain
from neuron_sim.solver.core.iterative_step_state import IterativeStepState, TGSExit

OPERATOR = Operator(
    name="tgs_restart",
    summary="Detached whole-frame TGS archives that save and restore motion and extension state.",
    reference=(),
    kernel=(),
    static=("save", "restore"),
    host=(),
    device_entry=None,
    status="reference",
    internal=False,
)

_MOTION = {'xpos': 3, 'xquat': 4, 'cvel': 6}


def _field(spec, model, nenv, dtype):
    # The same kinds as declared state bound by launcher.bind_batch.
    kinds = {'real': dtype, 'int': np.int32, 'bool': np.bool_, 'uint32': np.uint32, 'uint64': np.uint64}
    return (nenv, *layout.field_shapes(spec, model)[0]), kinds[spec.kind]


def _schema(model, nenv, dtype):
    fields = {name: ((nenv, model.nbody, width), dtype) for name, width in _MOTION.items()}
    for extension in plan.declarations(model):
        # Render chains declare no state; only step extensions carry archived fields.
        for spec in getattr(extension, 'state', ()):
            fields[spec.name] = _field(spec, model, nenv, dtype)
    return fields


def _render_inputs(model, nenv, dtype):
    """Per-frame inputs of declared render chains (raster_uv with texture); never archived."""
    return {spec.name: _field(spec, model, nenv, dtype) for item in plan.declarations(model)
            if isinstance(item, RenderChain) for spec in item.inputs}


def _copy(fields, schema, what='TGS motion and declared extension state'):
    if fields.keys() != schema.keys():
        missing = sorted(schema.keys() - fields.keys())
        unknown = sorted(fields.keys() - schema.keys())
        raise ValueError(f'expected only {what}; missing {missing}, unknown {unknown}')
    result = {}
    for name, (shape, dtype) in schema.items():
        value = fields[name]
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            raise ValueError(f'{name}: expected shape {shape} and dtype {dtype}')
        result[name] = value.copy()
    return result


def save(model, data, result: TGSExit, *, substeps: int):
    """Check the configured budget, local clocks and commit before dropping all workspaces.

    Supply the batch holding committed StepExtension.state, not generalized motion.
    The expected substep count must come from the solver configuration, not the trace.
    """
    if type(substeps) is not int or substeps < 1:
        raise ValueError('expected a positive substep count')
    real = data.dtype.type
    duration = real(model.opt.timestep) / real(substeps)
    clock = np.arange(substeps + 1, dtype=data.dtype) * duration
    for actual, expected in ((result.entry, clock[:-1]), (result.end, clock[1:])):
        if actual.dtype != data.dtype or actual.shape != (data.nenv, substeps):
            raise ValueError('incomplete TGS clock')
        rows = np.flatnonzero(np.any(actual != expected, axis=1))
        if rows.size:
            # After a partial reset the reset rows hold a zero clock until their next step.
            raise ValueError(f'incomplete TGS clock in environments {rows.tolist()}: step them once (after a '
                             'reset, say) before saving')
    trace = result.trace
    if any(value.ndim < 3 or value.shape[0] != data.nenv or value.shape[2] != substeps for value in trace):
        raise ValueError('incomplete TGS trace')
    for name, commit in (('xpos', result.xpos), ('xquat', result.xquat),
                         ('angular', result.cvel[..., :3]), ('linear', result.cvel[..., 3:])):
        path = getattr(trace, name)
        # equal_nan: a diverged row's commit is its last substep too, so it stays in its own row.
        if path.dtype != data.dtype or not np.array_equal(commit, path[:, :, -1], equal_nan=True):
            raise ValueError(f'{name}: not the final integrated substep')
    schema = _schema(model, data.nenv, data.dtype)
    return _copy({name: getattr(result if name in _MOTION else data, name) for name in schema}, schema)


def restore(model, archive, reassemble, *, inputs=None):
    """Return fresh input Data, never a patched previous frame.

    reassemble(xpos, xquat, cvel) takes detached world COM motion (angular first)
    and builds a fresh base batch with current geometry, candidates and limit rows.
    The model-specific inverse mapping to generalized coordinates belongs there.

    inputs maps the inputs of declared render chains (raster_uv when the texture
    pass is declared) to batched arrays. They are per-frame inputs, not archived
    state, so the caller supplies the current ones. Every check on the archive and
    on inputs runs before reassemble is called. A NaN in the archive (a diverged
    environment) must come back as NaN in the same place; it does not fail the
    other rows. The reassembled motion must match the archived xpos, xquat and cvel
    up to floating-point rounding (see _reproduced), not bit for bit, and the
    returned Data carries the reassembled motion: the next step starts from the
    qpos and qvel that produced it. reassemble may change the caller's state before
    the reassembly check: a caller that must stay unchanged on failure keeps its own copy.
    An archive that is not a mapping (the bytes of another restart tool, say) is refused.
    """
    if not isinstance(archive, Mapping):
        raise ValueError(f'tgs_restart: archive must be the mapping returned by save, not {type(archive).__name__}')
    position = archive.get('xpos')
    if not isinstance(position, np.ndarray) or position.ndim != 3 or position.dtype not in (np.float32, np.float64):
        raise ValueError('expected batched real xpos')
    fields = _copy(archive, _schema(model, len(position), position.dtype))
    supplied = _copy({} if inputs is None else dict(inputs), _render_inputs(model, len(position), position.dtype),
                     'declared render inputs')
    data = reassemble(*(fields.pop(name) for name in _MOTION))
    if data.nenv != len(position) or data.dtype != position.dtype:
        raise ValueError('reassembly changed batch or precision')
    motion = IterativeStepState(model, data).temporal(1, 1)
    velocity = np.concatenate((motion['angular'], motion['linear']), axis=-1)
    for name, value in (('xpos', motion['xpos']), ('xquat', motion['xquat']), ('cvel', velocity)):
        if not _reproduced(value, archive[name], name == 'xquat'):
            raise ValueError(f'reassembly changed {name}')
    return bind_batch(model, data, **fields, **supplied)


# Rounding allowance of the reassembly check, in machine epsilons of the archive's precision.
_ROUNDING = 64


def _close(value, expected):
    # Per body: the scale is 1 plus the largest magnitude of the archived row, so the rounding of
    # sums like a - r + r and of a rotation and its inverse fits, and a changed motion does not.
    finite = np.where(np.isfinite(expected), np.abs(expected), 0)
    scale = 1 + np.max(finite, axis=-1, keepdims=True)
    with np.errstate(invalid='ignore'):
        error = np.abs(value - expected)
    tolerance = _ROUNDING * np.finfo(expected.dtype).eps * scale
    return np.all(np.isnan(expected) | (value == expected) | (error <= tolerance), axis=-1)


def _reproduced(value, expected, quaternion=False):
    """Whether the reassembled motion is the archived one up to rounding.

    The reassembly maps the archive to qpos and qvel and computes the motion again, which is a floating-point
    round trip: rebuilding the centre of mass from the frame origin, normalizing an already normalized
    quaternion and rotating a velocity there and back each round in the last bits. A NaN must come back as
    NaN in the same place (a diverged environment stays diverged); a finite entry must be within
    ``_ROUNDING`` epsilons of the archived one, relative to the largest magnitude in its body row. A
    quaternion may come back negated (the same rotation).
    """
    if value.shape != expected.shape or not np.array_equal(np.isnan(value), np.isnan(expected)):
        return False
    close = _close(value, expected)
    if quaternion:
        close |= _close(-value, expected)
    return bool(np.all(close))
