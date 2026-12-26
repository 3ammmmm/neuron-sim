"""Layout conversions shared by the PBD option-table glue.

A term that projects positions runs after the advance as if it were one more constraint of the
advance: :func:`continued` gives it the start-of-step positions and the velocities that carry them to
the advance's projected positions, so its own prediction lands on those positions and its velocity
recovery measures from the start of the step. :func:`merge` keeps its results only for the
environments the advance stepped.

One environment whose nodes diverged must not stop the others. :func:`finite_rows` finds the rows
whose node data is finite on every valid node and :func:`quarantine` gives an operator a copy in
which the other rows hold no valid node, so the operator skips them; the glue then keeps those rows
as they are, as it keeps the environments the advance did not step. :func:`run_rows` runs an
operator on some rows only and, when the operator refuses a whole batch because of one row, runs the
rows one by one and leaves out the rows it refuses.
"""

from types import SimpleNamespace

import numpy as np


def continued(timestep, position, original_position):
    """Return ``(timestep, position, velocity, acceleration)`` that continue the step just taken.

    ``timestep`` is the step state's ``(nenv,)`` timestep, ``position`` the projected and
    ``original_position`` the start-of-step node positions, ``(nenv, nnode, 3)``. The result is the
    scalar timestep, the start positions, ``(position - original_position) / timestep`` and zero
    acceleration.
    """
    step = timestep.reshape(-1)[0]
    velocity = (position - original_position) / step
    return step, original_position.copy(), velocity, np.zeros_like(position)


def finite_rows(valid, *arrays):
    """``(nenv,)`` bool: the rows whose ``arrays`` are finite on every valid node.

    ``valid`` is ``(nenv, nnode)``; each array is ``(nenv, nnode)`` or ``(nenv, nnode, ...)``.
    """
    valid = np.asarray(valid, bool)
    finite = np.ones(len(valid), bool)
    for value in arrays:
        value = np.asarray(value)
        good = np.isfinite(value).reshape(value.shape[:2] + (-1,)).all(axis=-1)
        finite &= (good | ~valid).all(axis=1)
    return finite


def quarantine(keep, valid, **arrays):
    """Copies of node ``arrays`` and ``valid`` in which the rows outside ``keep`` hold no valid node.

    Those rows get zero values and a false ``valid``, so an operator treats every node, constraint
    and cluster of them as inactive and its checks and decompositions see only finite numbers.
    Returns ``(valid, arrays)``; with every row kept the inputs come back unchanged.
    """
    keep = np.asarray(keep, bool)
    if keep.all():
        return valid, arrays
    valid = np.where(keep[:, None], valid, False)
    clean = {}
    for name, value in arrays.items():
        value = np.array(value, copy=True)
        value[~keep] = 0
        clean[name] = value
    return valid, clean


def guard(enabled, valid, **nodes):
    """Hold back the rows whose node data is not finite: returns ``(stepped, valid, nodes)``.

    ``nodes`` are the step state's node arrays a term reads (``position``, ``original_position``,
    ``velocity``, ``inv_mass``). ``stepped`` is ``enabled`` without the rows that hold a non-finite
    value on a valid node; ``valid`` and ``nodes`` are the :func:`quarantine` copies, in which those
    rows hold no valid node. A term runs its operator on the copies and merges by ``stepped``, so a
    diverged environment keeps its state for the step and the others step as usual.
    """
    keep = finite_rows(valid, *nodes.values())
    valid, nodes = quarantine(keep, valid, **nodes)
    return np.asarray(enabled, bool) & keep, valid, nodes


def run_rows(call, fields, shared, rows, refusals=()):
    """Run ``call(**fields)`` on the environment rows ``rows`` only; returns ``(done, result)``.

    ``fields`` maps names to arrays with the environment axis first, except the names in ``shared``,
    which pass unchanged. ``call`` returns a mapping of arrays, environment axis first. ``done`` lists
    the rows of ``rows`` that ran and ``result`` their outputs, one row each, in that order (None when
    no row ran). When ``call`` raises a ValueError whose message is one of ``refusals``, each row runs
    alone and the rows it refuses are left out of ``done``; any other error propagates.
    """
    rows = np.asarray(rows, dtype=np.int64)

    def on(index):
        return call(**{name: value if name in shared else np.asarray(value)[index] for name, value in fields.items()})

    if not len(rows):
        return rows, None
    try:
        return rows, dict(on(rows))
    except ValueError as error:
        if str(error) not in refusals:
            raise
    done, parts = [], []
    for row in rows:
        try:
            parts.append(dict(on(np.array([row]))))
        except ValueError as error:
            if str(error) not in refusals:
                raise
            continue
        done.append(row)
    if not done:
        return np.zeros(0, np.int64), None
    return np.array(done), {name: np.concatenate([np.asarray(part[name]) for part in parts]) for name in parts[0]}


def place(current, rows, new):
    """Return ``current`` with the rows ``rows`` taken from ``new`` (one row of ``new`` per row)."""
    result = np.array(current, copy=True)
    if len(rows):
        result[rows] = np.asarray(new, dtype=result.dtype)
    return result


def masses(inv_mass, valid):
    """Return ``(mass, fixed)`` from inverse masses: ``1 / inv_mass`` on dynamic nodes, zero elsewhere."""
    dynamic = valid & (inv_mass > 0)
    mass = np.zeros_like(inv_mass)
    mass[dynamic] = 1 / inv_mass[dynamic]
    return mass, valid & (inv_mass == 0)


def merge(enabled, current, new):
    """Return ``current`` with the rows of the enabled environments taken from ``new``."""
    result = np.array(current, copy=True)
    result[enabled] = np.asarray(new, dtype=result.dtype)[enabled]
    return result


def on_device(device, value):
    """``value`` as a kernel takes it: real arrays become float32 off the reference device."""
    value = np.asarray(value)
    if device != 'reference' and value.dtype.kind == 'f':
        return value.astype(np.float32)
    return value


def stepped(state, **result):
    """The result a variant hands to ``pbd_step_state.commit``, in the step state's precision.

    ``result`` holds ``predicted_position``, ``position``, ``velocity`` and the fields the mode's
    commit reads (``multiplier`` and ``residual`` mappings by family, a ``multiplier`` array, a frame
    ``history``, ``claimed_slot``, ``initial_multiplier``). Real arrays, also inside mappings, take
    the step state's precision; a history record stays as the operator returned it.
    """
    dtype = state.data['position'].dtype

    def cast(value):
        if isinstance(value, dict):
            return {name: cast(item) for name, item in value.items()}
        if isinstance(value, tuple):
            return value
        value = np.asarray(value)
        return value.astype(dtype) if value.dtype.kind == 'f' else value

    return SimpleNamespace(**{name: cast(value) for name, value in result.items()})


def mixed_ports(state, multiplier=None):
    """Mixed-mode ``multiplier`` and ``residual`` mappings: the given family multipliers, zero elsewhere.

    A variant that replaces the mixed schedule samples no residuals; they stay zero.
    """
    plan, data = state.plan, state.data
    rounds = len(plan.schedule)
    given = dict(multiplier or {})
    multipliers, residuals = {}, {}
    for name in ('distance', 'angle', 'area'):
        count = len(getattr(plan, name))
        multipliers[name] = np.asarray(given.get(name, np.zeros_like(data[name + '_rest'])))
        residuals[name] = np.zeros((len(data['position']), rounds, count), data['position'].dtype)
    return {'multiplier': multipliers, 'residual': residuals}


def nodes(state, device):
    """Timestep and node arrays of a bound step state as an operator takes them on ``device``."""
    data = state.data
    step = data['timestep'][0]
    arrays = {name: on_device(device, data[name])
              for name in ('position', 'velocity', 'acceleration', 'inv_mass', 'valid')}
    return dict(timestep=step if device == 'reference' else np.float32(step), **arrays)


def inverse(mass, dynamic):
    """``1 / mass`` where ``dynamic``, zero elsewhere."""
    return np.divide(1, mass, out=np.zeros_like(mass), where=dynamic)


def node_arrays(inv_mass, valid):
    """Inverse mass, valid, fixed and dynamic node arrays of the step state for ``inv_mass`` and ``valid``.

    A term that changes node masses, or brings nodes in or takes them out, writes all four, so that
    ``fixed = valid & (inv_mass == 0)`` and ``dynamic = valid & (inv_mass > 0)`` keep holding.
    """
    return {'inv_mass': inv_mass, 'valid': valid, 'fixed': valid & (inv_mass == 0), 'dynamic': valid & (inv_mass > 0)}
