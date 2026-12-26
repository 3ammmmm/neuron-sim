"""The FEM environments a term passes through unchanged: rows whose state holds a NaN or an Inf.

The FEM advance has no finiteness check, so an environment that diverged carries NaN positions, velocities or
temperatures into the terms of the next step (an after term sees them in the very step it diverges). The operators
refuse a non-finite input for the whole batch, on every device. A term entry wrapped with :func:`held` runs its
operators on a finite stand-in for such a row instead (a copy of the first finite row), and every field it writes
keeps the row's old value there: the row takes no load and no heat, and its state is left as the advance made it.
When every row is held the operators do not run. Finite inputs give the same bits as without the wrapper.
``Sim.reset`` of the environment recovers it.
"""

import functools
import inspect

import numpy as np

# Per-environment state arguments of the FEM term entries. A held row takes all of them from the stand-in row, so
# the operators see one consistent finite environment there (positions with the validity they were made with).
STATE = frozenset({
    'position', 'velocity', 'temperature', 'enthalpy', 'valid', 'fixed', 'dt', 'external_force', 'activation',
    'gas_energy', 'gas_volume', 'interface_opening', 'interface_damage', 'previous_equivalent_plastic_strain',
    'equivalent_plastic_strain', 'relaxation_strain', 'relaxation_history',
})


def nonfinite(*values):
    """(env,) bool: the rows holding a NaN or an Inf anywhere in any of ``values`` (environment axis first)."""
    bad = None
    for value in values:
        value = np.asarray(value)
        # all over the axes after the first, so an empty batch (nenv=0) gives an empty mask, not a reshape error
        row = ~np.isfinite(value).all(axis=tuple(range(1, value.ndim)))
        bad = row if bad is None else bad | row
    return bad


def stand_in(value, bad):
    """A copy of ``value`` whose rows ``bad`` are the first row not in ``bad``; ``value`` itself when none is bad.
    Needs a row not in ``bad``."""
    if not bad.any():
        return value
    value = np.array(value, copy=True)
    value[bad] = value[np.flatnonzero(~bad)[0]]
    return value


def keep(new, old, bad):
    """``new`` with the rows ``bad`` taken from ``old`` (environment axis first, or a scalar), in the dtype of
    ``new``; ``new`` itself when none is bad."""
    if not bad.any():
        return new
    new = np.array(new, copy=True)
    new[bad] = np.broadcast_to(np.asarray(old, new.dtype), new.shape)[bad]
    return new


def held(*checked, writes, fill=None, rows=None):
    """Wrap a term entry so that rows with a non-finite ``checked`` argument pass through it unchanged.

    ``checked`` names the state arguments the term's operators refuse when not finite; ``rows(arguments)``, when
    given, marks more rows (an (env,) bool from the bound arguments). ``writes`` names the outputs of the entry.
    A held row keeps the argument of the same name for each output, or, for an output named in ``fill``
    (``{output: (argument, value)}``), ``value`` in the shape of ``argument``. The wrapped entry keeps the
    signature of ``run``.
    """
    fill = dict(fill or {})

    def wrap(run):
        signature = inspect.signature(run)

        def old(arguments, name):
            if name in fill:
                like, value = fill[name]
                return np.full_like(np.asarray(arguments[like]), value)
            return np.array(arguments[name], copy=True)

        @functools.wraps(run)
        def entry(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            arguments = bound.arguments
            bad = nonfinite(*(arguments[name] for name in checked if name in arguments))
            if rows is not None:
                extra = np.asarray(rows(arguments), bool)
                bad = extra if bad is None else bad | extra
            if bad is None or not bad.any():
                return run(*args, **kwargs)
            if bad.all():
                return {name: old(arguments, name) for name in writes}
            original = dict(arguments)
            for name in STATE.union(checked).intersection(arguments):
                arguments[name] = stand_in(arguments[name], bad)
            result = run(*bound.args, **bound.kwargs)
            return {name: keep(value, fill[name][1] if name in fill else original[name], bad)
                    for name, value in result.items()}

        return entry

    return wrap
