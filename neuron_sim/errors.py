"""Errors that neuron_sim raises when it is used the wrong way.

Every class derives from :class:`Error` and also from the builtin exception that the same mistake
raised before, so ``except ValueError`` and ``except KeyError`` code keeps working::

    Error (Exception)
    ├── InvalidArgumentError (ValueError)
    │   ├── DeviceError
    │   ├── FieldError
    │   ├── ShapeError
    │   ├── OptionsError
    │   ├── SceneError
    │   ├── ControlError
    │   ├── CameraError
    │   ├── StateError
    │   └── SettingError
    ├── InvalidTypeError (TypeError)
    ├── OutOfRangeError (IndexError)
    ├── UnknownNameError (KeyError)
    │   └── NotAttachedError
    ├── UnsupportedModelError (NotImplementedError)
    ├── UnsupportedSettingError (NotImplementedError)
    ├── NotBuiltError (RuntimeError)
    └── DependencyError (ImportError)

A bad value given to a topic's ``Options`` raises :class:`OptionsError` (also a ValueError) and a value of
the wrong type raises :class:`InvalidTypeError` (also a TypeError); both messages start with
``<topic> Options.<field>:``, built by :func:`options_label`. A topic that cannot run what was asked on the
chosen device (host-run terms on trainium, cable on cpu) raises NotImplementedError. The helpers
:func:`unknown` and :func:`close_matches` build the "did you mean" messages used for unknown names.
"""

import difflib
from collections.abc import Iterable


class Error(Exception):
    """Base class of the errors neuron_sim raises for wrong use."""


class InvalidArgumentError(Error, ValueError):
    """An argument has the right type but a wrong value; also a ValueError."""


class InvalidTypeError(Error, TypeError):
    """An argument has the wrong type or dtype; also a TypeError."""


class OutOfRangeError(Error, IndexError):
    """An index such as an environment id or keyframe is out of range; also an IndexError."""


class DeviceError(InvalidArgumentError):
    """An unknown device name was given, or the device asked for is not on this machine (``device="trainium"``
    without ``/dev/neuron0``); also a ValueError."""


class FieldError(InvalidArgumentError):
    """A batch field is unknown or not writable; also a ValueError."""


class ShapeError(InvalidArgumentError):
    """An array has the wrong shape; also a ValueError."""


class OptionsError(InvalidArgumentError):
    """Topic Options were attached, configured, queried or run the wrong way; also a ValueError."""


class SceneError(InvalidArgumentError):
    """A scene could not be composed or built as asked; also a ValueError."""


class ControlError(InvalidArgumentError):
    """An entity control or state helper cannot act on the given joints or dofs; also a ValueError."""


class CameraError(InvalidArgumentError):
    """A camera handle, rendering call or preview was used the wrong way; also a ValueError."""


class StateError(InvalidArgumentError):
    """A saved or in-memory state cannot be written or restored; also a ValueError."""


class SettingError(InvalidArgumentError):
    """A speed setting (ns.substeps, ns.shards, ns.envs_per_partition, ...) got a wrong value, or cannot
    run with this simulation as asked; also a ValueError."""


class UnknownNameError(Error, KeyError):
    """No entity, joint, dof, link, camera or element kind has the given name; also a KeyError."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class NotAttachedError(UnknownNameError):
    """sim.solver(topic) was called for a topic that is not attached; also a KeyError."""


class UnsupportedModelError(Error, NotImplementedError):
    """The model uses a MuJoCo feature the engine does not support; also a NotImplementedError."""


class UnsupportedSettingError(Error, NotImplementedError):
    """A speed setting cannot run this kind of call or simulation (for example topic extensions or
    renders with envs_per_partition above 1); also a NotImplementedError."""


class NotBuiltError(Error, RuntimeError):
    """A scene handle was used before Scene.build; also a RuntimeError."""


class DependencyError(Error, ImportError):
    """An optional package or an OpenGL context is missing; also an ImportError."""


def options_label(topic: str, field: str) -> str:
    """Return ``"<topic> Options.<field>"``, the start of every message about a bad topic ``Options`` value.

    Parameters
    ----------
    topic : str
        The topic, such as ``"cable"``.
    field : str
        The ``Options`` field the bad value was given in, such as ``"terms"``.

    Returns
    -------
    str
        For example ``"rigid Options.terms"``; the message adds ``": <what is wrong>"``.
    """
    return f"{topic} Options.{field}"


def close_matches(name: object, choices: Iterable[str], n: int = 3) -> list[str]:
    """Return up to ``n`` entries of ``choices`` that look like ``name``, best first.

    Parameters
    ----------
    name : object
        The name that was not found; it is compared as ``str(name)``.
    choices : iterable of str
        The valid names.
    n : int, optional
        The most matches to return.

    Returns
    -------
    list of str
        The close matches (similarity ratio at least 0.6), possibly empty.
    """
    return difflib.get_close_matches(str(name), [str(choice) for choice in choices], n, 0.6)


def _plural(word: str) -> str:
    """The plural of the last word of ``word`` (``entity`` -> ``entities``, ``field`` -> ``fields``)."""
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "ch", "sh")):
        return word + "es"
    return word + "s"


def _quoted(names: list[str]) -> str:
    """``'a'``, ``'a' or 'b'``, ``'a', 'b' or 'c'``."""
    quoted = [repr(name) for name in names]
    if len(quoted) == 1:
        return quoted[0]
    return f"{', '.join(quoted[:-1])} or {quoted[-1]}"


def unknown(kind: str, name: object, choices: Iterable[str]) -> str:
    """Return the message for an unknown name, with suggestions and every valid name.

    Parameters
    ----------
    kind : str
        What was looked up, in the singular (``"field"``, ``"entity"``, ``"camera"``).
    name : object
        The name that was not found.
    choices : iterable of str
        Every valid name.

    Returns
    -------
    str
        ``"unknown field 'xpos2'; did you mean 'xpos'? Fields: qpos, xpos"``. The "did you mean" part is
        left out when nothing is close; with no valid names the message ends in ``"; there are none"``.
    """
    choices = sorted({str(choice) for choice in choices})
    head = f"unknown {kind} {name!r}"
    if not choices:
        return f"{head}; there are none"
    matches = close_matches(name, choices)
    hint = f"; did you mean {_quoted(matches)}?" if matches else ";"
    label = _plural(kind)
    label = label[:1].upper() + label[1:]
    return f"{head}{hint} {label}: {', '.join(choices)}"


__all__ = [
    "Error",
    "InvalidArgumentError",
    "InvalidTypeError",
    "OutOfRangeError",
    "DeviceError",
    "FieldError",
    "ShapeError",
    "OptionsError",
    "SceneError",
    "ControlError",
    "CameraError",
    "StateError",
    "SettingError",
    "UnknownNameError",
    "NotAttachedError",
    "UnsupportedModelError",
    "UnsupportedSettingError",
    "NotBuiltError",
    "DependencyError",
    "close_matches",
    "options_label",
    "unknown",
]
