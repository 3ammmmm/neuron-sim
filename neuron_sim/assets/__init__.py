"""Model files that ship with the package, found by short name or by relative path.

The files live in ``models/`` beside this module; ``models/index.json`` maps short names to files.

    from neuron_sim import assets

    assets.path("humanoid")                      # models/humanoid/humanoid.xml
    assets.path("tendon", 3)                     # the fourth file of a name that has several
    assets.model_path("props/energy.xml")        # a path relative to models/
    assets.names()                               # every short name

Where each file comes from is recorded in ``README.md`` in this folder.
"""

import json
from os import fspath
from pathlib import Path

__all__ = ["MODELS_DIR", "asset", "files", "model_path", "names", "path"]

MODELS_DIR = Path(__file__).resolve().parent / "models"


def _entries():
    """Map every short name to its relative file paths, as listed in ``index.json``."""
    with open(MODELS_DIR / "index.json", encoding="utf-8") as handle:
        index = json.load(handle)
    entries = {name: tuple(paths) for name, paths in index["models"].items()}
    entries.update({name: (relative,) for name, relative in index["props"].items()})
    return entries


def names():
    """Return the short names of the shipped models, sorted."""
    return tuple(sorted(_entries()))


def files(name):
    """Return the paths of every file listed under one short name, in index order.

    Parameters
    ----------
    name : str or os.PathLike
        A short name of :func:`names`, such as ``"tendon"``.

    Returns
    -------
    tuple of pathlib.Path
        Absolute paths of the files.

    Raises
    ------
    FileNotFoundError
        No shipped model has that name; the message lists the available names.
    """
    entries = _entries()
    key = fspath(name)
    if key not in entries:
        raise FileNotFoundError(f"no shipped model named {key!r}; available names: {', '.join(sorted(entries))}")
    return tuple(model_path(relative) for relative in entries[key])


def model_path(relative):
    """Return the path of one shipped file, given its path relative to the models folder.

    Parameters
    ----------
    relative : str or os.PathLike
        A path inside the models folder, such as ``"humanoid/humanoid.xml"``; absolute paths and ``..`` are
        refused.

    Returns
    -------
    pathlib.Path
        The absolute path of the file.

    Raises
    ------
    FileNotFoundError
        There is no such shipped file; the message lists the shipped model files.
    """
    part = Path(fspath(relative))
    candidate = MODELS_DIR / part
    if part.is_absolute() or ".." in part.parts or not candidate.is_file():
        available = sorted(path for paths in _entries().values() for path in paths)
        raise FileNotFoundError(
            f"no shipped model file {fspath(relative)!r} under {MODELS_DIR}; available files: {', '.join(available)}"
        )
    return candidate


def path(name=None, index=0):
    """Return the path of a shipped model; ``ns.asset`` is this function.

    Parameters
    ----------
    name : str or os.PathLike, optional
        A short name such as ``"humanoid"``, resolved through ``index.json``. A name with a file suffix, such
        as ``"props/energy.xml"``, is taken as a path relative to the models folder. Without a name, the
        models folder itself is returned.
    index : int, optional
        Which file, when the name lists several; default the first.

    Returns
    -------
    pathlib.Path
        The absolute path of the model file (or of the models folder).

    Raises
    ------
    FileNotFoundError
        The name is unknown; the message lists the available names.
    IndexError
        ``index`` is out of range for that name.
    """
    if name is None:
        return MODELS_DIR
    entries = _entries()
    key = fspath(name)
    if key in entries:
        listed = entries[key]
        if not 0 <= index < len(listed):
            raise IndexError(f"model {key!r} has {len(listed)} file(s); index {index} is out of range")
        return model_path(listed[index])
    if Path(key).suffix:
        return model_path(key)
    raise FileNotFoundError(f"no shipped model named {key!r}; available names: {', '.join(sorted(entries))}")


asset = path
