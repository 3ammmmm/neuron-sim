"""Run the chip suite of ``tools/run_chip_suite.py`` with its journals in a chosen folder and JUnit files per shard.

Run from the repository root, on a Trainium instance:

    python -m tools.release_run.chip_suite --journals results/chip/journals -- -ra --tb=short

Everything after ``--`` goes to pytest, as with ``tools/run_chip_suite.py``. Without ``--``, every argument
other than ``--journals`` goes to pytest.

Why this wrapper exists:

- ``tools/run_chip_suite.py`` writes its logs, node journals and ``.exit`` files into a new temporary folder.
  The chip day keeps them in its results folder instead, next to every other output of the day, so that the
  triage of a crashed shard can read them later. ``DIR`` is created when missing and refused when it holds
  anything: each shard writes its files with exclusive creation, so an old run would make the suite fail.
- The suite runs pytest once per shard, in a child process. Each shard except the collection run gets
  ``--junitxml=DIR/<label>.xml``, so every shard leaves one JUnit file and the triage reads every test result,
  even when a later shard crashes the device.

Both changes are made without editing ``tools/run_chip_suite.py``: for the duration of the call this module
replaces the module attributes ``tempfile`` (with an object whose ``mkdtemp`` returns ``DIR``) and ``invoke``
(with a wrapper that adds the JUnit option) of ``tools.run_chip_suite``, and puts both back afterwards, also
when the suite raises. Everything else, from the serial order to the checks of each journal, is the suite's
own behaviour.

The exit status is the suite's, mapped as ``tools/run_chip_suite.py`` maps it (a negative status, a child
ended by a signal, becomes ``128 - status``), and 2 when ``DIR`` cannot be used.
"""

import argparse
import functools
import sys
from pathlib import Path

from tools import run_chip_suite as suite

__all__ = ["COLLECT_LABEL", "ROOT", "FolderError", "build_parser", "exit_status", "junit_invoke", "main", "prepare",
           "run"]

ROOT = Path(__file__).resolve().parents[2]
# Label run_chip_suite gives its collection run; it collects only and gets no JUnit file.
COLLECT_LABEL = "collect"


class FolderError(ValueError):
    """The journals folder cannot be used: it is not a folder, or it is not empty."""


class _FixedFolder:
    """Stands in for the ``tempfile`` module inside ``tools.run_chip_suite``: ``mkdtemp`` returns one folder."""

    def __init__(self, folder):
        self.folder = str(folder)

    def mkdtemp(self, *args, **kwargs):
        """Return the chosen folder; the arguments (``prefix=...``) are accepted and not used."""
        return self.folder


def prepare(journals):
    """Return ``journals`` as an absolute path to an empty folder, creating it (and its parents) when missing.

    The path is made absolute because the shards run with the repository root as their working folder.
    Raises :class:`FolderError` when the path exists and is not a folder, or is a folder that is not empty.
    """
    folder = Path(journals).expanduser().absolute()
    if folder.exists() and not folder.is_dir():
        raise FolderError(f"{folder} exists and is not a folder")
    if folder.is_dir() and any(folder.iterdir()):
        raise FolderError(f"{folder} is not empty; give a new or empty folder")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def junit_invoke(original, journals):
    """Return a wrapper of ``original`` (``run_chip_suite.invoke``) that asks every shard for a JUnit file.

    The wrapper takes the arguments of ``invoke`` (``root, directory, label, args, marker=''``) and returns what
    ``original`` returns. For every label except ``collect`` it calls ``original`` with
    ``--junitxml=<journals>/<label>.xml`` appended to ``args``; the list it was given is not changed. The option
    comes last, so it wins over a ``--junitxml`` among the pytest arguments.
    """
    journals = Path(journals)

    @functools.wraps(original)
    def invoke(root, directory, label, args, marker=""):
        if label != COLLECT_LABEL:
            args = [*args, f"--junitxml={journals / f'{label}.xml'}"]
        return original(root, directory, label, args, marker)

    return invoke


def run(root, journals, args):
    """Run ``run_chip_suite.run(root, args)`` with its files in ``journals`` and one JUnit file per shard.

    ``journals`` is prepared with :func:`prepare` (which raises :class:`FolderError` when it cannot be used).
    The module attributes ``tempfile`` and ``invoke`` of ``tools.run_chip_suite`` are replaced for the duration
    of the call and restored afterwards, also when the suite raises. Returns the suite's status unchanged.
    """
    folder = prepare(journals)
    saved_tempfile, saved_invoke = suite.tempfile, suite.invoke
    suite.tempfile = _FixedFolder(folder)
    suite.invoke = junit_invoke(saved_invoke, folder)
    try:
        return suite.run(root, list(args))
    finally:
        suite.tempfile, suite.invoke = saved_tempfile, saved_invoke


def exit_status(status):
    """Map a suite status to a process exit status as ``tools/run_chip_suite.py`` does: negative -> 128 - status."""
    return status if status >= 0 else 128 - status


def build_parser():
    """Return the parser of this module's own option, ``--journals``."""
    parser = argparse.ArgumentParser(
        prog="python -m tools.release_run.chip_suite", allow_abbrev=False,
        usage="%(prog)s --journals DIR [--] [pytest args]",
        description="Run the chip suite with its logs and journals in DIR and one JUnit file per shard.",
        epilog="Arguments after -- (or every argument this parser does not know) go to pytest.")
    parser.add_argument("--journals", required=True, metavar="DIR",
                        help="folder for the logs, journals, exit files and JUnit files; created when missing, "
                             "refused when not empty")
    return parser


def _split(argv):
    """Return ``(options, pytest_args)`` of a command line."""
    parser = build_parser()
    if "--" in argv:
        cut = argv.index("--")
        return parser.parse_args(argv[:cut]), argv[cut + 1:]
    return parser.parse_known_args(argv)


def main(argv=None):
    """Run the chip suite; return the exit status (2 when the journals folder cannot be used)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    options, pytest_args = _split(argv)
    try:
        status = run(ROOT, options.journals, pytest_args)
    except FolderError as error:
        print(f"chip_suite: {error}", file=sys.stderr)
        return 2
    return exit_status(status)


if __name__ == "__main__":
    raise SystemExit(main())
