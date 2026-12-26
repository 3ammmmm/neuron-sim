"""Which NKI toolchain packages this machine has, and whether they are the real ones.

The NumPy reference of every operator needs only NumPy and MuJoCo. Running a kernel needs the NKI
toolchain as well:

- ``device="simulator"`` runs the NKI kernels in the NKI simulator on a CPU and needs ``nki``.
- ``device="trainium"`` runs them on a NeuronCore of a Trainium instance and needs ``nki``,
  ``neuronx-cc`` (the compiler, imported as ``neuronxcc``) and ``nrtpy`` (the runtime), plus the
  device node ``/dev/neuron0``.

These packages come from the Neuron package index, https://pip.repos.neuron.amazonaws.com, not
from PyPI. PyPI holds placeholder packages with the same names (nki 0.1, neuronx-cc 1.0.post1,
nrtpy 0.0.1) that install cleanly and contain nothing usable. :data:`PACKAGES` gives the oldest
version of each package that works; anything older, the placeholders included, is reported as a
problem with the reason and the command that installs the real package, run in the root of the
source tree (docs/install.md has the details)::

    pip install ".[simulator]" --extra-index-url https://pip.repos.neuron.amazonaws.com

This module uses the standard library only and imports none of the packages it checks. Ask it
from Python (:func:`problem`, :func:`usable`, :func:`report`) or from the command line::

    python -m neuron_sim.ops.toolchain                      # one line per package and device
    python -m neuron_sim.ops.toolchain --json               # the same as JSON
    python -m neuron_sim.ops.toolchain --require simulator  # exit status 1 when the simulator cannot run
"""

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path

__all__ = [
    'DEVICE_NODE', 'NEEDS', 'NEURON_INDEX', 'PACKAGES',
    'install_command', 'installed', 'main', 'problem', 'problems', 'report', 'usable', 'version_tuple',
]

# The package index that holds the real toolchain packages.
NEURON_INDEX = 'https://pip.repos.neuron.amazonaws.com'
# import name -> (distribution name, oldest version that works). PyPI holds placeholders of these names
# with lower versions; the floors exclude them. Keep this a plain literal: tools/check_release.py reads it
# with ast.literal_eval and compares it with the extras in pyproject.toml.
PACKAGES = {
    'nki': ('nki', '0.8.0'),
    'neuronxcc': ('neuronx-cc', '2.29'),
    'nrtpy': ('nrtpy', '2.36'),
}
# device -> import names it needs.
NEEDS = {'reference': (), 'simulator': ('nki',), 'trainium': ('nki', 'neuronxcc', 'nrtpy')}
# The device node of the first NeuronCore device; it exists only on a Trainium instance.
DEVICE_NODE = '/dev/neuron0'
# device -> the optional-dependency group of the package that installs what it needs.
_EXTRAS = {'simulator': 'simulator', 'trainium': 'trn'}
# Where the install commands are run, and where the install is described.
_WHERE = 'in the root of the source tree; see docs/install.md'
# Distributions report() lists besides the toolchain, in this order.
_OTHERS = ('numpy', 'mujoco', 'scipy')


def version_tuple(text):
    """Return the leading dot-separated integers of a version string as a tuple.

    ``"2.29.16866.0"`` gives ``(2, 29, 16866, 0)``, ``"1.0.post1"`` gives ``(1, 0)``, ``"0.8.0rc1"``
    gives ``(0, 8, 0)`` and ``""`` gives ``()``. Reading stops at the first part that does not start
    with a digit, and after a part that has anything behind its digits. Tuples compare element by
    element, so ``version_tuple(a) < version_tuple(b)`` orders release versions.
    """
    numbers = []
    for part in str(text).split('.'):
        end = 0
        while end < len(part) and part[end] in '0123456789':
            end += 1
        if end == 0:
            break
        numbers.append(int(part[:end]))
        if end < len(part):
            break
    return tuple(numbers)


def installed(module):
    """Return the installed version of a distribution, or None when no metadata for it is found.

    ``module`` is an import name of :data:`PACKAGES` (``"neuronxcc"`` looks up ``neuronx-cc``) or any
    other distribution name (``"numpy"``). Only the package metadata is read; nothing is imported.
    """
    dist = PACKAGES[module][0] if module in PACKAGES else module
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _found(module):
    """True when the import system can find ``module`` without importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except ValueError:                          # imported already, but without a spec
        return True


def problem(module):
    """Return None when the toolchain package ``module`` can be used, else one sentence that says why not.

    ``module`` is an import name of :data:`PACKAGES`; any other name raises ``ValueError``. The
    package is usable when its metadata version is at least the floor in :data:`PACKAGES`. Without
    metadata it is usable when the import system finds it (an install without metadata cannot be
    checked, so it is accepted) and missing when it does not. A version below the floor is the
    placeholder from PyPI or a release that is too old.
    """
    if module not in PACKAGES:
        known = ', '.join(sorted(PACKAGES))
        raise ValueError(f'{module!r} is not a toolchain package (known: {known})')
    dist, floor = PACKAGES[module]
    version = installed(module)
    if version is not None:
        if version_tuple(version) < version_tuple(floor):
            return (f'{dist} {version} is installed, but {dist} {floor} or newer is needed; the {dist} on PyPI is '
                    f'a placeholder: install it from the Neuron package index ({NEURON_INDEX})')
        return None
    if not _found(module):
        return f'{dist} is not installed (install it from the Neuron package index, {NEURON_INDEX})'
    return None


def problems(modules):
    """Return the :func:`problem` sentences of the packages in ``modules`` that are not usable, in order."""
    found = (problem(module) for module in modules)
    return [text for text in found if text is not None]


def usable(module):
    """True when the toolchain package ``module`` can be used: :func:`problem` has nothing to say."""
    return problem(module) is None


def install_command(device):
    """Return the pip command that installs the package with what ``device`` needs, and where to run it.

    The command installs from a source checkout: ``pip install ".[simulator]" --extra-index-url ...``,
    followed by ``(in the root of the source tree; see docs/install.md)``. ``"simulator"`` and
    ``"trainium"`` name the optional dependencies (``simulator`` and ``trn``) and the Neuron package
    index; ``"reference"`` needs no extra. Any other device raises ``ValueError``.
    """
    if device == 'reference':
        return f'pip install . ({_WHERE})'
    if device not in _EXTRAS:
        raise ValueError(f'unknown device {device!r}; expected one of {", ".join(NEEDS)}')
    return f'pip install ".[{_EXTRAS[device]}]" --extra-index-url {NEURON_INDEX} ({_WHERE})'


def _reasons(device, node):
    reasons = problems(NEEDS[device])
    if device == 'trainium' and not node:
        reasons.append(f'no Trainium device ({DEVICE_NODE} not found)')
    return reasons


def report():
    """Return what this machine has, as a dict that keeps its order and converts to JSON.

    Keys: ``python`` (the interpreter version); ``numpy``, ``mujoco``, ``scipy`` and ``neuron_sim``
    (installed version, or None; ``neuron_sim`` is None when it runs from a source checkout that was
    not installed); one key per toolchain distribution (``nki``, ``neuronx-cc``, ``nrtpy``) with
    ``{"version", "minimum", "problem"}``; ``device_node`` (True when :data:`DEVICE_NODE` exists);
    ``devices``, which maps each device to ``"ready"`` or the reasons it cannot run, joined by
    ``"; "``.
    """
    result = {'python': platform.python_version()}
    for dist in _OTHERS + ('neuron_sim',):
        result[dist] = installed(dist)
    for module, (dist, floor) in PACKAGES.items():
        result[dist] = {'version': installed(module), 'minimum': floor, 'problem': problem(module)}
    node = Path(DEVICE_NODE).exists()
    result['device_node'] = node
    result['devices'] = {device: '; '.join(_reasons(device, node)) or 'ready' for device in NEEDS}
    return result


def _lines(facts):
    yield f'python {facts["python"]}'
    for dist in _OTHERS + ('neuron_sim',):
        version = facts[dist]
        if version is None and dist == 'neuron_sim':
            yield 'neuron_sim no package metadata (a source checkout that was not installed)'
        else:
            yield f'{dist} {version or "not installed"}'
    for dist, floor in PACKAGES.values():
        entry = facts[dist]
        line = f'{dist} {entry["version"] or "not installed"} (minimum {floor})'
        yield line + (f': {entry["problem"]}' if entry['problem'] else '')
    yield f'device node {DEVICE_NODE}: {"found" if facts["device_node"] else "not found"}'
    for device, state in facts['devices'].items():
        yield f'device {device}: {state}'


def main(argv=None):
    """Print the toolchain report; with ``--require DEVICE`` return 1 when that device cannot run.

    When the device is not ready, the reasons go to standard error, followed by the install
    command when a toolchain package is missing or too old. Returns 0 otherwise.
    """
    parser = argparse.ArgumentParser(
        prog='python -m neuron_sim.ops.toolchain',
        description='Report the NKI toolchain of this machine and which devices can run.')
    parser.add_argument('--json', action='store_true', help='print the report as JSON')
    parser.add_argument('--require', choices=tuple(NEEDS), metavar='DEVICE',
                        help='exit with status 1 unless DEVICE (reference, simulator, trainium) can run')
    args = parser.parse_args(argv)
    facts = report()
    if args.json:
        print(json.dumps(facts, indent=2))
    else:
        for line in _lines(facts):
            print(line)
    if args.require is None or facts['devices'][args.require] == 'ready':
        return 0
    print(f'device {args.require} cannot run:', file=sys.stderr)
    for reason in _reasons(args.require, facts['device_node']):
        print(f'  {reason}', file=sys.stderr)
    if problems(NEEDS[args.require]):
        print(f'install: {install_command(args.require)}', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
