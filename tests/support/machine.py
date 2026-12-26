"""Facts about the machine a chip test runs on, for the reports those tests write.

Chip tests record the build target, the software versions and the NeuronCores they ran on next to
their numbers. This module gives those facts without reading any path that only some machines have:

- ``image()``: the build target and the software versions. They come from the JSON file named by
  $NEURON_SIM_IMAGE when it is set. Otherwise the versions come from the installed packages and the
  target from the product name of the instance. ``image(target='trn2')`` also skips the test, with the
  reason, when the target is not known or is another one.
- ``visible_cores()``: the NeuronCore range in $NEURON_RT_VISIBLE_CORES. A test that needs it is
  skipped, with the reason, when it is not set.
- ``product_name()``: the product name the machine reports about itself, or ``'unknown'``.
"""

import json
import os
import platform
import re
from importlib import metadata
from pathlib import Path

import pytest

IMAGE_VARIABLE = 'NEURON_SIM_IMAGE'
CORES_VARIABLE = 'NEURON_RT_VISIBLE_CORES'
# The instance family at the start of a product name, for example 'trn2' in 'trn2.48xlarge' or 'trn2u.48xlarge'.
FAMILY = re.compile(r'^(trn\d+|inf\d+)')
VERSION_KEYS = ('python', 'numpy', 'mujoco', 'nki', 'neuronx-cc', 'nrtpy', 'aws-neuronx-runtime-lib')
SYSTEM_PACKAGES = frozenset({'aws-neuronx-runtime-lib'})   # installed by the system, not by pip: no metadata
PRODUCT_NAME = Path('/sys/devices/virtual/dmi/id/product_name')
UNKNOWN = 'unknown'


def image(target=None):
    """The build target and the software versions of this machine, for chip test reports.

    Returns ``{'target': ..., 'versions': {key: version}, 'source': ...}``. Every key of VERSION_KEYS is
    present in ``versions``; a version that cannot be found reads ``'unknown'``, and so does a target.

    With $NEURON_SIM_IMAGE set, the facts come from that JSON file, which holds an object
    ``{"target": ..., "versions": {...}}``; ``source`` is the path of the file. A file that is missing,
    cannot be read or does not hold an object skips the test, with the reason. A file without a target
    gets the target of the product name, as below.

    Without it, the target is the instance family in the product name the machine reports
    (``'trn2'`` on a trn2.48xlarge), or ``'unknown'``. It is never read from
    $NEURON_PLATFORM_TARGET_OVERRIDE: the runtime sets that variable itself, so it says nothing about
    the machine. The versions come from the installed packages and the interpreter, and ``source`` is
    ``'installed packages'``. The Neuron runtime library is a system package with no Python metadata,
    so it reads ``'unknown'`` here; name it in a $NEURON_SIM_IMAGE file to have it in the reports.

    With ``target`` given (for example ``'trn2'``), a test on a machine whose target is unknown or
    different is skipped, with the reason.
    """
    path = os.environ.get(IMAGE_VARIABLE)
    if path:
        facts = _image_file(Path(path))
    else:
        facts = dict(target=_product_target(), versions={key: _installed(key) for key in VERSION_KEYS},
                     source='installed packages')
    if target is not None and facts['target'] != target:
        if facts['target'] == UNKNOWN:
            pytest.skip(f'this test is for {target}, and the target of this machine is not known: set '
                        f'{IMAGE_VARIABLE} to a JSON file {{"target": "{target}", "versions": {{...}}}}')
        pytest.skip(f'this test is for {target}; this machine is {facts["target"]} (from {facts["source"]})')
    return facts


def visible_cores():
    """The NeuronCore range this process may use, from $NEURON_RT_VISIBLE_CORES.

    Skips the test, with the reason, when the variable is not set or is empty.
    """
    cores = os.environ.get(CORES_VARIABLE)
    if not cores:
        pytest.skip(f'{CORES_VARIABLE} is not set: set it to the NeuronCore range this test may use, for example 0-1')
    return cores


def product_name():
    """The machine's product name (for example the instance type), or ``'unknown'`` when it cannot be read."""
    try:
        name = PRODUCT_NAME.read_text().strip()
    except OSError:
        return UNKNOWN
    return name or UNKNOWN


def _image_file(path):
    """The facts of a JSON file named by $NEURON_SIM_IMAGE; skips the test when the file cannot be used."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        pytest.skip(f'{IMAGE_VARIABLE}={path} cannot be read: {error}')
    if not isinstance(data, dict):
        pytest.skip(f'{IMAGE_VARIABLE}={path} cannot be read: it holds a {type(data).__name__}, not an object')
    versions = data.get('versions')
    if not isinstance(versions, dict):
        versions = {}
    return dict(target=str(data.get('target') or _product_target()),
                versions={key: str(versions.get(key, UNKNOWN)) for key in VERSION_KEYS},
                source=str(path))


def _product_target():
    """The instance family at the start of the product name ('trn2' on trn2.48xlarge), or 'unknown'."""
    match = FAMILY.match(product_name())
    return match.group(1) if match else UNKNOWN


def _installed(key):
    """The version of one entry of VERSION_KEYS on this machine, or 'unknown'."""
    if key == 'python':
        return platform.python_version()
    if key in SYSTEM_PACKAGES:
        return UNKNOWN
    try:
        return metadata.version(key)
    except metadata.PackageNotFoundError:
        return UNKNOWN
