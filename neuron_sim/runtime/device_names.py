"""Public and internal names of the three devices.

Inside the package a device is one of three short strings: ``'reference'`` (the NumPy reference on the
host), ``'sim'`` (the kernels in the NKI simulator) and ``'trn'`` (the compiled kernels on a
Trainium core). The public names are ``'cpu'`` (also ``'reference'``), ``'simulator'`` and
``'trainium'`` (also ``'trn'``); the short strings keep working. The public entry points call
:func:`canonical` first and then validate the result, so every internal comparison uses the short
strings. This table is the one source of the device names; ``neuron_sim.sim.DEVICES`` is built from it.
"""

CODES = ('reference', 'sim', 'trn')
ALIASES = {
    'cpu': 'reference',
    'twin': 'reference',  # older name of the reference device, still accepted
    'simulator': 'sim',
    'trainium': 'trn',
}
LONG_NAMES = {'reference': 'cpu', 'sim': 'simulator', 'trn': 'trainium'}
EXPECTED = "'cpu', 'simulator' or 'trainium' (also accepted: 'reference', 'trn')"
"""How error messages list the device names."""


def canonical(device):
    """Return the internal string for a device name and any other value unchanged.

    ``canonical('simulator')`` is ``'sim'``, ``canonical('cpu')`` is ``'reference'`` and ``canonical('sim')``
    is ``'sim'``. Matching is exact or on the lower-cased string. A value that is not a device name at
    all is returned as it is, so that the caller's own validation reports it.
    """
    if isinstance(device, str):
        for key in (device, device.lower()):
            if key in ALIASES:
                return ALIASES[key]
            if key in CODES:
                return key
    return device
