"""Keep only the simulator cases of the modules that replay a simulator test module on the chip (``entry.replay``).

A case is kept when it carries the ``simulator`` mark and no parameter of it selects the ``compiled`` level: that
level runs the trn2 program in the instruction-level replay on the host, never on a NeuronCore. A test marked both
``simulator`` and ``compiled`` that picks its level by a parameter keeps its simulator parametrizations, and so does a
parameter that carries both marks itself (``test_render_instances``' level1 launches through ``simulate_batch``);
an unmarked level parameter selects the compiled level by one of the names in ``COMPILED``.
"""

COMPILED = ('compiled', 'compiler', 'level2', 'trn2')


def _compiled_parameter(item):
    callspec = getattr(item, 'callspec', None)
    if callspec is None:
        return False
    names = {mark.name for mark in callspec.marks}
    return (('compiled' in names and 'simulator' not in names)
            or any(isinstance(value, str) and value in COMPILED for value in callspec.params.values()))


def pytest_collection_modifyitems(config, items):
    kept, dropped = [], []
    for item in items:
        replayed = getattr(getattr(item, 'module', None), 'REPLAYED', None) is not None
        simulator = item.get_closest_marker('simulator') is not None and not _compiled_parameter(item)
        (dropped if replayed and not simulator else kept).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept
