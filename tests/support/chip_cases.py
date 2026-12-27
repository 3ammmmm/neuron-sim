"""An operator's simulator kernel cases, launched on the Trainium chip.

``cases(module)`` returns the simulator cases of a simulator test module, rewrapped as chip tests for a module under
tests/chip, together with the fixtures that module defines. A simulator case is a test marked ``simulator``, a test
with a parametrization value marked ``simulator``, or a test that requests (directly or through the module's
fixtures) a fixture with a parameter marked ``simulator``. Values and fixture parameters marked ``compiled`` or
``chip`` are left out: they are other levels with their own tests.

While the chip module runs, every kernel launch the simulator would run (``nki.simulate(function)(*inputs)``, called
by ``runtime.executor.launch``) executes on the NeuronCore instead, through the executor's device path, and each
test body checks the downloaded outputs against the reference with the simulator test's own assertions and
tolerances. The redirection is in place before any fixture of the module is set up, so a fixture that wraps
``nki.simulate`` to count launches counts chip launches.

``simulator_only`` becomes the chip witness: the reference must not run inside it, a call with kernel work must
reach the chip, and a call with none must not. A simulator launch that ``runtime.executor.launch`` did not start
cannot be sent to the chip and fails the case. A case that launches nothing on the chip (an argument check, an
empty batch) is skipped with that reason, so a passing case is one whose kernel ran on the device.
"""

import functools
import inspect
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from _pytest.mark.structures import ParameterSet

OTHER_LEVELS = ('compiled', 'chip')


def _is_fixture(value):
    return hasattr(value, '_fixture_function_marker')


def _level(value):
    """``'simulator'``, another level name, or None for a parameter value."""
    if not isinstance(value, ParameterSet):
        return None
    names = [getattr(item, 'name', None) or item.mark.name for item in value.marks]
    if 'simulator' in names:
        return 'simulator'
    return next((name for name in names if name in OTHER_LEVELS), None)


def _strip(value):
    marks = [item for item in value.marks if (getattr(item, 'name', None) or item.mark.name) != 'simulator']
    return pytest.param(*value.values, id=value.id, marks=marks)


def _marks(marks):
    """Return ``(selected, marks)``: whether the marks make a simulator case, and the marks for the chip."""
    selected = False
    kept = []
    for mark in marks:
        if mark.name == 'simulator':
            selected = True
            continue
        if mark.name == 'parametrize':
            names, values = mark.args[0], list(mark.args[1])
            ids = mark.kwargs.get('ids')
            listed = isinstance(ids, (list, tuple))
            out, out_ids = [], []
            for index, value in enumerate(values):
                level = _level(value)
                if level == 'simulator':
                    selected = True
                    value = _strip(value)
                elif level is not None:
                    continue
                out.append(value)
                if listed:
                    out_ids.append(ids[index])
            kwargs = dict(mark.kwargs, ids=out_ids) if listed else dict(mark.kwargs)
            mark = pytest.mark.parametrize(names, out, **kwargs).mark
        kept.append(mark)
    return selected, kept


def _fixtures(module):
    """Return ``(fixtures, simulator, other)``: the module's fixtures for the chip, the fixture names that make a
    requesting test a simulator case, and the names whose every parameter is another level."""
    defined = {name: value for name, value in vars(module).items() if _is_fixture(value)}
    fixtures, simulator, other = {}, set(), set()
    requests = {}
    for name, value in defined.items():
        marker = value._fixture_function_marker
        function = value._get_wrapped_function()
        requests[marker.name or name] = set(inspect.signature(function).parameters)
        params = marker.params
        levels = [_level(item) for item in params or ()]
        if not any(levels):
            fixtures[name] = value
            continue
        if 'simulator' in levels:
            simulator.add(marker.name or name)
        keep = [level in ('simulator', None) for level in levels]
        kept = tuple(_strip(item) if level == 'simulator' else item
                     for item, level, on in zip(params, levels, keep, strict=True) if on)
        if not kept:
            other.add(marker.name or name)
            continue
        ids = marker.ids
        if isinstance(ids, (list, tuple)):
            ids = [item for item, on in zip(ids, keep, strict=True) if on]
        fixtures[name] = pytest.fixture(function, scope=marker.scope, params=kept, autouse=marker.autouse,
                                        ids=ids, name=marker.name)
    changed = True
    while changed:
        changed = False
        for name, wanted in requests.items():
            if name not in simulator and name not in other and wanted & simulator:
                simulator.add(name)
                changed = True
    return fixtures, simulator, other


class _Chip:
    """Every simulator launch of ``executor.launch`` goes to the device while the module runs."""

    def __init__(self):
        self.kernels = {}
        self.launches = 0

    def launch(self, function, inputs):
        from neuron_sim.runtime import executor

        kernel = self.kernels.get(id(function))
        if kernel is None:
            raise AssertionError('a simulator launch outside runtime.executor.launch cannot run on the chip')
        self.launches += 1
        return executor._launch_on_device(kernel, inputs)

    def simulate(self, function):
        def run(*inputs):
            return self.launch(function, inputs)

        return run

    def recorder(self, launch):
        def record(kernel, *inputs):
            self.kernels[id(kernel.function)] = kernel
            return launch(kernel, *inputs)

        return record

    def witness(self):
        chip = self

        @contextmanager
        def chip_only(launch=True):
            """The chip form of ``simulator_only``: no reference call; a launch exactly when there is work."""
            from neuron_sim import ops
            from neuron_sim.runtime import conv

            root = Path(conv.__file__).resolve().parents[2]
            units = [ops.get(name) for name in ops.names(internal=True)]
            numpy_ref = {str(root.joinpath(*unit.module.split('.'), 'reference.py')) for unit in units
                         if unit.shape == 'package' and unit.reference}
            numpy_ref |= {str(root.joinpath(*unit.module.split('.'))) + '.py' for unit in units
                          if unit.shape == 'module' and unit.reference and not unit.kernel}
            before = chip.launches
            old = sys.getprofile()

            def observe(frame, event, arg):
                if event == 'call' and frame.f_code.co_filename in numpy_ref:
                    raise AssertionError('chip case called the reference')
                if old is not None:
                    old(frame, event, arg)

            sys.setprofile(observe)
            try:
                yield
            finally:
                sys.setprofile(old)
            if launch:
                assert chip.launches > before, 'no kernel launch reached the chip'
            else:
                assert chip.launches == before, 'chip launched for a call with no work'

        return chip_only


def _redirect(module, holder):
    @pytest.fixture(scope='module', autouse=True)
    def _chip_launches():
        import nki

        from neuron_sim.runtime import executor
        from tests.support import kernel_contract_checks as contract

        chip = holder['chip'] = _Chip()
        witness = chip.witness()
        with ExitStack() as stack:
            stack.enter_context(patch.object(executor, 'launch', chip.recorder(executor.launch)))
            stack.enter_context(patch.object(nki, 'simulate', chip.simulate))
            stack.enter_context(patch.object(contract, 'simulator_only', witness))
            if hasattr(module, 'simulator_only'):
                stack.enter_context(patch.object(module, 'simulator_only', witness))
            yield chip
        holder.pop('chip')

    return _chip_launches


def _case(function, marks, holder):
    @functools.wraps(function)
    def case(*args, **kwargs):
        chip = holder['chip']
        before = chip.launches
        function(*args, **kwargs)
        if chip.launches == before:
            pytest.skip('no kernel launch: the case runs nothing on the chip')

    case.pytestmark = marks
    return case


def cases(module, *, exclude=None):
    """The chip cases and fixtures of simulator test ``module``; ``exclude`` maps a test name to the reason."""
    exclude = dict(exclude or {})
    module_marks = getattr(module, 'pytestmark', [])
    module_marks = list(module_marks) if isinstance(module_marks, (list, tuple)) else [module_marks]
    fixtures, simulator, other = _fixtures(module)
    holder = {}
    found = dict(fixtures, _chip_launches=_redirect(module, holder))
    selected_names = []
    for name, function in vars(module).items():
        if not name.startswith('test_') or not callable(function) or name in exclude:
            continue
        selected, marks = _marks(list(getattr(function, 'pytestmark', ())) + module_marks)
        wanted = set(inspect.signature(function).parameters)
        if wanted & other and not wanted & simulator:
            continue
        if selected or wanted & simulator:
            found[name] = _case(function, marks, holder)
            selected_names.append(name)
    unknown = set(exclude) - set(vars(module))
    if unknown:
        raise ValueError(f'{module.__name__} has no tests {sorted(unknown)}')
    if not selected_names:
        raise ValueError(f'{module.__name__} has no simulator cases')
    return found
