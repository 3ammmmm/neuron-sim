"""The operator registry: find every feature by name and call it on the reference or on a device.

    from neuron_sim import ops

    print(ops.list("pbd"))                     # one line per operator of a topic
    op = ops.get("pbd_velocity_recovery")      # the declaration, with topic and path
    velocity = ops.run("pbd_velocity_recovery", dt, before, after, inv_mass, valid)
    velocity = ops.run("pbd_velocity_recovery", dt, before, after, inv_mass, valid, device="simulator")

Listing and metadata read ``neuron_sim.ops._manifest``, which ``tools/build_manifest.py`` generates
from the ``OPERATOR`` declarations. They import no feature. A role file is imported only when it
is asked for, by the dotted name the manifest gives, and the device toolchain only when a kernel
role is. On a machine without the toolchain every operator is listed, every NumPy reference runs,
and whatever needs a kernel raises :class:`ToolchainMissing`. No device ever substitutes for
another.

:func:`locate` and :func:`provide` are also how the runtime finds code by name. The launcher asks
for ``locate(segment, "kernel")`` or ``locate(segment, "reference")``; a host unit that supplies an
implementation under a segment name registers it with ``provide``. The two share one table keyed
by ``(role, name)``. The first object registered under a key stays there: ``provide`` returns the
registered object, and the caller compares it with its own and raises on a conflict.
"""

import builtins as _builtins
import inspect
from dataclasses import fields
from difflib import get_close_matches
from functools import wraps
from importlib import import_module
from threading import RLock
from types import SimpleNamespace as _Namespace

from neuron_sim.ops import _manifest
from neuron_sim.ops.operator import DEVICES, ROLES, STATUSES, Operator

__all__ = [
    'DeviceUnavailable', 'Listing', 'MissingOperator', 'ToolchainMissing',
    'build', 'device_entry', 'entry', 'find', 'get', 'label', 'launch', 'list', 'locate', 'names', 'of_sim',
    'own_module', 'provide', 'reference', 'run', 'signature', 'topics',
]

# Guards the two dictionaries below. It is never held while a module is imported.
_LOCK = RLock()
# name -> Operator, built from the manifest on first request.
_OPERATORS = {}
# (role, name) -> implementation: what ``provide`` registered and what ``locate`` imported.
# A value of None marks the key as absent: ``locate`` raises ``MissingOperator`` for it.
_PROVIDED = {}
_FIELDS = frozenset(item.name for item in fields(Operator)) - {'name'}
# The import names of the toolchain packages: the keys of neuron_sim.ops.toolchain.PACKAGES (a test checks that
# they agree). Written out so that importing the registry does not import that module, which is also run as
# ``python -m neuron_sim.ops.toolchain``.
_TOOLCHAIN = ('nki', 'nrtpy', 'neuronxcc')


class MissingOperator(LookupError):
    """No operator, or no such role of an operator, is known under that name.

    Code that turns a missing implementation into its own error must first ask :meth:`concerns`: the
    same exception also arrives when the role file exists and something it looks up while it is
    imported is missing.

    Parameters
    ----------
    message : str
        What is missing; it names close or available names where it can.
    name : str, optional
        The unit that was asked for, without topic and without leading underscores (kept as ``name``).
    role : str, optional
        The role that was asked for (kept as ``role``); None for a lookup by name only.
    """

    def __init__(self, message, name=None, role=None):
        super().__init__(message)
        self.name = name
        self.role = role

    def concerns(self, name, role=None):
        """True when this error says that exactly this unit, and exactly this role of it, is missing.

        ``name`` may carry a topic prefix or leading underscores, as everywhere in the registry::

            try:
                module = ops.locate(segment, "kernel")
            except ops.MissingOperator as error:
                if not error.concerns(segment, "kernel"):
                    raise                     # something else is missing; not this segment
                raise MissingSegment(...) from error

        Parameters
        ----------
        name : str
            The unit, with or without topic and leading underscores.
        role : str, optional
            The role; None for a lookup by name only.

        Returns
        -------
        bool
        """
        return self.name is not None and self.name == _unit(name).rpartition('.')[2] and self.role == role


class DeviceUnavailable(NotImplementedError):
    """The operator exists but cannot be called this way on the requested device."""


class ToolchainMissing(ModuleNotFoundError):
    """A role file needs the NKI toolchain and the toolchain cannot be imported on this machine.

    ``name`` is the module that could not be imported (``nki``, ``nrtpy`` or ``neuronxcc``).
    """


# -- listing and metadata: manifest only ---------------------------------------------------------

def topics():
    """Return the topics that hold at least one operator, sorted."""
    return tuple(sorted({row['topic'] for row in _manifest.OPERATORS.values()}))


def names(topic=None, *, internal=False, wired=None, status=None):
    """Return operator names as a sorted tuple. Reads the manifest; imports no feature.

    Parameters
    ----------
    topic : str, optional
        Only that topic package, for example ``"mpm"``; an unknown topic raises.
    internal : bool, optional
        Also include the building blocks declared ``internal=True``; default False.
    wired : bool, optional
        True or False keeps only operators that ``Sim`` or a topic's ``solver.py`` does or does not reach:
        over static imports, by-name ``ns.ops`` calls whose name is written in the source, binding segments
        and the option-table rows run by name (``tools/build_manifest.py`` gives the rule). A name computed
        at run time is not followed; a topic's ``Solver.OPERATORS`` table says which operators run inside a step.
    status : str, optional
        ``"chip"``, ``"simulator"`` or ``"reference"`` keeps only that status. These are statuses, not
        device names: ``"sim"`` or ``"trainium"`` is refused.

    Returns
    -------
    tuple of str
        The names, sorted.

    Raises
    ------
    MissingOperator
        ``topic`` is not a topic.
    ValueError
        ``status`` is not one of the statuses.
    TypeError
        ``wired`` is not None, True or False.
    """
    table = _manifest.OPERATORS
    if topic is not None and topic not in topics():
        raise MissingOperator(f'no topic {topic!r}; topics: {", ".join(topics()) or "none"}')
    if status is not None and status not in STATUSES:
        raise ValueError(f'no status {status!r}; a status is one of {", ".join(STATUSES)}')
    if wired is not None and not isinstance(wired, bool):
        raise TypeError(f'wired must be None, True or False, not {wired!r}')
    return tuple(sorted(
        name for name, row in table.items()
        if (topic is None or row['topic'] == topic)
        and (internal or not row.get('internal', False))
        and (wired is None or row.get('wired', False) == wired)
        and (status is None or row.get('status', 'reference') == status)))


class Listing(tuple):
    """Operator names, sorted. It is a tuple of strings; printing it shows one line per operator."""

    __slots__ = ()

    def __str__(self):
        if not self:
            return '(no operators)'
        operators = [get(name) for name in self]
        width = max(len(name) for name in self)
        place = max(len(operator.topic) for operator in operators)
        return '\n'.join(
            f'{operator.name:<{width}}  {operator.topic:<{place}}  {operator.status:<9}  '
            f'{operator.invocation:<9}  {operator.summary}' for operator in operators)


def list(topic=None, *, internal=False, wired=None, status=None):   # noqa: A001
    """Return the same names as :func:`names`, as a :class:`Listing`.

    A ``Listing`` is a tuple of names, so it can be indexed, iterated and tested with ``in``.
    ``print(ops.list("pbd"))`` shows a table with one line per operator: name, topic, status,
    invocation pattern and summary. Reads the manifest; imports no feature.

    Parameters
    ----------
    topic : str, optional
        Only that topic package, for example ``"mpm"``; default every topic.
    internal : bool, optional
        Also list the building blocks declared ``internal=True``; default False.
    wired : bool, optional
        True or False keeps only operators that static imports from ``Sim`` or a topic's ``solver.py``
        do or do not reach; default both.
    status : str, optional
        ``"chip"``, ``"simulator"`` or ``"reference"`` keeps only that status.

    Returns
    -------
    Listing
        The names, sorted.

    Raises
    ------
    MissingOperator
        ``topic`` is not a topic.
    ValueError
        ``status`` is not one of the statuses.
    TypeError
        ``wired`` is not None, True or False.
    """
    return Listing(names(topic, internal=internal, wired=wired, status=status))


def find(text, *, internal=False):
    """Return the names whose name or summary contains ``text``, ignoring case, as a :class:`Listing`.

    Parameters
    ----------
    text : str
        The text to look for.
    internal : bool, optional
        Also search the building blocks declared ``internal=True``; default False.

    Returns
    -------
    Listing
        The matching names, sorted.

    Raises
    ------
    TypeError
        ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f'find takes a string, not {type(text).__name__}')
    needle = text.lower()
    table = _manifest.OPERATORS
    return Listing(name for name in names(internal=internal)
                   if needle in name.lower() or needle in table[name].get('summary', '').lower())


def _unit(name):
    """Return ``name`` without the leading underscores of its unit part; a topic prefix is kept.

    A segment name with leading underscores names the unit without them: some kernels keep
    ``"_chol"`` as the segment string of their binding while the unit is called ``chol``. Every
    function that takes a unit name passes it through here once, so both spellings are one name.
    """
    if not isinstance(name, str):
        return name
    topic, dot, unit = name.rpartition('.')
    return topic + dot + unit.lstrip('_')


def get(name):
    """Return the :class:`Operator` called ``name``. Reads the manifest; imports no feature.

    ``name`` is the unit name, ``"pbd_velocity_recovery"``, or the unit name qualified with its
    topic, ``"pbd.pbd_velocity_recovery"``. An unknown name, or a topic that is not the
    operator's own, raises :class:`MissingOperator`. Leading underscores of the unit name are
    ignored here and in every function that takes a unit name: ``"_chol"`` is ``"chol"``.

    Parameters
    ----------
    name : str
        The unit name, ``"pbd_velocity_recovery"``, or the unit name qualified with its topic,
        ``"pbd.pbd_velocity_recovery"``.

    Returns
    -------
    Operator
        The declaration, read from the manifest.

    Raises
    ------
    MissingOperator
        Unknown name, or a topic that is not the operator's own.
    TypeError
        ``name`` is not a string.
    """
    if not isinstance(name, str):
        raise TypeError(f'an operator name is a string, not {type(name).__name__}')
    topic, _, unit = _unit(name).rpartition('.')
    with _LOCK:
        operator = _OPERATORS.get(unit)
        if operator is None:
            row = _manifest.OPERATORS.get(unit)
            if row is None:
                raise MissingOperator(_unknown(unit), name=unit)
            declared = {key: value for key, value in row.items() if key in _FIELDS}
            operator = _OPERATORS[unit] = Operator(name=unit, **declared)
    if topic and topic != operator.topic:
        raise MissingOperator(f'{unit!r} belongs to topic {operator.topic!r}, not {topic!r}', name=unit)
    return operator


def _unknown(name):
    near = get_close_matches(name, _manifest.OPERATORS, n=5) if isinstance(name, str) else []
    hint = f' Close names: {", ".join(near)}.' if near else ''
    return f'no operator named {name!r}.{hint} ops.list() shows every name and ops.find(text) searches them.'


# -- code by name: one table for provided and imported implementations ----------------------------

def _roles(row):
    """The roles a manifest row has a file for, in the order of ``ROLES``.

    The same rule as ``Operator.has_role``: the declared ``roles`` (absent from the row when not
    declared) or a role tuple that lists a name.
    """
    declared = row.get('roles', ())
    return tuple(role for role in ROLES if role in declared or row.get(role))


def _check_role(role):
    if role not in ROLES:
        raise ValueError(f'role must be one of {ROLES}, not {role!r}')


def provide(name, role, implementation):
    """Register ``implementation`` as the ``role`` of ``name`` and return the registered object.

    The first object registered under ``(role, name)`` wins and stays: a later call returns that
    first object, not its own argument. This function never raises on a conflict. The caller
    compares the result with what it passed and raises its own error, with its own test of what
    counts as the same implementation::

        if ops.provide(BINDING.segment, "kernel", module) is not module:
            raise ImportError(f"conflicting step implementation: {BINDING.segment}")

    A role module that :func:`locate` has already imported for that key counts as registered, so
    providing after the first ``locate`` returns that module. ``name`` does not have to be an
    operator of the manifest: the runtime also registers stages whose names it makes up.
    Registering None marks the key as absent. ``"_chol"`` and ``"chol"`` are the same key.

    Parameters
    ----------
    name : str
        The unit or stage name.
    role : str
        ``"kernel"``, ``"reference"``, ``"static"`` or ``"host"``.
    implementation : object or None
        The object to register; None marks the role as absent.

    Returns
    -------
    object
        The object registered first under ``(role, name)``.
    """
    _check_role(role)
    with _LOCK:
        return _PROVIDED.setdefault((role, _unit(name)), implementation)


def locate(name, role):
    """Return the object that implements ``role`` of ``name``: a provided one, else the role module.

    ``role`` is ``"kernel"``, ``"reference"``, ``"static"`` or ``"host"``. ``name`` is a unit
    name without a topic; leading underscores are ignored, so the segment string ``"_chol"``
    finds the unit ``chol``. An implementation registered with :func:`provide` is returned first.
    Otherwise the unit's role module is imported by the dotted name in the manifest, remembered
    under ``(role, name)`` and returned.

    Raises :class:`MissingOperator` when nothing implements it: the name is neither provided nor
    in the manifest, or the unit has no such role. An ``ImportError`` raised while the role module
    is imported is passed on unchanged, except when the module that cannot be imported belongs to
    the NKI toolchain: that becomes :class:`ToolchainMissing`.

    Parameters
    ----------
    name : str
        A unit name without a topic.
    role : str
        ``"kernel"``, ``"reference"``, ``"static"`` or ``"host"``.

    Returns
    -------
    object
        The provided implementation or the imported role module.
    """
    _check_role(role)
    name = _unit(name)
    key = (role, name)
    with _LOCK:
        if key in _PROVIDED:
            implementation = _PROVIDED[key]
            if implementation is None:
                raise MissingOperator(f'{name}: the {role} role is marked absent', name=name, role=role)
            return implementation
    row = _manifest.OPERATORS.get(name)
    if row is None:
        raise MissingOperator(f'{_unknown(name)} Nothing is provided as its {role} role either.',
                              name=name, role=role)
    if role not in _roles(row):
        has = ', '.join(_roles(row)) or 'no role'
        raise MissingOperator(f'{name}: this unit has no {role} role (it has {has}) and none is provided',
                              name=name, role=role)
    path = row['module'] if row['shape'] == 'module' else f'{row["module"]}.{role}'
    try:
        module = import_module(path)
    except ImportError as error:
        missing = (error.name or '').partition('.')[0]
        if missing in _TOOLCHAIN:
            raise ToolchainMissing(_toolchain_text(name, role, error), name=error.name) from error
        raise
    with _LOCK:
        return _PROVIDED.setdefault(key, module)


def _toolchain_text(name, role, error):
    from neuron_sim.ops import toolchain

    needs = ('the kernel role is NKI code' if role == 'kernel'
             else f'the {role} role imports kernel code at module level')
    text = (f'{name}: {needs} and the NKI toolchain cannot be imported on this machine ({error}). '
            'Listing, metadata and the NumPy references that do not import a kernel work without it.')
    root = (error.name or '').partition('.')[0]
    if root not in toolchain.PACKAGES:
        return text
    found = toolchain.problem(root)
    if found is not None:
        text += f' {found}.'
    return text + ' Install: ' + toolchain.install_command('simulator' if root == 'nki' else 'trainium')


def label(name, role):
    """Return the text that names one role of one unit in records and messages: ``"com_pos.kernel"``.

    Leading underscores of ``name`` are dropped: ``label("_chol", "kernel")`` is ``"chol.kernel"``.
    It is a label, not a module path, and it is the same for a role module and for a provided
    implementation. Records, error messages and provided implementations all use this label.

    Parameters
    ----------
    name : str
        The unit name.
    role : str
        ``"kernel"``, ``"reference"``, ``"static"`` or ``"host"``.

    Returns
    -------
    str
    """
    _check_role(role)
    return f'{_unit(name)}.{role}'


def own_module(name):
    """Return the module called ``name``. A unit passes its own ``__name__`` to get itself.

    For a unit that registers itself: ``ops.provide(segment, "kernel", ops.own_module(__name__))``.
    While a module is being imported this returns that module, not a second copy.

    Parameters
    ----------
    name : str
        A dotted module name, usually the caller's ``__name__``.

    Returns
    -------
    module
    """
    return import_module(name)


def unit_of(module):
    """Return the name of the unit a module belongs to: ``"broadphase"`` for its kernel module.

    A unit is a module or a folder of role files (``<unit>.kernel``, ``<unit>.reference``, ...);
    this returns the unit name for either shape. A trailing role part is dropped, and so are
    leading underscores, as everywhere in the registry. A provided
    implementation named with ``label`` (``"com_pos.kernel"``) gives ``"com_pos"`` as well.

    Parameters
    ----------
    module : module
        A role module or a single-module unit.

    Returns
    -------
    str
    """
    parts = module.__name__.split('.')
    if len(parts) > 1 and parts[-1] in ROLES:
        parts = parts[:-1]
    return parts[-1].lstrip('_')


def _attribute(name, role, attribute):
    module = locate(name, role)
    try:
        return getattr(module, attribute)
    except AttributeError:
        raise MissingOperator(f'{name}: the {role} role defines no {attribute!r}', name=name, role=role) from None


# -- calling --------------------------------------------------------------------------------------

def _internal(device):
    """Map a public device name to ``'reference'``, ``'sim'`` or ``'trn'``.

    Anything else raises :class:`~neuron_sim.errors.DeviceError` (also a ValueError).
    """
    from neuron_sim.errors import DeviceError
    from neuron_sim.runtime import device_names

    device = device_names.canonical(device)
    if device not in DEVICES:
        raise DeviceError(f'device must be {device_names.EXPECTED}, not {device!r}')
    return device


def reference(name, function=None):
    """Return the NumPy reference of ``name``: its default entry, or the function asked for.

    The default entry is the declared ``reference_entry``, else ``run``, else the function named
    like the unit, else the only name of the reference role. Imports the reference role only.

    Parameters
    ----------
    name : str
        The operator, with or without its topic; leading underscores of the unit name are ignored.
    function : str, optional
        A function of the reference role; default the default entry.

    Returns
    -------
    callable
        The NumPy reference function.

    Raises
    ------
    MissingOperator
        Unknown operator, or no such function in its reference role.
    DeviceUnavailable
        The operator has no default NumPy reference; the message says why.
    """
    operator = get(name)
    if function is None:
        function = operator.default_reference
    if function is None:
        if not operator.has_role('reference'):
            why = 'the unit has no reference role'
            if operator.has_role('kernel'):
                why += '; its kernel is checked against the references of other units'
        elif not operator.reference:
            why = 'the reference role defines no public function'
        else:
            why = f'the reference role defines {operator.reference}; pick one with ops.reference(name, function)'
        raise DeviceUnavailable(f'{operator.name}: no default NumPy reference ({why})')
    return _attribute(operator.name, 'reference', function)


def build(name, /, *args, **kwargs):
    """Build the kernel of ``name``: the unit's own ``build(*args, **kwargs)``, called as it is.

    The arguments are those of the unit's ``build``: a model, sizes or a topology. The result is
    what that function returns, in most units a ``neuron_sim.runtime.conv.Kernel``, in some a
    schedule, a local plan or a resident plan. Builders keep their own caches; the registry adds
    no cache. Needs the NKI toolchain.

    Parameters
    ----------
    name : str
        The operator, with or without its topic; leading underscores of the unit name are ignored.
    *args, **kwargs
        The arguments of the unit's ``build``.

    Returns
    -------
    object
        What the unit's ``build`` returns.

    Raises
    ------
    DeviceUnavailable
        The unit's kernel role has no ``build``.
    ToolchainMissing
        The NKI toolchain is not installed.
    """
    operator = get(name)
    if operator.has_role('kernel') and 'build' not in operator.kernel:
        raise DeviceUnavailable(_how_to_use(operator))
    return _attribute(operator.name, 'kernel', 'build')(*args, **kwargs)


def _how_to_use(operator):
    """Say what to do with an operator that has no call of the kind that was asked for."""
    name, kind = operator.name, operator.invocation
    if kind == 'ports':
        return (f'{name}: this kernel has no array-level entry. Build it with ops.build({name!r}, ...) and '
                'launch it port by port with ops.launch(kernel, device=..., **ports).')
    if kind == 'emitter':
        return (f'{name}: this unit only defines emit(cx, ...). It is a building block that other kernels '
                f'emit inside their build and cannot be called alone; get it with ops.locate({name!r}, "kernel").')
    if kind == 'host':
        return (f'{name}: this unit is not called through ops.run. It has the roles {operator.present_roles}; '
                f'get a role module with ops.locate({name!r}, role) and use the functions it defines.')
    if kind == 'reference':
        return f'{name}: this unit has no kernel to call. Call it with device="cpu" (the NumPy reference).'
    if kind == 'resident':
        return (f'{name}: a resident composition keeps its tensors on the device and has no simulator form. '
                f'Call ops.run({name!r}, model, data, device="trainium") with the batch of a Sim on the device.')
    return f'{name}: pattern {kind!r} cannot be called this way; devices: {operator.devices}'


def _empty(result):
    """True when ``result`` holds arrays and every one of them has no element.

    An entry function returns such a result without launching when its batch is empty (no environment,
    or no element per environment). Arrays inside a dict, a tuple, a list, a plain namespace or a batched
    state (:class:`neuron_sim.types.Data`, whose array fields are walked and whose ``nenv`` and ``dtype``
    are skipped) count; anything else (a scalar, None, another object) is not empty. A batched state with
    no array field is empty when its ``nenv`` is 0.
    """
    from neuron_sim.types import Data

    sizes = []

    def visit(value):
        if isinstance(value, Data):
            arrays = [getattr(value, field.name) for field in fields(value) if field.name not in ('nenv', 'dtype')]
            if not arrays:
                sizes.append(value.nenv)
            for item in arrays:
                if not visit(item):
                    return False
        elif hasattr(value, 'shape') and hasattr(value, 'size') and hasattr(value, 'dtype'):
            sizes.append(value.size)
        elif isinstance(value, dict):
            for item in value.values():
                if not visit(item):
                    return False
        elif isinstance(value, (tuple, _builtins.list)):
            for item in value:
                if not visit(item):
                    return False
        elif isinstance(value, _Namespace):
            for item in vars(value).values():
                if not visit(item):
                    return False
        else:
            return False
        return True

    return visit(result) and bool(sizes) and not any(sizes)


def _scoped(call, device, name):
    """Wrap an array-level kernel call so that the kernels it launches run on ``device``.

    On ``'trn'`` a call that launched nothing is refused, so that a simulator result is never returned as
    a device result. A call whose result holds only arrays with no element (an empty batch, see
    :func:`_empty`) needed no launch and returns the same empty result on every device.
    """
    @wraps(call)
    def run_on_device(*args, **kwargs):
        from neuron_sim.runtime import executor

        with executor.using(device) as scope:
            result = call(*args, **kwargs)
        if device == 'trn' and not scope.launches and not _empty(result):
            raise DeviceUnavailable(
                f'{name}: device="trainium" was asked for but no kernel launch reached the device. Either '
                'Kernel.simulate_batch does not delegate to runtime.executor.launch, or this kernel calls the '
                'simulator itself. The result is discarded: it did not come from the device.')
        return result

    return run_on_device


def _call(operator, device, function=None):
    """Return the callable behind ``ops.run`` for this operator on ``'reference'``, ``'sim'`` or ``'trn'``.

    ``function`` names a specific function of the reference role (on ``'reference'``) or of the kernel
    role (on a device) and bypasses the pattern.
    """
    from neuron_sim.ops import adapters

    name, kind = operator.name, operator.invocation
    if function is None and kind in ('segment', 'schedule'):
        return adapters.segment(name, device)
    if device == 'reference':
        return reference(name, function)
    if function is not None:
        return _scoped(_attribute(name, 'kernel', function), device, name)
    if kind == 'entry' and operator.device_entry is not None:
        return _scoped(_attribute(name, 'kernel', operator.device_entry), device, name)
    if kind == 'prepared' and operator.prepare is not None:
        prepare = _attribute(name, 'kernel', operator.prepare)
        builder = _attribute(name, 'kernel', 'build')
        return _scoped(adapters.prepared(prepare, builder, operator.build_arguments), device, name)
    if kind == 'resident' and device == 'trn':
        return adapters.resident(_attribute(name, 'kernel', 'build'), name)
    raise DeviceUnavailable(_how_to_use(operator))


def device_entry(name, device='sim', function=None):
    """Return ``f(*args, **kwargs)`` that runs the kernel of ``name`` in the simulator or on the chip.

    The callable takes the native arguments of the kernel role. What it does depends on the
    operator's invocation pattern (``neuron_sim.ops.adapters`` gives every call sequence):

    ``entry``     calls the declared ``device_entry`` (or ``function``) as it is.
    ``prepared``  ``prepare``, then ``build``, then ``Kernel.simulate``; returns ``{output: array}``.
    ``segment``   ``f(model, data)`` through the launcher, as inside a simulation step.
    ``schedule``  as ``segment``; the launcher runs the scheduled stages in order.
    ``resident``  ``f(model, data, ...)`` on a device batch; ``device`` must be ``"trainium"``.
    ``ports``, ``emitter``, units without a kernel role: raises :class:`DeviceUnavailable`, and the
    message says what to use instead.

    For ``entry`` and ``prepared`` on ``"trainium"`` the kernel is launched through
    ``neuron_sim.runtime.executor``, a path that is not verified on Trainium. If no launch
    reaches the device the call raises :class:`DeviceUnavailable` instead of returning a result
    that came from the simulator. An empty batch (no environment, or no element per environment)
    needs no launch: its empty result is returned on every device alike.

    Parameters
    ----------
    name : str
        The operator, with or without its topic; leading underscores of the unit name are ignored.
    device : str, optional
        ``"simulator"`` (``"sim"``, the default) or ``"trainium"`` (``"trn"``).
    function : str, optional
        For ``entry``: another function of the kernel role than the declared ``device_entry``.

    Returns
    -------
    callable
        Runs the kernel with the native arguments of the kernel role.

    Raises
    ------
    ValueError
        ``device`` names the cpu device; ``ops.reference(name)`` returns the NumPy reference.
    DeviceError
        ``device`` is not a device name (``ns.errors.DeviceError``, also a ValueError).
    MissingOperator
        Unknown operator.
    """
    device = _internal(device)
    if device == 'reference':
        raise ValueError('device_entry returns kernel code; ops.reference(name) returns the NumPy reference')
    return _call(get(name), device, function)


def entry(name, reference=None, kernel=None):
    """Return ``f(*args, device='reference', **kwargs)`` for a named pair of entry functions.

    Use it for the further entry points an operator lists in ``entries``.

    Parameters
    ----------
    name : str
        The operator, with or without its topic.
    reference : str, optional
        Name of the NumPy reference function of the entry; None when the entry has none.
    kernel : str, optional
        Name of the kernel function of the entry; None when the entry has none.

    Returns
    -------
    callable
        ``f(*args, device='reference', **kwargs)``: the reference on ``device='cpu'`` (the default), the
        kernel function on ``'simulator'`` or ``'trainium'``. Calling it raises :class:`DeviceUnavailable`
        when the entry has no function for that device.

    Raises
    ------
    MissingOperator
        Unknown operator, or ``(reference, kernel)`` is not one of its declared entries.
    """
    operator = get(name)
    pairs = [(operator.default_reference, operator.device_entry), *(item[:2] for item in operator.entries)]
    if (reference, kernel) not in pairs:
        raise MissingOperator(f'{operator.name}: no declared entry ({reference!r}, {kernel!r}); declared: {pairs}',
                              name=operator.name)

    def call(*args, device='reference', **kwargs):
        device = _internal(device)
        function = reference if device == 'reference' else kernel
        if function is None:
            side = 'NumPy reference' if device == 'reference' else 'kernel function'
            raise DeviceUnavailable(f'{operator.name}: the entry ({reference!r}, {kernel!r}) has no {side}')
        return _call(operator, device, function)(*args, **kwargs)

    call.__name__ = reference or kernel or operator.name
    return call


def run(name, /, *args, device='reference', **kwargs):
    """Call the default entry of ``name`` on ``device`` and return what it returns.

    ``device`` is ``"cpu"`` (also ``"reference"``, the default), ``"simulator"`` (``"sim"``) or
    ``"trainium"`` (``"trn"``). The other arguments are the native arguments of the entry on that
    device; the registry does not invent a common signature. By pattern:

    reference (any pattern but ``segment`` and ``schedule``): ``ops.reference(name)(*args, **kwargs)``.
    ``entry``, ``prepared``, ``resident`` on a device: see :func:`device_entry`.
    ``segment``, ``schedule`` on any device: ``launcher.run_segment(model, data, name, device=device)``.
    ``ports``, ``emitter``, host units on a device: raises :class:`DeviceUnavailable`.

    No device ever substitutes for another, and a call never changes an operator's status.

    Parameters
    ----------
    name : str
        The operator, with or without its topic; leading underscores of the unit name are ignored.
    *args
        Positional arguments of the entry on that device.
    device : str, optional
        ``"cpu"`` (also ``"reference"``, the default), ``"simulator"`` (``"sim"``) or ``"trainium"``
        (``"trn"``).
    **kwargs
        Keyword arguments of the entry on that device.

    Returns
    -------
    Any
        What the entry returns.

    Raises
    ------
    DeviceError
        ``device`` is not a device name (``ns.errors.DeviceError``, also a ValueError).
    MissingOperator
        Unknown operator, or the role that holds the entry is missing.
    DeviceUnavailable
        The operator cannot be called this way on ``device``; the message says what to use instead.
    ToolchainMissing
        A device call needs the NKI toolchain and it is not installed.
    """
    return _call(get(name), _internal(device))(*args, **kwargs)


def signature(name, device='reference'):
    """Return the ``inspect.Signature`` of the default entry of ``name`` on ``device``.

    Imports the role that holds the entry, so a device signature needs the NKI toolchain.

    Parameters
    ----------
    name : str
        The operator, with or without its topic; leading underscores of the unit name are ignored.
    device : str, optional
        ``"cpu"`` (also ``"reference"``, the default), ``"simulator"`` (``"sim"``) or ``"trainium"``
        (``"trn"``).

    Returns
    -------
    inspect.Signature
        The native arguments of the entry on that device.

    Raises
    ------
    DeviceError
        ``device`` is not a device name (``ns.errors.DeviceError``, also a ValueError).
    MissingOperator
        Unknown operator, or the role that holds the entry is missing.
    ToolchainMissing
        A device signature needs the NKI toolchain and it is not installed.
    """
    return inspect.signature(_call(get(name), _internal(device)))


def launch(kernel, /, *, device='sim', **ports):
    """Run a built kernel on one array per input port and return ``{output port: array}``.

    ``kernel`` is what :func:`build` returned. Each input is ``(nenv, ...)`` and must reshape to
    the port's physical tile; each output comes back as ``(nenv, rows, width)`` in the kernel's
    physical dtype. A kernel that spans P > 1 partitions per environment (``kernel.partitions``,
    for example ``mpm_wide_step``) takes each input as ``(nenv, *tail)``, one environment's field,
    and gives each output back as ``(nenv, *tail)``: the tail of the input port of the same name, or
    the tile's row with a ``"wide"`` output keeping its padding elements
    (``neuron_sim.ops.adapters.launch_ports`` gives the details). This works for every object with
    ``batches`` and ``simulate_batch``, including kernels without an array-level entry.
    A port that is itself called ``device`` cannot be passed by keyword: use
    ``neuron_sim.ops.adapters.launch_ports(kernel, ports)`` inside ``runtime.executor.using``.

    On ``"trainium"`` this is the standalone device launch, which is not verified on Trainium;
    the call raises :class:`DeviceUnavailable` if no launch reached the device.

    Parameters
    ----------
    kernel : object
        What :func:`build` returned.
    device : str, optional
        ``"simulator"`` (``"sim"``, the default) or ``"trainium"`` (``"trn"``).
    **ports
        One array per input port, by port name.

    Returns
    -------
    dict of str to numpy.ndarray
        One array per output port.

    Raises
    ------
    ValueError
        ``device`` names the cpu device, which runs no kernel.
    DeviceError
        ``device`` is not a device name (``ns.errors.DeviceError``, also a ValueError).
    DeviceUnavailable
        On trainium, no launch reached the device.
    """
    from neuron_sim.ops import adapters

    device = _internal(device)
    if device == 'reference':
        raise ValueError('launch runs a kernel; the NumPy reference is ops.reference(name)')
    label = getattr(kernel, 'segment', type(kernel).__name__)
    return _scoped(adapters.launch_ports, device, label)(kernel, ports)


def of_sim(name, sim):
    """Run a ``segment`` operator on the current state of ``sim`` and return the resulting batch.

    The sim is left unchanged. The fields the operator writes are attributes of the returned
    batch; ``ops.get(name).outputs`` names them. Available where the state lives on the host
    (devices ``"cpu"`` and ``"simulator"``). On the device a stage advances the resident state in
    place, so a sim on ``"trainium"`` is refused: use ``sim.step()`` and ``sim.read()``.

    Parameters
    ----------
    name : str
        The operator, with or without its topic; leading underscores of the unit name are ignored.
    sim : Sim
        A simulation on the cpu or simulator device.

    Returns
    -------
    Data
        The batch after the stage; the fields the operator writes are its attributes.

    Raises
    ------
    DeviceUnavailable
        The operator is not a ``segment`` operator, or the Sim is on trainium.
    """
    operator = get(name)
    if operator.invocation != 'segment':
        raise DeviceUnavailable(f'{operator.name}: only operators that take the engine model and batch accept a Sim')
    if sim._device == 'trn':
        raise DeviceUnavailable(f'{operator.name}: the state of this Sim is on the device; '
                                'use sim.step() and sim.read()')
    return run(operator.name, sim._model, sim._data, device=sim._device)
