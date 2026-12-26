"""Topic attachments: the option-table row, the attachment record and the solver handle.

Each topic's ``Options.attach(sim)`` returns an :class:`Attachment`; ``Sim.attach`` joins them and
declares their extensions with one ``step_extension.compose`` call. The topic's ``Solver`` handle,
built on :class:`Solver`, reads, writes and resets the topic's state and hands out its operators.

Every topic solver module holds an ``OPERATORS`` table: one :class:`Stage` per public operator of
the topic, by mode:

step        runs inside the simulation step when the topic is attached; ``option`` and ``value`` name
            the ``Options`` field that selects it.
before      runs on every step, before the step, when the topic's ``Options(terms=...)`` names it.
after       runs on every step, after the step, when ``Options(terms=...)`` names it.
reset       runs after ``sim.reset`` for the reset environments, when ``Options(terms=...)`` names it.
query       computes a value from the current state: ``sim.query(name, **arguments)``.
tool        host work on the simulation: ``sim.tool(name, **arguments)``.
standalone  called by name through ``ns.ops`` only; ``reason`` says why.

The rows other than ``step`` and ``standalone`` say how the operator is called. ``reads`` maps a
parameter to its source and ``writes`` maps an output to its target; ``entry`` is a host function that
is called with those parameters instead of the operator's own entry. Sources:

``data.<field>``   a field of the simulation state (``sim.read``)
``state.<field>``  a field of the attached topic's state (``sim.solver(topic).read``)
``model.<name>``   an attribute of the model
``const.<name>``   a constant given with ``ops.Use(name, <name>=...)`` or as a keyword argument;
                   a constant left out keeps the operator's default (one without a default is
                   refused when the topic is attached), and ``sim.configure`` changes it between steps
``sim``            the simulation itself
``device``         the simulation's device name

Targets are ``data.<field>`` and ``state.<field>``. An output is the key of a returned mapping, the
position of a returned tuple (``"0"``, ``"1"``, ...) or ``""`` for a single returned value.
"""

import ast
import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import step_extension
from neuron_sim.runtime.plan import StepExtension, declarations
from neuron_sim.runtime.render_chain import RenderChain

__all__ = ['MODES', 'Attachment', 'Solver', 'Stage', 'check_state', 'check_terms', 'field', 'qualified', 'resolve',
           'write_state']

MODES = ('step', 'before', 'after', 'reset', 'query', 'tool', 'standalone')
TERMS = ('before', 'after', 'reset')


@dataclass(frozen=True)
class Stage:
    """One row of a topic's option table: where an operator runs when the topic is attached."""

    mode: str
    option: str | None = None
    value: object = None
    reads: Mapping[str, str] = field(default_factory=dict)
    writes: Mapping[str, str] = field(default_factory=dict)
    constants: tuple[str, ...] = ()
    entry: Callable | None = None
    reason: str = ''

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'stage mode {self.mode!r}; expected one of {", ".join(MODES)}')
        if self.mode != 'step' and (self.option is not None or self.value is not None):
            raise ValueError(f'a {self.mode} stage is not selected by an option field')
        if self.mode in ('step', 'standalone') and (self.reads or self.writes or self.constants):
            raise ValueError(f'a {self.mode} stage has no host port map')
        if self.mode == 'standalone' and not self.reason:
            raise ValueError('a standalone stage states its reason')
        for source in self.reads.values():
            if not (source in ('sim', 'device') or source.startswith(('data.', 'state.', 'model.', 'const.'))):
                raise ValueError(f'unknown source {source!r}')
        for target in self.writes.values():
            if not target.startswith(('data.', 'state.')):
                raise ValueError(f'unknown target {target!r}')
        if self.entry is not None and not callable(self.entry):
            raise ValueError('entry is a host function')


@dataclass(frozen=True)
class Attachment:
    """What one topic contributes to ``Sim.attach``.

    solver      the topic's handle, returned later by ``sim.solver(topic)``.
    extensions  the ``StepExtension`` and ``RenderChain`` items the topic declares.
    initial     initial arrays for the declared fields, by field name, or ``(model, data) -> mapping``
                called with the prepared model when the arrays depend on it.
    prepare     ``Model -> Model`` edit applied before the extensions are declared. It receives the
                model the topics before it prepared and may declare items itself (appended with
                ``step_extension.with_extensions``); it never removes or replaces a declared item.
    compose     ``items -> tuple`` of further items of the topic, for items that depend on what other
                topics declare. ``items`` holds every item that advances before them: the model's own,
                those of the topics before this one, and this topic's prepare items and ``extensions``
                (before ``Sim.attach`` qualifies any field name). Its items follow ``extensions``. It
                runs before ``initial`` is read and before any topic's ``finish``. An item it returns
                that reads the body records of a centre-of-mass pass by the pass's port names reads
                them from the batch fields the pass stores them under once the names are qualified.
    finish      ``Sim -> None`` run after the extensions of every attached topic are declared and
                bound. It may read and write the batch and the model's caches; it never replaces
                ``sim._model`` (a later topic's finish relies on its caches).

    Several topics compose in one step (``Sim.attach``): their items advance in topic order and the
    step checks the whole sequence once. A field name that two topics declare is stored under a
    topic-qualified name (``<topic>_<name>``) for each of them; ``initial`` and the topic's handle
    keep using the names the topic declared (:func:`field`, :func:`qualified`).
    """

    solver: 'Solver'
    extensions: tuple = ()
    initial: Mapping | Callable = field(default_factory=dict)
    prepare: Callable | None = None
    finish: Callable | None = None
    compose: Callable | None = None


def _selection(topic, item):
    from neuron_sim.errors import InvalidTypeError, options_label

    if isinstance(item, ops.Use):
        if not isinstance(item.name, str):
            raise InvalidTypeError(f'{options_label(topic, "terms")}: an ops.Use names its operator with a string, '
                                   'not '
                                   f'{type(item.name).__name__} {item.name!r}')
        return item.name, item.options()
    if isinstance(item, str):
        return item, {}
    raise InvalidTypeError(f'{options_label(topic, "terms")}: an operator is a name or ops.Use, '
                           f'not {type(item).__name__}')


def check_terms(topic, terms, names=False):
    """Refuse ``Options(terms=...)`` of ``topic`` that is not a tuple of operator names or ``ops.Use`` values.

    Every topic runs this before it reads its terms: ``Sim.attach`` for each Options before the topic's own
    ``attach``, and the Options of a topic that reads its terms when it is made (cloth, constraint, coupling,
    render). ``terms`` given as one name or one ``ops.Use`` raises :class:`~neuron_sim.errors.OptionsError`
    (also a ValueError) with the comma that makes a tuple; so does anything else that is not a sequence, and a
    one-pass iterator (a generator, ``map``, ``iter``), which this check would use up before the topic reads
    the terms (write ``terms=tuple(...)``). An
    item that is not a name or an ``ops.Use``, or an ``ops.Use`` whose name is not a string, raises
    :class:`~neuron_sim.errors.InvalidTypeError` (also a TypeError). With ``names=True`` a name no operator
    has raises OptionsError too (:func:`resolve` refuses the rest). Returns the items as a tuple.
    """
    from neuron_sim.errors import OptionsError, options_label

    label = options_label(topic, 'terms')
    if isinstance(terms, (str, ops.Use)) or not hasattr(terms, '__iter__') or isinstance(terms, Mapping):
        hint = f'; write terms=({terms!r},) with the comma' if isinstance(terms, (str, ops.Use)) else ''
        raise OptionsError(f'{label}: terms is a tuple of operator names or ops.Use values, not '
                           f'{type(terms).__name__} {terms!r}{hint}')
    if isinstance(terms, Iterator):
        # read once here, it would be empty when the topic reads it again
        raise OptionsError(f'{label}: terms is a tuple of operator names or ops.Use values, not the one-pass '
                           f'{type(terms).__name__} {terms!r}; write terms=tuple(...)')
    items = tuple(terms)
    selected = [_selection(topic, item)[0] for item in items]
    if names:
        for name in selected:
            try:
                ops.get(name)
            except ops.MissingOperator as error:
                raise OptionsError(f'{label}: {error}') from None
    return items


def _glue_module(glue, option, value):
    """The glue module ``glue`` (a topic's ``Solver.OPTION_GLUE``) gives for ``Options(<option>=<value>)``, or None."""
    glues = glue.get(option) if isinstance(glue, Mapping) and isinstance(value, str) else None
    return glues.get(value) if isinstance(glues, Mapping) else None


def _option_fields(glue, option, value):
    """``, <field>=...`` for each other ``Options`` field the selected glue module needs (its ``OPTIONS``)."""
    fields = getattr(_glue_module(glue, option, value), 'OPTIONS', ()) or ()
    return ''.join(f', {name}=...' for name in fields if isinstance(name, str))


def _is_source(value):
    """True when ``value`` is a string that holds a Python call or an ``or`` of values."""
    if not isinstance(value, str):
        return False
    try:
        body = ast.parse(value, mode='eval').body
    except SyntaxError:
        return False
    return isinstance(body, (ast.Call, ast.BoolOp))


def _by_name(operator):
    """The call that reaches a standalone operator by name, chosen by its invocation pattern (the rule of the
    operator catalogue, ``tools/build_docs_catalogue.by_name``).

    Host units are host code (``ns.ops.locate(name, "host")`` and the functions it holds, else ``"static"`` and
    its tables); ``ports`` units are built and launched port by port (``ns.ops.run`` only on cpu, and only when
    they have a default reference); ``resident`` units run on trainium with a model and its data; emitters
    without a default reference are emitted inside other kernels; ``entry`` and ``prepared`` units without a
    default reference run through ``ns.ops.run(name, ..., device="simulator")`` (``ns.ops.run`` defaults to the
    cpu reference). Every other unit is called through ``ns.ops.run``.
    """
    name, kind = operator.name, operator.invocation
    if kind == 'host':
        if operator.host:
            return (f'it is host code: ns.ops.locate({name!r}, "host") holds '
                    + ', '.join(operator.host))
        if operator.static:
            return (f'it is host code: ns.ops.locate({name!r}, "static") holds '
                    + ', '.join(operator.static))
        return f'it is host code: ns.ops.locate({name!r}, role) gives its role modules'
    if kind == 'ports':
        launch = f'k = ns.ops.build({name!r}, ...) then ns.ops.launch(k, device=..., **ports)'
        if operator.default_reference is None:
            return f'it has no cpu reference; on simulator or trainium, {launch}'
        return f'call it by name through ns.ops.run({name!r}, ...) on cpu; on simulator or trainium, {launch}'
    if kind == 'resident':
        return f'call it by name through ns.ops.run({name!r}, model, data, ..., device="trainium")'
    if kind == 'emitter' and operator.default_reference is None:
        return f'its kernel is emitted inside other kernels: ns.ops.locate({name!r}, "kernel")'
    if kind in ('entry', 'prepared') and operator.default_reference is None:
        return f'it has no cpu reference; call it by name through ns.ops.run({name!r}, ..., device="simulator")'
    return f'call it by name through ns.ops.run({name!r}, ...)'


def _option_value(glue, option, value):
    """How ``Options(<option>=...)`` selects ``value``: ``ns.ops.Use(<value>, c=..., ...)`` when ``glue`` (the
    topic's ``Solver.OPTION_GLUE``) maps that option to ``{name: glue module}`` and the glue declares constants
    (its ``CONSTANTS``, the constants its ``INITIAL`` names and the optional ones its ``EXAMPLE`` names, which
    a call must give to attach), else the value itself. A sequence option whose
    value is one name gives ``(ns.ops.Use(<name>, c=..., ...),)``. A string that holds a call or an ``or`` of
    values (``"Plan(mode='batch')"``, ``"'pgs' or 'tgs'"``) is printed as that source, as the operator
    catalogue prints it."""
    if _is_source(value):
        return value
    if isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], str):
        text = _option_value(glue, option, value[0])
        return repr(value) if text == repr(value[0]) else f'({text},)'
    module = _glue_module(glue, option, value)
    constants = tuple(getattr(module, 'CONSTANTS', ()) or ())
    if not constants or not all(isinstance(name, str) for name in constants):
        return repr(value)
    initial = getattr(module, 'INITIAL', None)
    if isinstance(initial, Mapping):
        constants = tuple(dict.fromkeys((*constants, *initial.values())))
    example = getattr(module, 'EXAMPLE', ()) or ()
    constants = tuple(dict.fromkeys((*constants, *(name for name in example if isinstance(name, str)))))
    return f'ns.ops.Use({value!r}, ' + ', '.join(f'{name}=...' for name in constants) + ')'


def resolve(topic, table, operators, glue=MappingProxyType({}), fields=MappingProxyType({})):
    """Check operator names (or :class:`ops.Use` values) against a topic's option table.

    Returns ``(name, stage, constants)`` for each entry, in the order given; a constant without a default
    (in the row's entry or the operator's reference) that is not given is refused. Only ``before``,
    ``after`` and ``reset`` rows are selected this way. A ``query`` or ``tool`` row is refused with
    the call that runs it. A ``step`` row is refused with
    the ``Options`` field that switches it on (as ``ns.ops.Use`` with its constants when ``glue``, the topic's
    ``Solver.OPTION_GLUE``, says the option takes one, then the other ``Options`` fields that glue module lists
    in ``OPTIONS``, then the other fields ``fields``, the topic's ``Solver.STEP_FIELDS``, lists for the row (an
    entry that holds ``=``, such as ``"method='pgs'"``, as it is, a bare field name as ``<field>=...``), then
    the row's reason when it has one; a ``step`` row with no option by its reason when it has one), a
    ``standalone`` row with its
    reason and the call that reaches it by name (by the operator's invocation pattern), a name outside the
    table with the topic the operator belongs to. Every refusal of a name, a row or a constant is an
    :class:`~neuron_sim.errors.OptionsError` (also a ValueError), as is ``operators`` given as one name or one
    ``ops.Use`` instead of a tuple of them. An item that is neither a name nor an ``ops.Use``, or an ``ops.Use``
    whose name is not a string, is an :class:`~neuron_sim.errors.InvalidTypeError` (also a TypeError); every
    item's type is checked before any name (:func:`check_terms`).
    """
    from neuron_sim.errors import OptionsError, options_label

    operators = check_terms(topic, operators)
    label = options_label(topic, 'terms')
    resolved = []
    for item in operators:
        name, constants = _selection(topic, item)
        try:
            operator = ops.get(name)
        except ops.MissingOperator as error:
            raise OptionsError(f'{label}: {error}') from None
        name = operator.name
        if name not in table:
            if operator.topic != topic:
                raise OptionsError(f'{label}: {name!r} is an operator of topic {operator.topic!r}')
            raise OptionsError(f'{label}: {name!r} is a building block of the topic, not selectable')
        stage = table[name]
        if stage.mode == 'step':
            if stage.option is None:
                if stage.reason:
                    raise OptionsError(f'{label}: {name!r} runs inside the step; {stage.reason}')
                raise OptionsError(f'{label}: {name!r} runs inside every {topic} step; '
                                   'nothing selects it')
            if stage.option == 'links' and isinstance(stage.value, tuple):
                link = ', '.join(map(repr, stage.value))
                raise OptionsError(f'{label}: {name!r} runs inside the step of the {"-".join(stage.value)} '
                                   f'link; select it with Options(ns.coupling.Link({link}, ...))')
            setting = '=...' if stage.value is None else (f'={_option_value(glue, stage.option, stage.value)}'
                                                         f'{_option_fields(glue, stage.option, stage.value)}')
            for other in fields.get(name, ()):
                if not isinstance(other, str):
                    continue
                field = other.partition('=')[0]
                if field != stage.option and f', {field}=' not in setting:
                    setting += f', {other}' if '=' in other else f', {other}=...'
            reason = f'; {" ".join(stage.reason.split())}' if stage.reason else ''
            raise OptionsError(f'{label}: {name!r} runs inside the step; '
                               f'select it with Options({stage.option}{setting}){reason}')
        if stage.mode in ('query', 'tool'):
            raise OptionsError(f'{label}: {name!r} is a {stage.mode}; call sim.{stage.mode}({name!r}, ...)')
        if stage.mode == 'standalone':
            raise OptionsError(f'{label}: {name!r} is not composed into a step ({stage.reason}); '
                               f'{_by_name(operator)}')
        unknown = sorted(set(constants) - set(stage.constants))
        if unknown:
            raise OptionsError(f'{label}: {name!r} takes the constants {", ".join(stage.constants) or "none"}; '
                               f'unknown: {", ".join(unknown)}')
        given = set(constants) | ({'env_ids'} if stage.mode == 'reset' else set())
        missing = [constant for constant in _required(name, stage) if constant not in given]
        if missing:
            raise OptionsError(f'{label}: {name!r} constants: missing {missing} (they have no default; '
                               f'give them with ops.Use({name!r}, {", ".join(f"{c}=..." for c in missing)}))')
        resolved.append((name, stage, constants))
    return tuple(resolved)


def _signature(function):
    try:
        return inspect.signature(function).parameters
    except (ValueError, TypeError, ImportError, LookupError, NotImplementedError):
        return None


def _required(name, stage):
    """The constants of a row that have no default where they arrive, so a step cannot run without them.

    A constant read as ``const.<c>`` arrives as that parameter of the entry, any other one as the keyword
    ``<c>``. An entry that takes ``**constants`` passes them on to the operator under the same names, so
    the operator's reference signature decides; a signature that cannot be read requires nothing.
    """
    targets = {source[len('const.'):]: parameter for parameter, source in stage.reads.items()
               if source.startswith('const.')}
    entry = _signature(stage.entry) if stage.entry is not None else None
    forwarded = stage.entry is None or (entry is not None and any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in entry.values()))
    operator = None
    if forwarded:
        try:
            operator = _signature(ops.reference(name))
        except (ImportError, LookupError, NotImplementedError):
            operator = None
    required = []
    for constant in stage.constants:
        parameter = targets.get(constant, constant)
        for parameters in (entry, operator):
            if parameters is not None and parameter in parameters:
                found = parameters[parameter]
                if found.default is inspect.Parameter.empty and found.kind in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                    required.append(constant)
                break
    return required


# Rules of term constants for :func:`constant`: ``(description, test)``; the test gives True where an entry passes.
# A test that only compares (``NONNEGATIVE``) lets a NaN through, as the operators that only compare do.
FINITE = ('finite values', np.isfinite)
FINITE_NONNEGATIVE = ('finite values >= 0', lambda value: np.isfinite(value) & (value >= 0))
FINITE_POSITIVE = ('finite values > 0', lambda value: np.isfinite(value) & (value > 0))
NONNEGATIVE = ('values >= 0', lambda value: ~(value < 0))
UNIT_INTERVAL = ('values in [0, 1]', lambda value: (value >= 0) & (value <= 1))


def _given(value, array):
    """A short description of a given constant for an error message: its shape and dtype, or the value."""
    if array is not None and array.ndim:
        return f'shape {array.shape} ({array.dtype})'
    text = repr(value)
    return text if len(text) <= 60 else f'{text[:57]}...'


def constant(topic, term, name, value, rule=None, *, shape=None, integer=False, ndim=None, width=None,
             where=None, env=False, field='terms'):
    """Check one term constant and return it as an array; the topics call it when the term is attached.

    The operators check their constants only when the term first runs, and their messages name neither the term
    nor the constant. The topics' ``Solver.CONSTANT_CHECKS`` call this for the rules the operator already
    states, so the same value is refused when the topic is attached and when ``Sim.configure`` changes it.

    Parameters
    ----------
    topic, term, name : str
        The topic, the term (operator name) and the constant, for the message.
    value : array_like
        The constant as given.
    rule : tuple, optional
        ``(description, test)``, such as :data:`FINITE_NONNEGATIVE`; None checks the type and shape only.
    shape : tuple of int, optional
        The shape the value must broadcast to; the returned array has it. None keeps the value's shape.
    integer : bool
        An integer array (int or uint dtype) instead of a real one (returned as float64).
    ndim : int or tuple of int, optional
        The number of axes the value must have (or the allowed numbers); ``width`` the length of its last axis.
    where : array_like of bool, optional
        The entries the rule applies to, broadcast with the value; the operator masks the others. When it does
        not broadcast with the value the rule is left to the operator, which refuses the shape.
    env : bool
        Axis 0 of ``shape`` is the environment: a bad entry of a value given per environment names its row.
    field : str
        The ``Options`` field the constant was given in, for the message; ``'terms'`` (an ``ops.Use`` constant)
        by default.

    Raises
    ------
    OptionsError
        ``<topic> Options.<field>: <term> <name>: expected <what>, got <what was given>``.
    """
    from neuron_sim.errors import OptionsError, options_label

    label = f'{options_label(topic, field)}: {term} {name}'
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        raise OptionsError(f'{label}: expected an array, got {_given(value, None)}') from None
    if integer:
        if array.dtype.kind not in 'iu':
            raise OptionsError(f'{label}: expected integers, got {_given(value, array)}')
    else:
        if array.dtype.kind in 'OSUV':        # None would become NaN, a string a number
            raise OptionsError(f'{label}: expected real numbers, got {_given(value, array)}')
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            raise OptionsError(f'{label}: expected real numbers, got {_given(value, array)}') from None
    allowed = (ndim,) if isinstance(ndim, int) else ndim
    if (allowed is not None and array.ndim not in allowed) or (
            width is not None and (not array.ndim or array.shape[-1] != width)):
        axes = ' or '.join(map(str, allowed)) if allowed is not None else 'one or more'
        columns = f' and {width} entries on the last axis' if width is not None else ''
        raise OptionsError(f'{label}: expected {"integers" if integer else "real numbers"} with {axes} axes'
                           f'{columns}, got shape {array.shape}')
    result = array
    if shape is not None:
        shape = tuple(int(size) for size in shape)
        try:
            result = np.broadcast_to(array, shape)
        except ValueError:
            raise OptionsError(f'{label}: expected a value broadcastable to {shape}, got shape {array.shape}') \
                from None
    if rule is None:
        return result
    tested = result
    if where is not None:
        try:
            tested, mask = np.broadcast_arrays(result, np.asarray(where, dtype=bool))
        except ValueError:
            return result
        bad = ~np.asarray(rule[1](tested), dtype=bool) & mask
    else:
        bad = ~np.asarray(rule[1](tested), dtype=bool)
    if not bad.any():
        return result
    index = tuple(int(i) for i in np.argwhere(bad)[0])
    found = tested[index].item() if index else tested.item()
    if not index or not array.ndim:
        raise OptionsError(f'{label}: expected {rule[0]}, got {found!r}')
    if env and shape is not None and array.ndim == len(shape) and array.shape[0] == shape[0]:
        place = f'row {index[0]}' + (f' entry {index[1:]}' if len(index) > 1 else '')
    else:
        own = index[len(index) - array.ndim:]
        place = f'entry {tuple(i if size > 1 else 0 for i, size in zip(own, array.shape, strict=True))}'
    raise OptionsError(f'{label}: expected {rule[0]}; {place} is {found!r}')


def count(topic, term, name, value, minimum=0, field='terms'):
    """Check an integer count constant (an iteration count): a Python or NumPy integer, not a bool, at least
    ``minimum``. Raises OptionsError ``<topic> Options.<field>: <term> <name>: ...`` naming the term and the
    constant."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        from neuron_sim.errors import OptionsError, options_label

        raise OptionsError(f'{options_label(topic, field)}: {term} {name}: expected an integer >= {minimum}, '
                           f'got {_given(value, None)}')
    return int(value)


def checks(topic, table):
    """``{term: check(sim, options, constants)}`` from ``{term: {constant: (rule, keywords)}}``: each given constant
    is checked with :func:`constant` (a count with :func:`count` when ``rule`` is ``'count'``); constants left out
    keep the operator's default and are not checked. A ``where`` keyword given as a string names the boolean
    constant that masks the rule (all entries when that constant is left out)."""
    def check_of(term, rules):
        def check(sim, options, constants):
            for name, (rule, keywords) in rules.items():
                if name not in constants:
                    continue
                if rule == 'count':
                    count(topic, term, name, constants[name], **keywords)
                    continue
                if isinstance(keywords.get('where'), str):
                    keywords = {**keywords, 'where': constants.get(keywords['where'], True)}
                constant(topic, term, name, constants[name], rule, **keywords)
        return check

    return MappingProxyType({term: check_of(term, rules) for term, rules in table.items()})


class Solver:
    """Handle of an attached topic: its state by name and its operators.

    A topic subclass sets ``topic``, ``OPERATORS`` (and ``OPTION_GLUE``, ``STEP_FIELDS``, ``TERM_SEEDS``,
    ``TERM_IDENTITY``, ``CONSTANT_CHECKS`` and ``IDENTITY`` when it has them) and ``fields`` and
    overrides the verbs its topic has a function for. A verb without one raises ``NotImplementedError``.
    A topic that keeps per-row values on the host overrides :meth:`cloned` too.
    The verbs take the names the topic declared; they reach the batch through :func:`field`, :func:`qualified` and
    ``step_extension.read_state(sim, topic)``, which follow the qualified names of ``Sim.attach``.
    """

    topic: str = ''
    OPERATORS: Mapping[str, Stage] = MappingProxyType({})
    # {option: {name: glue module}} of step options that select glue by name; a glue with CONSTANTS is
    # selected with ns.ops.Use(name, **constants).
    OPTION_GLUE: Mapping[str, Mapping] = MappingProxyType({})
    # {step row: the other Options fields its option needs besides itself}; the refusal of a step row named in
    # terms prints them after the selecting field: an entry with '=' ("method='pgs'") as it is, a name as name=....
    STEP_FIELDS: Mapping[str, tuple] = MappingProxyType({})
    # {term: {constant: term field}} of term constants that only give a term field its starting value at attach;
    # Sim.configure refuses them and names the field to write with sim.solver(topic).write instead.
    TERM_SEEDS: Mapping[str, Mapping[str, str]] = MappingProxyType({})
    # {term: {constant: term fields}} of term constants that name the items whose history the term carries (ids,
    # endpoints); the carried history is matched to them, so they cannot change after attach. Sim.configure
    # refuses them and names the fields to write with sim.solver(topic).write to clear that history.
    TERM_IDENTITY: Mapping[str, Mapping[str, str]] = MappingProxyType({})
    # {term: check(sim, options, constants)} of the checks of a term's constants that the term's operator would
    # otherwise make only when the term first runs (shape, finiteness, range); check_constants runs them when the
    # topic is attached and when Sim.configure changes the constants. Built with checks() or written out.
    CONSTANT_CHECKS: Mapping[str, Callable] = MappingProxyType({})
    # Declared state fields that name the environment of a row; clone and restore keep the destination row's
    # own value (checkpoint_step_extension.identity_fields).
    IDENTITY: tuple[str, ...] = ()
    fields: Mapping[str, tuple] = MappingProxyType({})

    def __init__(self, sim, options):
        self._sim = sim
        self.options = options

    def check_constants(self, name, constants):
        """Check the constants of the term ``name`` with its ``CONSTANT_CHECKS`` entry, if it has one.

        ``Sim.attach`` calls it for every selected term once the names and constants are resolved, before any
        topic changes the simulation; ``Sim.configure`` calls it with the merged constants before it stores
        them.

        Raises
        ------
        OptionsError
            A constant breaks a rule of the term's operator; the message names the topic, the term, the
            constant and, for a value given per environment, the row.
        """
        check = self.CONSTANT_CHECKS.get(name)
        if check is not None:
            check(self._sim, self.options, constants)

    def _missing(self, verb):
        return NotImplementedError(f'{self.topic} solver: {verb} is not available for this topic')

    def read(self, *fields, env_ids=None):
        raise self._missing('read')

    def write(self, env_ids=None, **fields):
        raise self._missing('write')

    def reset(self, env_ids=None):
        raise self._missing('reset')

    def cloned(self, src, dst, previous):
        """Take in a ``Sim.clone``: rows ``dst`` of the batch became copies of rows ``src``.

        ``Sim.clone`` calls this on the handle of every attached topic after it copied the batch rows. A topic
        that keeps per-row values on the host, outside the batch (controls, a last snapshot, a target grid),
        copies those rows here, so a destination row goes on with its source's values. Rows copied onto
        themselves are left out, so ``src`` and ``dst`` share no row. The default keeps no such values and does
        nothing.

        Parameters
        ----------
        src, dst : ndarray of intp
            ``(n,)`` source and destination rows; the entries of ``dst`` are distinct.
        previous : object
            The batch before the copy: on the host the Data the copy replaced, on trainium the same resident
            batch, changed in place.
        """

    def operator(self, name):
        """Return the registry entry of one operator of this topic."""
        operator = ops.get(name)
        if operator.name not in self.OPERATORS:
            raise ValueError(f'{operator.name!r} is not an operator of the {self.topic} solver')
        return operator


def field(sim, topic, name):
    """The batch field that holds field ``name`` of ``topic``: ``name`` itself, or ``<topic>_<name>`` when
    ``Sim.attach`` qualified it because another attached topic declares the same name."""
    return step_extension.qualified_names(sim, topic).get(name, name)


def qualified(sim, topic, fields):
    """``fields`` (a mapping by the names ``topic`` declared) keyed by their batch fields (:func:`field`)."""
    names = step_extension.qualified_names(sim, topic)
    return {names.get(name, name): value for name, value in fields.items()}


def check_state(sim, **fields):
    """Refuse what :func:`write_state` refuses, storing nothing.

    A topic write that stores several groups of fields checks every group first, so a refused call changes
    nothing. The rules are those of :func:`write_state`: a name is the state of a declared step extension or an
    input of a declared render chain, and each array has the field's shape ``(nenv, ...)`` and dtype (a
    ``uint64`` field is given as ``uint64`` on every device).

    Returns
    -------
    dict of str to FieldSpec
        The declaration of each field given, by name.

    Raises
    ------
    ValueError
        A name is not a declared field, or an array has the wrong shape or dtype; the message names it.
    """
    declared = {}
    for item in declarations(sim._model):
        if isinstance(item, StepExtension):
            declared.update((spec.name, spec) for spec in item.state)
        elif isinstance(item, RenderChain):
            declared.update((spec.name, spec) for spec in item.inputs)
    unknown = sorted(set(fields) - set(declared))
    if unknown:
        raise ValueError(f'no declared field: {", ".join(unknown)}')
    for name, value in fields.items():
        if sim._adapter:
            tail, dtype = sim._data.fields[name]
            if declared[name].kind == 'uint64':
                tail, dtype = tail[:-1], np.dtype(np.uint64)
            shape = (sim._data.nenv, *tail)
        else:
            current = getattr(sim._data, name)
            shape, dtype = current.shape, current.dtype
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            raise ValueError(f'{name}: expected shape {shape} and dtype {dtype}')
    return {name: declared[name] for name in fields}


def write_state(sim, **fields):
    """Replace declared extension fields for subsequent steps, whole batch, all or nothing on the host.

    A field must be the state of a declared step extension or an input of a declared render chain.
    Each array has the field's shape ``(nenv, ...)`` and dtype and is copied (:func:`check_state`, which
    refuses before anything is stored). On device ``"trainium"`` it is written into the resident batch of
    every environment, also when the step itself writes the field or no segment reads it (``sim.write``
    takes only the step's external inputs); a ``uint64`` field is given as ``uint64``.
    """
    declared = check_state(sim, **fields)
    if sim._adapter:
        stored = {name: np.ascontiguousarray(value)[..., None].view(np.uint32) if declared[name].kind == 'uint64'
                  else value.copy() for name, value in fields.items()}
        ids = np.arange(sim._data.nenv)
        for name, value in stored.items():
            sim._store(name, ids, value)
        return
    sim._data = sim._data.replace(**{name: value.copy() for name, value in fields.items()})


def table(topic):
    """The ``OPERATORS`` table of a topic package (loads the package's ``Solver``).

    Raises:
        OptionsError: ``topic`` is not a package of neuron_sim, or the package has no ``Solver`` (io, envs,
            runtime, primitives, terrain, robotics, deformables) and so no operator table; also a ValueError.
    """
    import pkgutil

    import neuron_sim
    from neuron_sim.errors import OptionsError

    known = {name for _, name, _ in pkgutil.iter_modules(neuron_sim.__path__)}
    if not isinstance(topic, str) or topic not in known:
        raise OptionsError(f'unknown topic {topic!r}; a topic is the name of a neuron_sim package such as '
                           f"'rigid' or 'sensors'")
    try:
        module = getattr(neuron_sim, topic)  # the package's lazy table imports it; a missing dependency raises
    except AttributeError:
        module = None  # a module of neuron_sim that is not a public name, so not a topic with a table
    solver = getattr(module, 'Solver', None)  # a lazy package raises AttributeError, which getattr catches
    operators = getattr(solver, 'OPERATORS', None)
    if operators is None:
        raise OptionsError(f'{topic!r} has no Solver, so it has no operator table; call its operators with '
                           f'ns.ops.run(name, ...) or through their public functions')
    return operators


def _source(sim, topic, source, constants):
    if source == 'sim':
        return sim
    if source == 'device':
        return sim._device
    kind, _, name = source.partition('.')
    if kind == 'const':
        if name not in constants:
            raise ValueError(f'missing constant {name!r}')
        return constants[name]
    if kind == 'model':
        # in the dtype of the state, as the step stages read the model (launcher: model.cast(data.dtype)); the
        # Sim's model holds its float arrays in its own dtype (float64 from the compiled model), so a topic's
        # model arrays (the FEM mesh) would otherwise reach a term operator in another dtype than its state
        model = sim._model
        if sim._data is not None:
            model = model.cast(sim._data.dtype)
        return getattr(model, name)
    if kind == 'data':
        # as the step stores it: model (piece) geom ids on a model with decomposed meshes, as model tables need
        return sim._read(name)[name]
    handle = sim.solver(topic)
    # a topic whose read renames ids for the user reads them as stored with _read_stored
    return getattr(handle, '_read_stored', handle.read)(name)[name]


def call(sim, topic, name, stage, constants):
    """Run one non-step row of a topic's table on ``sim`` and store its outputs; returns the result.

    The parameters come from ``stage.reads``; constants not named there are passed as keyword
    arguments. Outputs named in ``stage.writes`` are written back, the simulation state with
    ``sim.write`` and the topic state with :func:`write_state`.
    """
    constants = dict(constants)
    arguments = {parameter: _source(sim, topic, source, constants) for parameter, source in stage.reads.items()
                 if not (source.startswith('const.') and source[len('const.'):] not in constants)}
    used = {source.partition('.')[2] for source in stage.reads.values() if source.startswith('const.')}
    arguments.update({key: value for key, value in constants.items() if key not in used and key not in arguments})
    if stage.entry is not None:
        result = stage.entry(**arguments)
    else:
        result = ops.run(name, device=sim._device, **arguments)
    data, state = {}, {}
    for output, target in stage.writes.items():
        if output == '':
            value = result
        elif isinstance(result, Mapping):
            value = result[output]
        else:
            value = result[int(output)]
        kind, _, field_name = target.partition('.')
        (data if kind == 'data' else state)[field_name] = value
    if data:
        sim.write(**data)
    if state:
        write_state(sim, **qualified(sim, topic, state))
    return result
