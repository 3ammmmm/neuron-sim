"""Every public object has a docstring that documents its parameters and names the devices by their public names.

The walk starts at ``ns.__all__``. A module is followed through its ``__all__`` (a module without one through the
classes and functions it defines itself), and a class through the public methods and properties it defines itself
(``__call__`` counts as public). Each object found is one test case, named by its qualified name, for example
``neuron_sim.Sim.entity`` or ``neuron_sim.deformables.Box.surface``. An object reached under several names is
checked once, under the first.

Three things are checked for every case:

- the docstring is not empty (a class needs one of its own or of a package base class; the signature text that
  ``dataclasses`` writes for an undocumented class does not count);
- every parameter but ``self`` and ``cls`` is named in it (``*args`` and ``**kwargs`` by their names); for a class
  the parameters are those of the ``__init__`` it defines, looked up in the class and ``__init__`` docstrings;
- it does not use the old name of the cpu device.

Importing the topics loads no kernel. A name whose import needs the NKI toolchain (``nki``, ``neuronxcc`` or
``nrtpy``) is skipped, with the reason, when the toolchain is not installed; any other import error fails.
"""

import dataclasses
import functools
import inspect
import re
import types
from typing import NamedTuple

import pytest

import neuron_sim as ns

PACKAGE = "neuron_sim"
TOOLCHAIN = ("nki", "neuronxcc", "nrtpy")
IGNORED_PARAMETERS = frozenset({"self", "cls"})
# The old name of the cpu device, spelled with a character class so that this file does not contain it.
OLD_DEVICE_WORD = re.compile(r"\btw[i]n", re.IGNORECASE)

# A few names the walk must reach; if one is missing the walk itself is broken, not a docstring.
REACHED = (
    "neuron_sim.Sim",
    "neuron_sim.Sim.entity",
    "neuron_sim.Scene.add_deformable",
    "neuron_sim.DeformableEntity.get_pos",
    "neuron_sim.deformables.Box.surface",
    "neuron_sim.reset.JointUniform.__call__",
    "neuron_sim.randomize.Solver.restore",
    "neuron_sim.usd.tet_meshes",
    "neuron_sim.ops.run",
    "neuron_sim.ops.Operator.__call__",
    "neuron_sim.terrain.generate",
    "neuron_sim.robotics.inverse_kinematics",
    "neuron_sim.types.Option",
    "neuron_sim.rigid",
)


class Case(NamedTuple):
    """One object to check.

    Attributes
    ----------
    doc : str
        The docstring that must not be empty.
    parameter_doc : str
        The text the parameters are looked up in (for a class, its docstring and its ``__init__`` docstring).
    parameters : tuple of str
        The parameter names to find.
    skip : str or None
        Why the case is skipped: its import needs the NKI toolchain, which is not installed.
    error : BaseException or None
        The error raised while the object was looked up, for any other failure.
    """

    doc: str = ""
    parameter_doc: str = ""
    parameters: tuple = ()
    skip: str | None = None
    error: BaseException | None = None


def _toolchain_reason(error):
    """Return a skip reason when ``error`` (or an error it came from) is a missing NKI toolchain module."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, ImportError):
            missing = (getattr(error, "name", None) or "").partition(".")[0]
            if missing in TOOLCHAIN:
                return f"needs the NKI toolchain ({missing} is not installed): {error}"
        error = error.__cause__ or error.__context__
    return None


def _failed(error):
    reason = _toolchain_reason(error)
    return Case(skip=reason) if reason else Case(error=error)


def _class_doc(cls):
    """The docstring of a class, or of its nearest package base class; empty when there is none."""
    for klass in cls.__mro__:
        if not klass.__module__.startswith(PACKAGE):
            break
        doc = klass.__dict__.get("__doc__")
        if not doc or not doc.strip():
            continue
        if dataclasses.is_dataclass(klass) and doc.startswith(f"{klass.__name__}("):
            continue                      # the signature text dataclasses writes for an undocumented class
        return inspect.cleandoc(doc)
    return ""


def _parameters(function):
    """Names of the parameters of ``function`` that a docstring must mention."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return ()
    return tuple(name for name in signature.parameters
                 if name not in IGNORED_PARAMETERS and not name.startswith("_"))


def _function_case(function):
    doc = inspect.getdoc(function) or ""
    return Case(doc=doc, parameter_doc=doc, parameters=_parameters(function))


def _class_case(cls):
    doc = _class_doc(cls)
    init = cls.__dict__.get("__init__")
    # typing.Protocol puts its own placeholder __init__ (typing._no_init_or_replace_init) into every protocol
    # class; that one is not defined by the package and takes no documented parameters.
    if not inspect.isfunction(init) or not (init.__module__ or "").startswith(PACKAGE):
        return Case(doc=doc, parameter_doc=doc)
    init_doc = inspect.cleandoc(init.__doc__) if init.__doc__ else ""
    return Case(doc=doc, parameter_doc=f"{doc}\n{init_doc}", parameters=_parameters(init))


def _members(cls):
    """``(name, member)`` for the public methods and properties ``cls`` defines itself (functions unwrapped)."""
    for name, member in vars(cls).items():
        if name.startswith("_") and name != "__call__":
            continue
        if isinstance(member, (staticmethod, classmethod)):
            yield name, member.__func__
        elif isinstance(member, (property, functools.cached_property)) or inspect.isfunction(member):
            yield name, member


def _member_case(member):
    if isinstance(member, (property, functools.cached_property)):
        doc = inspect.getdoc(member) or ""
        return Case(doc=doc, parameter_doc=doc)
    return _function_case(member)


def _walk():
    """Every public object reachable from ``ns.__all__``, by qualified name."""
    cases = {}
    modules = set()
    objects = set()

    def visit(qualname, value):
        if isinstance(value, types.ModuleType):
            visit_module(value)
            return
        if getattr(value, "__module__", None) is None or not value.__module__.startswith(PACKAGE):
            return
        if not (inspect.isclass(value) or inspect.isfunction(value)) or id(value) in objects:
            return
        objects.add(id(value))
        if inspect.isfunction(value):
            cases[qualname] = _function_case(value)
            return
        cases[qualname] = _class_case(value)
        for name, member in _members(value):
            cases[f"{qualname}.{name}"] = _member_case(member)

    def visit_module(module):
        name = module.__name__
        if not name.startswith(PACKAGE) or name in modules:
            return
        modules.add(name)
        doc = inspect.getdoc(module) or ""
        cases[name] = Case(doc=doc, parameter_doc=doc)
        public = getattr(module, "__all__", None)
        if public is None:
            public = [key for key, value in vars(module).items()
                      if not key.startswith("_") and (inspect.isclass(value) or inspect.isfunction(value))
                      and value.__module__ == name]
        for key in public:
            if key == "__version__":
                continue
            qualname = f"{name}.{key}"
            try:
                value = getattr(module, key)
            except Exception as error:  # noqa: BLE001 - every lookup failure becomes a failing (or skipped) case
                cases[qualname] = _failed(error)
                continue
            visit(qualname, value)

    for key in ns.__all__:
        if key == "__version__":
            continue
        qualname = f"{PACKAGE}.{key}"
        try:
            value = getattr(ns, key)
        except Exception as error:  # noqa: BLE001 - see above
            cases[qualname] = _failed(error)
            continue
        visit(qualname, value)
    return cases


CASES = _walk()
NAMES = sorted(CASES)


def _case(qualname):
    """The case of ``qualname``; skips or fails the test when the object could not be looked up."""
    case = CASES[qualname]
    if case.skip is not None:
        pytest.skip(case.skip)
    if case.error is not None:
        raise AssertionError(f"{qualname} cannot be looked up: {case.error!r}") from case.error
    return case


def _mentions(doc, name):
    return re.search(rf"(?<!\w)\*{{0,2}}{re.escape(name)}\b", doc) is not None


def test_walk_reaches_the_public_surface():
    missing = [name for name in REACHED if name not in CASES]
    assert not missing, f"the walk did not reach {missing}"


@pytest.mark.parametrize("qualname", NAMES)
def test_has_a_docstring(qualname):
    case = _case(qualname)
    assert case.doc.strip(), f"{qualname} has no docstring"


@pytest.mark.parametrize("qualname", NAMES)
def test_documents_every_parameter(qualname):
    case = _case(qualname)
    missing = [name for name in case.parameters if not _mentions(case.parameter_doc, name)]
    assert not missing, f"{qualname}: the docstring does not mention the parameters {missing}"


@pytest.mark.parametrize("qualname", NAMES)
def test_names_public_devices(qualname):
    case = _case(qualname)
    match = OLD_DEVICE_WORD.search(f"{case.doc}\n{case.parameter_doc}")
    assert match is None, (f"{qualname}: the docstring says {match.group(0)!r}; the NumPy device is 'cpu' "
                           "(internally 'reference')")
