#!/usr/bin/env python3
"""Check that every module of ``neuron_sim`` is declared, registered, reachable and correctly layered.

    python3 tools/check_package.py               report; exit 1 only for what is wrong in the files that exist
    python3 tools/check_package.py --strict      the final check: anything missing or out of date also fails
    python3 tools/check_package.py --root DIR    work on another checkout (default: the parent of tools/)
    python3 tools/check_package.py --show N      list at most N lines per kind (default 40; 0 lists all)

Standard library only. The script reads source with ``ast`` and imports nothing from the package, so
it runs without NumPy, the device toolchain or the model loader's dependency. Units or files that are
absent are listed as ``pending`` and fail only with ``--strict``.

Checks (each line is ``path:line: [check] message``):

  declarations   Every unit has exactly one literal ``OPERATOR``; its name is unique and equals the folder
                 or module name; each role tuple equals the public names defined in that role file, in
                 file order (``kernel`` puts ``build`` first). A unit has a role when the optional field
                 ``roles`` names it or the role's tuple lists a name; the roles a unit has must be exactly
                 its role files, so a role file that defines no public name needs ``roles=(...)``. In a single-module unit at least one tuple lists every public name and
                 the others are ordered subsets. Modules that are not units need no declaration: the
                 package root modules, ``ops/``, the runtime core, the three environment entry modules,
                 ``<topic>/solver.py``, the host glue in ``<topic>/wiring/`` that its option table calls,
                 and the ``__init__.py`` of topics and families.
  manifest       ``neuron_sim/ops/_manifest.py`` equals what ``tools/build_manifest.py`` generates.
  reachability   Roots: the modules named in the lazy table of ``neuron_sim/__init__.py``. Edges: every
                 static import (module level, function level, type-checking blocks); the registry to
                 every module of every declared unit; each ``<topic>/solver.py`` to the operators named
                 in its ``OPERATORS`` table; a topic ``__init__.py`` to its solver module. A module under
                 ``neuron_sim/`` that is not reached fails. Code that only tests import is therefore
                 unreachable too.
  solvers        For each physics topic, the keys of ``OPERATORS`` in ``<topic>/solver.py`` equal the names
                 of the topic's units that are not internal.
  dispatch       No string literal that starts with ``neuron_sim.`` outside the manifest and the lazy
                 tables of ``__init__.py`` files (docstrings are not literals in this sense); no use of
                 ``sys.modules`` other than ``sys.modules[__name__]``; no ``import_module`` or
                 ``__import__`` outside ``ops/registry.py`` and the lazy ``__getattr__`` of the package
                 root and of a topic.
  layering       1 no cycle of module-level imports; 3 the module-level import closure of a reference
                 or static role holds no kernel role, no ``runtime.conv``, no ``runtime.device`` and no
                 ``nki`` (one unit is listed as the known exception); 4 no ``__init__.py`` imports a module
                 of the package at module level, except ``Operator`` in a unit (which holds nothing else
                 but its docstring and ``OPERATOR``) and its own modules in ``ops``; 5 inside the
                 package ``mujoco`` is imported only by ``runtime/loader.py`` and the mesh-decomposition unit
                 (tests may import it: it is the reference physics);
                 6 no relative imports; 7 nothing inside the package imports a name from ``neuron_sim``
                 itself. Also: ``types`` and ``ops.operator`` import nothing internal at module level,
                 and every internal import names a module that exists and a name that module binds.
  layers         Module-level imports follow the layer table: ``types``, ``ops.operator`` and ``assets``
                 import nothing internal; ``ops`` imports only ``ops`` and ``types``; the runtime core
                 imports ``types``, ``ops`` and the runtime core, plus sixteen listed feature units (at any
                 level); ``primitives`` import the runtime core; the physics topics import the runtime,
                 primitives and each other; ``coupling`` adds itself; ``sensors`` and ``render`` import the
                 physics topics and each other; ``io`` imports everything but ``envs``; ``envs``, the solver
                 modules and the package root import anything, and no unit or core module imports a solver
                 module or the root. Every unit may import ``types``, ``ops``, ``assets`` and ``sim``.
                 Eight import pairs are listed exceptions: printed, not failed.

The last lines report, without failing, how many units are reached by static imports from
``neuron_sim.sim`` and the solver modules alone: the share that is wired rather than only registered.
"""

import ast
import collections
import os
import re
import sys

sys.dont_write_bytecode = True

import build_manifest as manifest  # noqa: E402  (the sibling script; found because this file is run as a script)

PACKAGE = manifest.PACKAGE
ROLES = manifest.ROLES
PHYSICS_TOPICS = ('rigid', 'contact', 'constraint', 'solver', 'actuation', 'mpm', 'sph', 'fem', 'pbd', 'cloth',
                  'cable', 'coupling', 'sensors', 'render')
CLOSURE_FORBIDDEN = (f'{PACKAGE}.runtime.conv', f'{PACKAGE}.runtime.device')
CLOSURE_EXCEPTIONS = frozenset(('fem_cloth_advance',))
TOOLCHAIN = 'nki'
LOADER = f'{PACKAGE}/runtime/loader.py'
MESH_UNIT = 'nonconvex_mesh'
BASE_MODULES = (f'{PACKAGE}.types', f'{PACKAGE}.ops.operator')
REGISTRY = f'{PACKAGE}.ops.registry'
LAZY_GETATTR = '__getattr__'
LAYER_PHYSICS = ('rigid', 'contact', 'constraint', 'solver', 'actuation', 'mpm', 'sph', 'fem', 'pbd', 'cloth', 'cable')
# Runtime core module -> feature unit: the only edges from the core into the features, at any import level.
CORE_FEATURE_EDGES = frozenset((
    ('plan', 'touch_sensor'), ('plan', 'acceleration'), ('plan', 'com_pos'), ('plan', 'range_scan'),
    ('plan', 'sensor_schedule'), ('plan', 'tgs_integrated_solve'), ('plan', 'explicit_actuator'),
    ('plan', 'fused_smooth'), ('plan', 'integrate_finish_fused'), ('render_chain', 'raster'),
    ('render_chain', 'render_light_step'), ('render_chain', 'render_texture_step'), ('launcher', 'fused_step'),
    ('launcher', 'rk4_plan'), ('loader', 'batch_camera'), ('device', 'ray'),
    # Load-time refusals of malformed models: tendon spring ranges and non-finite height-field heights.
    ('loader', 'passive'), ('layout_contact', 'mesh'),
    # Load-time refusals of tendon wrap chains and implicitfast derivatives the step cannot build.
    ('loader', 'tendon'), ('loader', 'integrate_implicit')))
# Module-level imports against the layer table that are kept as they are (importing module, imported module).
LAYER_EXCEPTIONS = frozenset((
    ('neuron_sim.actuation.pd.pd_measurement_delay.reference',
     'neuron_sim.sensors.observation.observation_history.reference'),
    ('neuron_sim.contact.material.material_override_step.static', 'neuron_sim.io.randomization.randomize_step.static'),
    ('neuron_sim.mpm.thermal.mpm_gap_conductance.kernel', 'neuron_sim.coupling.deformable.mpm_pbd_heat.kernel'),
    ('neuron_sim.mpm.thermal.mpm_radiative_boundary.kernel', 'neuron_sim.coupling.deformable.mpm_pbd_heat.kernel'),
    ('neuron_sim.rigid.core.body_override_com_pos.static', 'neuron_sim.io.randomization.randomize_step.static'),
    ('neuron_sim.sensors.models.sensor_availability.reference',
     'neuron_sim.io.randomization.env_random_stream.reference')))
RELATIVE = re.compile(r'^[ \t]*from[ \t]+\.', re.MULTILINE)


class Report:
    def __init__(self):
        self.problems = collections.defaultdict(list)      # check -> [(path, line, message)]
        self.pending = collections.defaultdict(list)

    def problem(self, check, path, line, message):
        self.problems[check].append((path, line, message))

    def wait(self, check, path, line, message):
        self.pending[check].append((path, line, message))


def check_declarations(root, units, layout, report):
    for path, line, message in layout:
        report.problem('declarations', path, line, message)
    for unit in units:
        for path, line, message in unit.problems:
            report.problem('declarations', path, line, message)
        if unit.fields is None:
            continue
        fields, path, line = unit.fields, unit.declaring, unit.line
        if not any(manifest.has_role(fields, role) for role in ROLES):
            report.problem('declarations', path, line, 'the unit has no role: list the public names of each role, '
                           'or declare roles=(...) when its file defines no public name')
        if unit.shape == 'package':
            for role in ROLES:
                names = list(fields.get(role, ()))
                if role not in unit.roles:
                    continue
                if not manifest.has_role(fields, role):
                    report.problem('declarations', path, line, f'{role}.py exists and the declaration gives the unit '
                                   f'no {role} role: list its public names in {role}=(...), or, when the file '
                                   f'defines no public name, declare roles=(...) with "{role}" in it')
                tree = manifest.parse(root, unit.roles[role])
                if tree is None:
                    report.problem('declarations', unit.roles[role], 0, 'does not parse')
                    continue
                if manifest.operator_nodes(tree):
                    report.problem('declarations', unit.roles[role], manifest.operator_nodes(tree)[0].lineno,
                                   'OPERATOR belongs in the unit __init__.py, not in a role file')
                expected = manifest.role_order(role, manifest.public_names(tree))
                if names != expected:
                    report.problem('declarations', path, line, f'{role}={tuple(names)} but {role}.py defines '
                                   f'{tuple(expected)}')
        else:
            tree = manifest.parse(root, path)
            if tree is None:
                continue
            defined = manifest.public_names(tree)
            full = False
            for role in ROLES:
                names = list(fields.get(role, ()))
                expected = manifest.role_order(role, defined)
                full = full or names == expected
                position = -1
                for name in names:
                    if name not in expected or expected.index(name) <= position:
                        report.problem('declarations', path, line, f'{role}={tuple(names)} is not an ordered subset '
                                       f'of the names the module defines: {tuple(expected)}')
                        break
                    position = expected.index(name)
            if not full:
                report.problem('declarations', path, line, 'no role tuple lists every public name of the module: '
                               f'{tuple(defined)}')
    declared = {unit.declaring for unit in units}
    for path in manifest.python_files(root, PACKAGE):
        if path in declared or any(path in unit.roles.values() for unit in units):
            continue
        tree = manifest.parse(root, path)
        if tree is None:
            report.problem('declarations', path, 0, 'does not parse')
        elif manifest.operator_nodes(tree):
            report.problem('declarations', path, manifest.operator_nodes(tree)[0].lineno,
                           'OPERATOR in a module that is not a unit')


def check_manifest(root, rows, problems, report):
    path = manifest.MANIFEST
    full = os.path.join(root, path)
    if problems:
        report.wait('manifest', path, 0, f'not compared: {len(problems)} declaration problems come first')
        return
    if not os.path.exists(full):
        report.wait('manifest', path, 0, 'does not exist; run tools/build_manifest.py')
        return
    if manifest.read(full) == manifest.render(rows):
        return
    on_disk = {}
    tree = manifest.parse(root, path)
    if tree is not None:
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'OPERATORS':
                try:
                    on_disk = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    on_disk = {}
    missing = sorted(set(rows) - set(on_disk))
    extra = sorted(set(on_disk) - set(rows))
    changed = sorted(name for name in set(rows) & set(on_disk) if rows[name] != on_disk[name])
    report.wait('manifest', path, 0, f'out of date: {len(missing)} units missing, {len(extra)} entries without a '
                f'unit, {len(changed)} changed; run tools/build_manifest.py'
                + (f' (first: {(missing + extra + changed)[0]})' if missing or extra or changed else ''))


def lazy_roots(root, imports):
    """Modules named by the lazy table of the package root: its string literals and its own imports."""
    module = PACKAGE
    roots = set()
    if module not in imports.modules:
        return roots
    tree = imports.tree(module)
    if tree is None:
        return roots
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.split(':')[0]
            parts = text.split('.')
            if parts[0] != PACKAGE or not all(part.isidentifier() for part in parts):
                continue
            for cut in range(len(parts), 1, -1):
                if '.'.join(parts[:cut]) in imports.modules:
                    roots.add('.'.join(parts[:cut]))
                    break
    for _, _, base, name in imports.records(module):
        target = imports.resolve(base, name)
        if target is not None:
            roots.add(target)
    return roots


def solver_table(tree):
    """``(names, line)`` of a literal ``OPERATORS`` table of a solver module, or ``(None, 0)``."""
    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign) and any(getattr(target, 'id', '') == 'OPERATORS' for target in node.targets):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and getattr(node.target, 'id', '') == 'OPERATORS':
            value = node.value
        if value is None:
            continue
        keys = value.keys if isinstance(value, ast.Dict) else getattr(value, 'elts', None)
        if keys is None:
            return None, node.lineno
        names = [key.value for key in keys if isinstance(key, ast.Constant) and isinstance(key.value, str)]
        if len(names) != len(keys):
            return None, node.lineno
        return [name.lstrip('_') for name in names], node.lineno        # '_name' names the unit 'name'
    return None, 0


def check_reachability(root, imports, units, report, strict):
    by_name = {unit.fields['name']: unit for unit in units if unit.fields is not None}
    extra = collections.defaultdict(set)
    for unit in units:
        if unit.fields is not None and not unit.problems:
            extra[REGISTRY].update(unit.modules())
    for module in manifest.solver_modules(imports):
        tree = imports.tree(module)
        names, _ = solver_table(tree) if tree is not None else (None, 0)
        for name in names or ():
            if name in by_name:
                extra[module].update(by_name[name].modules())
    for module in imports.packages:
        solver = f'{module}.solver'
        tree = imports.tree(module)
        if solver in imports.modules and module.count('.') == 1 and tree is not None and any(
                isinstance(node, manifest.FUNCTIONS) and node.name == LAZY_GETATTR for node in tree.body):
            extra[module].add(solver)
    roots = lazy_roots(root, imports)
    if PACKAGE in imports.modules:
        roots.add(PACKAGE)
    reached = imports.closure(roots, ('module', 'function', 'typing'), extra)
    changed = True
    while changed:                  # a package is reached when something inside it is
        changed = False
        for module in list(reached):
            parent = module.rpartition('.')[0]
            if parent and parent in imports.modules and parent not in reached:
                reached.add(parent)
                changed = True
    lost = sorted(module for module in imports.modules if module not in reached)
    if not roots - {PACKAGE}:
        report.wait('reachability', f'{PACKAGE}/__init__.py', 0, 'the lazy table names no module yet')
    for module in lost:
        report.wait('reachability', imports.modules[module], 0, 'not reached from the public surface')
    return reached


def check_solvers(imports, units, report):
    by_topic = collections.defaultdict(set)
    for unit in units:
        if unit.fields is not None and not unit.fields.get('internal', False):
            by_topic[unit.topic].add(unit.fields['name'])
    for topic in PHYSICS_TOPICS:
        module = f'{PACKAGE}.{topic}.solver'
        path = f'{PACKAGE}/{topic}/solver.py'
        if module not in imports.modules:
            if f'{PACKAGE}.{topic}' in imports.modules or by_topic[topic]:
                report.wait('solvers', path, 0, f'no solver module for topic {topic} '
                            f'({len(by_topic[topic])} operators to name)')
            continue
        tree = imports.tree(module)
        names, line = solver_table(tree) if tree is not None else (None, 0)
        if names is None:
            report.problem('solvers', path, line, 'no literal OPERATORS table with string keys')
            continue
        repeated = sorted(name for name, count in collections.Counter(names).items() if count > 1)
        if repeated:
            report.problem('solvers', path, line, f'OPERATORS names an operator twice: {", ".join(repeated[:5])}')
        missing = sorted(by_topic[topic] - set(names))
        unknown = sorted(set(names) - by_topic[topic])
        if missing:
            report.wait('solvers', path, line, f'{len(missing)} operators of the topic are not in OPERATORS: '
                        + ', '.join(missing[:8]) + (' ...' if len(missing) > 8 else ''))
        if unknown:
            report.wait('solvers', path, line, f'{len(unknown)} names in OPERATORS are not public operators of the '
                        'topic: ' + ', '.join(unknown[:8]) + (' ...' if len(unknown) > 8 else ''))


def check_dispatch(imports, report):
    manifest_module = manifest.module_name(manifest.MANIFEST)
    for module, path in sorted(imports.modules.items()):
        tree = imports.tree(module)
        if tree is None or module == manifest_module:
            continue
        lazy_file = path.endswith('/__init__.py') and module.count('.') <= 1
        docs, own_name, strings, tables = set(), set(), [], []
        for node in ast.walk(tree):                 # one pass; what is exempt is known only at the end
            if isinstance(node, (ast.Module, ast.ClassDef) + manifest.FUNCTIONS) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    docs.add(id(first.value))
            if isinstance(node, ast.Constant):
                if isinstance(node.value, str) and node.value.startswith(PACKAGE + '.') and not lazy_file:
                    strings.append(node)
            elif isinstance(node, ast.Subscript):
                if isinstance(node.slice, ast.Name) and node.slice.id == '__name__' and isinstance(node.ctx, ast.Load):
                    own_name.add(id(node.value))
            elif isinstance(node, ast.Attribute):
                if node.attr == 'modules' and getattr(node.value, 'id', '') == 'sys':
                    tables.append(node)
            elif isinstance(node, ast.Call):
                name = getattr(node.func, 'id', getattr(node.func, 'attr', ''))
                if name in ('import_module', '__import__') and module != REGISTRY and not lazy_file:
                    report.problem('dispatch', path, node.lineno, f'{name} outside the registry')
            elif isinstance(node, ast.ImportFrom) and node.module == 'sys' \
                    and any(alias.name == 'modules' for alias in node.names):
                report.problem('dispatch', path, node.lineno, 'sys.modules imported by name')
        for node in strings:
            if id(node) not in docs:
                report.problem('dispatch', path, node.lineno, f'module path in a string: {node.value[:60]!r}')
        for node in tables:
            if id(node) not in own_name:
                report.problem('dispatch', path, node.lineno, 'sys.modules is used for more than sys.modules[__name__]')


def cycles(imports):
    """Groups of modules that import each other at module level (iterative strongly connected components)."""
    index, low, on_stack, stack, groups = {}, {}, set(), [], []
    counter = 0
    for root in sorted(imports.modules):
        if root in index:
            continue
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        work = [(root, iter(sorted(imports.targets(root, ('module',)))))]
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if child not in index:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(imports.targets(child, ('module',))))))
                    advanced = True
                    break
                if child in on_stack:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                group = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    group.append(member)
                    if member == node:
                        break
                if len(group) > 1:
                    groups.append(sorted(group))
    return groups


def uses_toolchain(imports, module):
    return any(level == 'module' and base.split('.')[0] == TOOLCHAIN for _, level, base, _ in imports.records(module))


def closure_chain(imports, start, kernel_modules):
    """First chain of module-level imports from ``start`` to something a reference must not need, or None."""
    parent, queue = {start: None}, collections.deque([start])
    parts = start.split('.')
    for cut in range(1, len(parts)):                # importing a module runs the __init__ of its packages
        ancestor = '.'.join(parts[:cut])
        if ancestor in imports.modules:
            parent[ancestor] = start
            queue.append(ancestor)

    def chain(module, last=None):
        out = [last] if last else []
        while module is not None:
            out.append(module)
            module = parent[module]
        return ' <- '.join(out)

    while queue:
        module = queue.popleft()
        if uses_toolchain(imports, module):
            return chain(module, TOOLCHAIN)
        for target in sorted(imports.targets(module, ('module',))):
            if target in parent:
                continue
            parent[target] = module
            if target in CLOSURE_FORBIDDEN or target in kernel_modules:
                return chain(target)
            queue.append(target)
    return None


def layer_of(module, unit_of):
    """Layer of a module of the package: a topic name for unit modules, else one of the fixed layers."""
    parts = module.split('.')
    if len(parts) == 1:
        return 'root'
    if len(parts) == 2 and parts[1] in ('types', 'sim'):
        return parts[1]
    if parts[1] == 'ops':
        return 'ops.operator' if parts[2:] == ['operator'] else 'ops'
    if parts[1] == 'assets':
        return 'assets'
    unit = unit_of.get(module)
    if unit is not None:
        return unit.topic
    if len(parts) == 3 and parts[2] == 'solver':
        return 'topic-solver'
    return 'runtime-core' if parts[1] == 'runtime' else parts[1]


def layer_allows(a, b):
    """True when a module of layer ``a`` may import a module of layer ``b`` at module level."""
    if a == b or b in ('types', 'ops.operator', 'ops', 'assets'):
        return True
    if a in ('root', 'topic-solver', 'envs'):
        return True
    if b in ('root', 'topic-solver') or a in ('types', 'ops.operator', 'assets', 'ops', 'runtime-core'):
        return False
    if b == 'sim':
        return True                                     # the simulation class: any unit may name it
    if a == 'sim':
        return b in ('runtime-core', 'runtime')
    if a == 'primitives':
        return b == 'runtime-core'
    if b in ('runtime-core', 'runtime', 'primitives'):
        return True
    if a in LAYER_PHYSICS or a == 'coupling':
        return b in LAYER_PHYSICS
    if a in ('sensors', 'render'):
        return b in LAYER_PHYSICS or b in ('sensors', 'render')
    if a in ('runtime', 'io'):
        return b != 'envs'
    return False


def check_layers(imports, units, report):
    unit_of = {module: unit for unit in units for module in unit.modules()}
    for module, path in sorted(imports.modules.items()):
        if path.endswith('/__init__.py'):
            continue                                    # rule 4 of the layering governs these
        a = layer_of(module, unit_of)
        own = unit_of.get(module)
        for line, level, base, name in imports.records(module):
            target = imports.resolve(base, name)
            if target is None or level not in ('module', 'function'):
                continue
            other = unit_of.get(target)
            if other is not None and other is own:
                continue
            b = layer_of(target, unit_of)
            if a == 'runtime-core' and other is not None:
                if (module.rpartition('.')[2], other.name) not in CORE_FEATURE_EDGES:
                    report.problem('layers', path, line, f'the runtime core imports the feature unit {other.name}, '
                                   'which is not one of the listed core-to-feature edges')
                continue
            if level != 'module' or layer_allows(a, b):
                continue
            if (module, target) in LAYER_EXCEPTIONS:
                print(f'{path}:{line}: [layers] known exception to the layer table: {a} imports {b} ({target})')
            else:
                report.problem('layers', path, line, f'layer {a} does not import layer {b} at module level ({target})')


def bound_names(tree):
    """Names a module binds at module level, in any block; None when they cannot be listed (lazy or star)."""
    names, stack = set(), list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, manifest.FUNCTIONS + (ast.ClassDef,)):
            if node.name == LAZY_GETATTR:
                return None
            names.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == '*':
                    return None
                names.add(alias.asname or alias.name.split('.')[0])
            continue
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                names.add(child.id)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                names.update(alias.asname or alias.name.split('.')[0] for alias in child.names)
            elif isinstance(child, manifest.FUNCTIONS + (ast.ClassDef,)):
                names.add(child.name)
    return names


def check_layering(root, imports, units, report):
    bound = {}
    for group in cycles(imports):
        shown = ', '.join(group[:8]) + (f', ... ({len(group)} modules)' if len(group) > 8 else '')
        report.problem('layering', imports.modules[group[0]], 0, f'rule 1: module-level import cycle: {shown}')
    kernel_modules, guarded = set(), []
    for unit in units:
        if unit.shape == 'package':
            if 'kernel' in unit.roles:
                kernel_modules.add(f'{unit.module}.kernel')
            guarded += [(unit, f'{unit.module}.{role}') for role in ('reference', 'static') if role in unit.roles]
        elif unit.fields is not None:
            fields = unit.fields
            has = {role: manifest.has_role(fields, role) for role in ROLES}
            if has['kernel'] and not has['host']:
                kernel_modules.add(unit.module)
            elif not has['kernel'] and not has['host'] and (has['reference'] or has['static']):
                guarded.append((unit, unit.module))
    for unit, module in guarded:
        if module not in imports.modules:
            continue
        chain = closure_chain(imports, module, kernel_modules)
        if chain is None:
            continue
        if unit.name in CLOSURE_EXCEPTIONS:
            print(f'{imports.modules[module]}:0: [layering] known exception to rule 3: {chain}')
        else:
            report.problem('layering', imports.modules[module], 0, 'rule 3: module-level imports of a reference or '
                           f'static role reach {chain}')
    unit_inits = {unit.declaring for unit in units if unit.shape == 'package'}
    mesh_paths = {path for unit in units if unit.name == MESH_UNIT for path in unit.paths()}
    for module, path in sorted(imports.modules.items()):
        tree = imports.tree(module)
        if tree is None:
            report.problem('layering', path, 0, 'does not parse')
            continue
        records = imports.records(module)
        is_init = path.endswith('/__init__.py')
        if is_init:
            for line, level, base, name in records:
                if level != 'module':
                    continue
                if path in unit_inits:
                    good = (base, name) == (f'{PACKAGE}.ops.operator', 'Operator')
                elif module == f'{PACKAGE}.ops':
                    good = base == f'{PACKAGE}.ops' or base.startswith(f'{PACKAGE}.ops.')
                else:
                    good = base.split('.')[0] != PACKAGE
                if not good:
                    report.problem('layering', path, line, f'rule 4: an __init__.py does not import '
                                   f'{base}{"." + name if name else ""} at module level')
            if path in unit_inits:
                for node in tree.body[1:] if tree.body and isinstance(tree.body[0], ast.Expr) else tree.body:
                    if not isinstance(node, (ast.Import, ast.ImportFrom)) and not (
                            isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', '') == 'OPERATOR'):
                        report.problem('layering', path, node.lineno, 'rule 4: a unit __init__.py holds only a '
                                       'docstring, the Operator import and OPERATOR')
        for line, level, base, name in records:
            top = base.split('.')[0]
            if level == 'relative':
                report.problem('layering', path, line, f'rule 6: relative import ({base})')
                continue
            if top == 'mujoco' and path != LOADER and path not in mesh_paths:
                report.problem('layering', path, line, 'rule 5: inside the package mujoco is imported only by '
                               f'runtime/loader.py and the {MESH_UNIT} unit')
            if top != PACKAGE:
                continue
            if module in BASE_MODULES and level == 'module':
                report.problem('layering', path, line, f'{module} imports nothing from the package ({base})')
            if base == PACKAGE and name is not None and f'{PACKAGE}.{name}' not in imports.modules:
                report.problem('layering', path, line, f'rule 7: {name} is imported from {PACKAGE} itself; import '
                               'it from the module that defines it')
            elif imports.resolve(base, name) is None:
                report.wait('layering', path, line, f'import of {base}{"." + name if name else ""}: no such module '
                            'in the tree')
            elif name is not None and imports.resolve(base, name) == base:
                if base not in bound:
                    target = imports.tree(base)
                    bound[base] = bound_names(target) if target is not None else None
                if bound[base] is not None and name not in bound[base]:
                    if base in imports.packages:        # most likely a module that is not written yet
                        report.wait('layering', path, line, f'import of {base}.{name}: no such module in the tree '
                                    'and no such name in the package')
                    else:
                        report.problem('layering', path, line, f'{base} defines no name {name}')
    for path in manifest.python_files(root, 'tests'):
        if path.startswith('tests/support/'):
            continue
        try:
            text = manifest.read(os.path.join(root, path))
        except (OSError, UnicodeDecodeError):
            continue
        if RELATIVE.search(text) is None:               # a text test first: most files are not parsed again
            continue
        tree = manifest.parse(root, path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                report.problem('layering', path, node.lineno, 'rule 6: relative import')


def main(argv):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if '--root' in argv:
        root = os.path.abspath(argv[argv.index('--root') + 1])
    strict = '--strict' in argv
    show = int(argv[argv.index('--show') + 1]) if '--show' in argv else 40
    if not os.path.isdir(os.path.join(root, PACKAGE)):
        print(f'{PACKAGE}/: [reachability] the package folder does not exist yet')
        print('RESULT ' + ('FAIL' if strict else 'PASS (nothing to check)'))
        return 1 if strict else 0
    report = Report()
    imports = manifest.Imports(root)
    units, rows, problems = manifest.collect(root, imports)
    of_units = {item for unit in units for item in unit.problems}
    layout = [item for item in problems if item not in of_units]
    check_declarations(root, units, layout, report)
    check_manifest(root, rows, problems, report)
    check_reachability(root, imports, units, report, strict)
    check_solvers(imports, units, report)
    check_dispatch(imports, report)
    check_layering(root, imports, units, report)
    check_layers(imports, units, report)
    checks = ('declarations', 'manifest', 'reachability', 'solvers', 'dispatch', 'layering', 'layers')
    failed = False
    for check in checks:
        wrong = sorted(set(report.problems[check]))
        waiting = sorted(set(report.pending[check]))
        for label, items in (('', wrong), ('pending: ', waiting)):
            for path, line, message in items[:show or None]:
                print(f'{path}:{line}: [{check}] {label}{message}')
            if show and len(items) > show:
                print(f'... {len(items) - show} more [{check}] {label.strip() or "lines"}')
        state = 'FAIL' if wrong or (strict and waiting) else 'ok'
        failed = failed or state == 'FAIL'
        print(f'{check:13} {state:4} problems={len(wrong)} pending={len(waiting)}')
    wired = manifest.wired_modules(imports)
    reached = sum(1 for unit in units if any(module in wired for module in unit.modules()))
    print(f'units {len(units)}; modules {len(imports.modules)}; units reached by static imports from the Sim and '
          f'solver modules alone: {reached} of {len(units)}')
    print('RESULT ' + ('FAIL' if failed else 'PASS') + ('' if strict else ' (not strict: pending lines do not fail)'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
