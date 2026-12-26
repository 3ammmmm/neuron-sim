"""Static checks of the snippets, names, commands and paths that README.md and the docs pages show a reader.

The module reads files only: it imports neither ``neuron_sim`` nor ``pytest``, and it reads the package sources
as text or with ``ast``. Run it as a script, ``python3 -B tests/examples/docs_check.py``, or through
tests/examples/test_docs_snippets.py, which runs one test per check.

Pages read: README.md, examples/README.md, docs/*.md, docs/guide/*.md, docs/topics/*.md and docs/tutorials/*.md.
The generated pages (docs/api, docs/operators, docs/examples.md) and docs/design are not read. A page has fenced
blocks (the first word after the fence is the block's tag), code spans (inline code outside the blocks) and link
targets.

    python_blocks_parse     every fenced block tagged ``python`` parses with ``ast.parse``
    shipped_assets_exist    every literal name given to ``ns.asset`` (or to ``assets.path``, ``assets.files``,
                            ``assets.model_path``) in Python blocks, code spans and the scripts under examples/
                            is a model or a prop of neuron_sim/assets/models/index.json, or a file path inside
                            that folder; a literal file index is in range for the name
    device_names_valid      every ``device="x"`` literal in Python blocks, code spans and examples is, lower-cased,
                            a key of ``ALIASES`` or a member of ``CODES`` in neuron_sim/runtime/device_names.py
    query_and_tool_rows     every ``.query("x"`` and ``.tool("x"`` literal in Python blocks and code spans names
                            an operator with a row of that mode, ``"x": Stage("mode", ...)``, in the top-level
                            ``OPERATORS`` table of some neuron_sim/*/solver.py
    example_commands        every ``python examples/<path>.py ...`` in fenced blocks, table cells and code spans
                            names a script that exists; each ``--flag`` after it is declared by an
                            ``add_argument`` of that script (``--help`` always passes, ``--no-x`` passes when
                            ``--x`` uses ``argparse.BooleanOptionalAction``), and a ``--device`` value is in the
                            script's ``DEVICES`` tuple
    repo_paths_exist        every code span that starts with examples/, tools/, tests/, docs/ or neuron_sim/ and
                            looks like a path (it ends with ``/`` or has a suffix) exists, relative to the
                            repository root; a pytest node id (``tests/x/test_y.py::test_z[...]``) is checked by
                            its file, the part before ``::``; in README.md and examples/README.md every relative
                            link target exists too (the docs generator already checks the links of the docs pages)

Each check returns a list of findings ``(path, line, message)``: the path relative to the repository root, the
line counted from 1. ``main`` prints them as ``path:line: message`` and returns 1 when there is any.
"""

import ast
import functools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'neuron_sim'
MODELS_DIR = PACKAGE / 'assets' / 'models'
DEVICE_NAMES_FILE = PACKAGE / 'runtime' / 'device_names.py'
EXAMPLES_DIR = ROOT / 'examples'

PYTHON_TAGS = frozenset({'python', 'py', 'python3'})
PATH_PREFIXES = ('examples/', 'tools/', 'tests/', 'docs/', 'neuron_sim/')
PLACEHOLDER_CHARS = frozenset('<>*{}[]?$|')
ALLOWED_OPERATORS = frozenset({
    ('query', 'name'),          # docs/concepts.md shows the generic form sim.query("name", ...)
    ('tool', 'name'),           # and sim.tool("name", ...)
})

FENCE = re.compile(r'^(?P<indent> {0,3})(?P<fence>`{3,}|~{3,})(?P<info>.*)$')
CODE_SPAN = re.compile(r'(?<!`)(?P<ticks>`+)(?!`)(?P<code>.+?)(?<!`)(?P=ticks)(?!`)', re.DOTALL)
LINK = re.compile(r'!?\[[^\]\n]*\]\((?P<target>[^)\s]+)(?:\s+"[^"\n]*")?\)')
ASSET_CALL = re.compile(
    r'(?<![\w.])(?:(?:ns|neuron_sim)\.)?(?P<func>asset|assets\.(?:path|files|model_path))\(\s*'
    r'(?P<quote>[\'"])(?P<name>[^\'"\n]*)(?P=quote)(?:\s*,\s*(?P<index>\d+)\s*\))?')
DEVICE_KEYWORD = re.compile(r'(?<![\w.])device\s*=\s*(?P<quote>[\'"])(?P<name>[^\'"\n]*)(?P=quote)')
OPERATOR_CALL = re.compile(r'\.(?P<mode>query|tool)\(\s*(?P<quote>[\'"])(?P<name>[^\'"\n]*)(?P=quote)')
EXAMPLE_COMMAND = re.compile(r'\bpython3?\s+(?P<script>examples/[\w./-]+\.py)(?P<args>(?:[ \t]+[^\s#|;&`]+)*)')
LINE_REFERENCE = re.compile(r':\d+(?:-\d+)?$')


class Page:
    """One Markdown page split into fenced blocks, code spans, table cells and link targets.

    blocks    ``(tag, first_line, text)``: the tag in lower case (``''`` without one), the line number of the
              block's first content line and its content, with the fence's indentation removed
    spans     ``(line, code)``: each code span outside the blocks, line breaks inside it made spaces
    cells     ``(line, text)``: each cell of a table row outside the blocks, with its code spans blanked
    links     ``(line, target)``: each link or image target outside the blocks and the code spans
    """

    def __init__(self, path):
        self.path = path
        self.rel = path.relative_to(ROOT).as_posix()
        self.blocks = []
        self.spans = []
        self.cells = []
        self.links = []
        prose = self._split(path.read_text(encoding='utf-8').splitlines())
        for start, lines in _paragraphs(prose):
            self._scan(start, '\n'.join(lines))

    def _split(self, lines):
        """Collect the fenced blocks and return the other lines, with every block line made empty."""
        prose = []
        fence = None
        for number, line in enumerate(lines, start=1):
            if fence is None:
                match = FENCE.match(line)
                if match and not (match['fence'][0] == '`' and '`' in match['info']):
                    info = match['info'].strip().split()
                    fence = (match['fence'][0], len(match['fence']), len(match['indent']))
                    tag = info[0].lower() if info else ''
                    body, first = [], number + 1
                    prose.append('')
                    continue
                prose.append(line)
                continue
            char, length, indent = fence
            if re.fullmatch(rf' {{0,3}}{re.escape(char)}{{{length},}}[ \t]*', line):
                self.blocks.append((tag, first, '\n'.join(body)))
                fence = None
            else:
                strip = len(line) - len(line.lstrip(' '))
                body.append(line[min(strip, indent):])
            prose.append('')
        if fence is not None:                       # an unclosed fence runs to the end of the page
            self.blocks.append((tag, first, '\n'.join(body)))
        return prose

    def _scan(self, start, text):
        """Find the code spans, table cells and link targets of one paragraph that starts at line ``start``."""
        blanked = list(text)
        for match in CODE_SPAN.finditer(text):
            code = match['code'].replace('\n', ' ')
            if code.startswith(' ') and code.endswith(' ') and code.strip():
                code = code[1:-1]
            self.spans.append((start + text.count('\n', 0, match.start()), code))
            for i in range(match.start(), match.end()):
                if blanked[i] != '\n':
                    blanked[i] = ' '
        blanked = ''.join(blanked)
        for offset, line in enumerate(blanked.split('\n')):
            if line.lstrip().startswith('|'):
                self.cells.extend((start + offset, cell) for cell in line.strip().strip('|').split('|'))
        for match in LINK.finditer(blanked):
            self.links.append((start + blanked.count('\n', 0, match.start()), match['target']))

    def python_blocks(self):
        """Return the blocks tagged ``python`` as ``(first_line, text)``."""
        return [(first, text) for tag, first, text in self.blocks if tag in PYTHON_TAGS]


def _paragraphs(lines):
    """Yield ``(first_line, lines)`` for every run of non-empty lines."""
    run, first = [], 0
    for number, line in enumerate(lines, start=1):
        if line.strip():
            if not run:
                first = number
            run.append(line)
        elif run:
            yield first, run
            run = []
    if run:
        yield first, run


@functools.cache
def pages():
    """Return the pages the checks read, in a fixed order."""
    paths = [ROOT / 'README.md', EXAMPLES_DIR / 'README.md']
    for pattern in ('docs/*.md', 'docs/guide/*.md', 'docs/topics/*.md', 'docs/tutorials/*.md'):
        paths.extend(sorted(ROOT.glob(pattern)))
    return tuple(Page(path) for path in paths if path.is_file() and path != ROOT / 'docs' / 'examples.md')


@functools.cache
def example_scripts():
    """Return ``(relative path, source)`` for every script under examples/."""
    return tuple((path.relative_to(ROOT).as_posix(), path.read_text(encoding='utf-8'))
                 for path in sorted(EXAMPLES_DIR.rglob('*.py')) if '__pycache__' not in path.parts)


def _code_texts(examples):
    """Yield ``(path, first_line, text)`` for the Python blocks and code spans, and the examples if asked."""
    for page in pages():
        for first, text in page.python_blocks():
            yield page.rel, first, text
        for line, code in page.spans:
            yield page.rel, line, code
    if examples:
        for rel, source in example_scripts():
            yield rel, 1, source


def _matches(pattern, texts):
    """Yield ``(path, line, match)`` for every match of ``pattern`` in ``texts``."""
    for rel, first, text in texts:
        for match in pattern.finditer(text):
            yield rel, first + text.count('\n', 0, match.start()), match


def _literal(path, name):
    """Return the literal value of the top-level assignment to ``name`` in a Python file, or None."""
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, 'target', None)]
        if any(isinstance(target, ast.Name) and target.id == name for target in targets) and node.value:
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return None
    return None


@functools.cache
def shipped_models():
    """Return the short names of neuron_sim/assets/models/index.json with the number of files of each."""
    index = json.loads((MODELS_DIR / 'index.json').read_text(encoding='utf-8'))
    counts = {name: len(files) for name, files in index['models'].items()}
    counts.update({name: 1 for name in index['props']})
    return counts


@functools.cache
def device_names():
    """Return every device name ``ns.Sim`` accepts: the keys of ``ALIASES`` and the members of ``CODES``."""
    return frozenset(_literal(DEVICE_NAMES_FILE, 'ALIASES') or ()) | frozenset(_literal(DEVICE_NAMES_FILE, 'CODES')
                                                                             or ())


def _stage_mode(call):
    """Return the mode of a ``Stage(...)`` call: its first positional argument or ``mode=``; None otherwise."""
    func = call.func
    if not (isinstance(func, ast.Name) and func.id == 'Stage'
            or isinstance(func, ast.Attribute) and func.attr == 'Stage'):
        return None
    candidates = call.args[:1] + [keyword.value for keyword in call.keywords if keyword.arg == 'mode']
    for node in candidates:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
    return None


@functools.cache
def operator_rows():
    """Map every operator name of the topic ``OPERATORS`` tables to the set of its row modes."""
    rows = {}
    for path in sorted(PACKAGE.glob('*/solver.py')):
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, 'target', None)]
            if not any(isinstance(target, ast.Name) and target.id == 'OPERATORS' for target in targets):
                continue
            if not isinstance(node.value, ast.Dict):
                continue
            for key, value in zip(node.value.keys, node.value.values, strict=True):
                if not (isinstance(key, ast.Constant) and isinstance(key.value, str) and isinstance(value, ast.Call)):
                    continue                        # ** entries and computed keys are not literal pairs
                mode = _stage_mode(value)
                if mode is not None:
                    rows.setdefault(key.value, set()).add(mode)
    return rows


@functools.cache
def script_interface(rel):
    """Return ``(flags, devices)`` of one script under examples/, or None when the file does not exist.

    ``flags`` holds every option string of its ``add_argument`` calls, plus ``--no-x`` for an option ``--x``
    with ``action=argparse.BooleanOptionalAction``; ``devices`` is its literal ``DEVICES`` tuple (empty when it
    has none).
    """
    path = ROOT / rel
    if not path.is_file():
        return None
    flags = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument'):
            continue
        names = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                 and arg.value.startswith('-')]
        flags.update(names)
        action = next((keyword.value for keyword in node.keywords if keyword.arg == 'action'), None)
        if isinstance(action, ast.Attribute) and action.attr == 'BooleanOptionalAction':
            flags.update('--no-' + name[2:] for name in names if name.startswith('--'))
    return frozenset(flags), tuple(_literal(path, 'DEVICES') or ())


def python_blocks_parse():
    """Every fenced block tagged ``python`` parses with ``ast.parse``."""
    findings = []
    for page in pages():
        for first, text in page.python_blocks():
            try:
                ast.parse(text)
            except SyntaxError as error:
                line = first + (error.lineno or 1) - 1
                findings.append((page.rel, line, f'python block does not parse: {error.msg}'))
    return findings


def shipped_assets_exist():
    """Every literal model name given to ``ns.asset`` and the ``assets`` lookups is a shipped model or file."""
    models = shipped_models()
    findings = []
    for rel, line, match in _matches(ASSET_CALL, _code_texts(examples=True)):
        name, index, func = match['name'], match['index'], match['func']
        call = 'ns.' + func
        if name in models and func != 'assets.model_path':
            if index is not None and int(index) >= models[name]:
                findings.append((rel, line, f'{call}({name!r}, {index}): the model has {models[name]} file(s)'))
            continue
        relative = Path(name)
        if (relative.suffix and not relative.is_absolute() and '..' not in relative.parts
                and (MODELS_DIR / relative).is_file() and func != 'assets.files'):
            continue
        findings.append((rel, line, f'{call}({name!r}): no shipped model or file of that name '
                                    f'(neuron_sim/assets/models/index.json: {", ".join(sorted(models))})'))
    return findings


def device_names_valid():
    """Every ``device="x"`` literal names a device that ``ns.Sim`` accepts."""
    names = device_names()
    findings = []
    for rel, line, match in _matches(DEVICE_KEYWORD, _code_texts(examples=True)):
        if match['name'].lower() not in names:
            findings.append((rel, line, f'device={match["name"]!r} is not a device name; expected one of '
                                        f'{", ".join(sorted(names))} (neuron_sim/runtime/device_names.py)'))
    return findings


def query_and_tool_rows():
    """Every ``.query("x"`` and ``.tool("x"`` literal names an operator that has a row of that mode."""
    rows = operator_rows()
    findings = []
    for rel, line, match in _matches(OPERATOR_CALL, _code_texts(examples=False)):
        mode, name = match['mode'], match['name']
        if (mode, name) in ALLOWED_OPERATORS or mode in rows.get(name, ()):
            continue
        if name in rows:
            message = f'{mode}({name!r}): the operator has no {mode} row; its rows are ' \
                      f'{", ".join(sorted(rows[name]))}'
        else:
            message = f'{mode}({name!r}): no OPERATORS row of that name in neuron_sim/*/solver.py'
        findings.append((rel, line, message))
    return findings


def _command_lines():
    """Yield ``(path, line, text)`` for each line that may hold a command: block lines, cells and code spans."""
    for page in pages():
        for _tag, first, text in page.blocks:
            lines = text.split('\n')
            number = 0
            while number < len(lines):
                joined, start = lines[number], first + number
                while joined.endswith('\\') and number + 1 < len(lines):
                    number += 1
                    joined = joined[:-1] + ' ' + lines[number]
                yield page.rel, start, joined
                number += 1
        for line, cell in page.cells:
            yield page.rel, line, cell
        for line, code in page.spans:
            yield page.rel, line, code


def example_commands():
    """Every ``python examples/<path>.py`` command names a script that exists and passes only its own flags."""
    findings = []
    for rel, line, text in _command_lines():
        for match in EXAMPLE_COMMAND.finditer(text):
            script = match['script']
            interface = script_interface(script)
            if interface is None:
                findings.append((rel, line, f'{script}: no such script'))
                continue
            flags, devices = interface
            tokens = match['args'].split()
            for position, token in enumerate(tokens):
                if not token.startswith('-') or token == '-':
                    continue
                flag, _, value = token.partition('=')
                if flag not in flags and flag not in ('--help', '-h'):
                    findings.append((rel, line, f'{script}: {flag} is not an option of the script '
                                                f'(options: {", ".join(sorted(flags))})'))
                    continue
                if flag == '--device':
                    if not value and position + 1 < len(tokens):
                        value = tokens[position + 1]
                    if devices and value not in devices:
                        findings.append((rel, line, f'{script}: --device {value} is not in its DEVICES '
                                                    f'{devices!r}'))
    return findings


def _repo_path(code):
    """Return the repository path a code span names, or None when the span is not a plain path.

    A pytest node id names its file: everything from the first ``::`` on is dropped before the path is tested, so
    ``tests/x/test_y.py::test_z[cpu]`` gives ``tests/x/test_y.py``.
    """
    token = code.strip().split()[0] if code.strip() else ''
    token = token.split('::', 1)[0]                 # a pytest node id: its file is the path
    if '...' in token:                              # an elision, tested before trailing punctuation is stripped
        return None
    token = LINE_REFERENCE.sub('', token.rstrip('.,;:'))
    if not token.startswith(PATH_PREFIXES) or PLACEHOLDER_CHARS & set(token):
        return None
    if token.endswith('/') or Path(token).suffix:
        return token
    return None


def repo_paths_exist():
    """Every path-like code span exists in the repository; so does every relative link of the two READMEs."""
    findings = []
    for page in pages():
        for line, code in page.spans:
            token = _repo_path(code)
            if token is not None and not (ROOT / token).exists():
                findings.append((page.rel, line, f'{token}: no such file or folder in the repository'))
        if page.rel.startswith('docs/'):
            continue                                # the docs generator checks the links of the docs pages
        for line, target in page.links:
            if re.match(r'[a-zA-Z][a-zA-Z0-9+.-]*:', target) or target.startswith('#'):
                continue                            # a URL, mailto: or an anchor on the same page
            relative = target.split('#', 1)[0]
            if relative and not (page.path.parent / relative).exists():
                findings.append((page.rel, line, f'link target {target}: no such file or folder'))
    return findings


CHECKS = (python_blocks_parse, shipped_assets_exist, device_names_valid, query_and_tool_rows, example_commands,
          repo_paths_exist)


def main():
    """Run every check, print each finding as ``path:line: message`` and return 1 when there is any."""
    total = 0
    for check in CHECKS:
        findings = sorted(set(check()))
        for rel, line, message in findings:
            print(f'{rel}:{line}: {message} [{check.__name__}]')
        total += len(findings)
    print(f'docs_check: {total} finding(s) from {len(CHECKS)} checks over {len(pages())} pages and '
          f'{len(example_scripts())} examples')
    return 1 if total else 0


if __name__ == '__main__':
    sys.exit(main())
