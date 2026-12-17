"""Names that a scope reads but nothing defines. A small pyflakes for the R38-R7 scripts.

pyflakes is not installed on any host of this project, and the analyses of R38-R7 run once,
on the V100, after hours of GPU work: `analyze_full_prefix.py` reached its first real run
with a name that no import defines. This module reads a file and lists every name that is
read in a scope although no assignment, import, definition, parameter, comprehension target,
walrus, except clause, global/nonlocal declaration or builtin provides it. Function scopes
see enclosing function scopes; nothing nested in a class body sees the class-level names.
"""
import ast
import builtins

MODULE_MAGIC = {'__file__', '__name__', '__doc__', '__package__', '__spec__', '__loader__', '__builtins__',
                '__debug__', '__annotations__', '__dict__', '__path__', '__cached__', '__module__', '__qualname__'}
BUILTINS = set(dir(builtins)) | {'__class__'} | MODULE_MAGIC
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPES = FUNCTIONS + (ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match)


def _targets(node, out):
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, ast.Starred):
        _targets(node.value, out)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for item in node.elts:
            _targets(item, out)


def _binds(node, out):
    """The names one node binds in its own scope."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            out.add((alias.asname or alias.name).split('.')[0])
    elif isinstance(node, FUNCTIONS + (ast.ClassDef,)):
        out.add(node.name)
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            _targets(target, out)
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        _targets(node.target, out)
    elif isinstance(node, (ast.For, ast.AsyncFor)):
        _targets(node.target, out)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            if item.optional_vars is not None:
                _targets(item.optional_vars, out)
    elif isinstance(node, ast.ExceptHandler):
        if node.name:
            out.add(node.name)
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        out.update(node.names)
    elif isinstance(node, ast.NamedExpr):
        _targets(node.target, out)          # a walrus inside a comprehension binds in the enclosing scope
    elif isinstance(node, ast.MatchAs) and node.name:
        out.add(node.name)
    elif isinstance(node, ast.MatchStar) and node.name:
        out.add(node.name)
    elif isinstance(node, ast.MatchMapping) and node.rest:
        out.add(node.rest)


def _outside(node):
    """Expressions of a nested scope that run in the enclosing one: decorators and defaults."""
    arguments = node.args
    return (list(getattr(node, 'decorator_list', [])) + list(arguments.defaults)
            + [item for item in arguments.kw_defaults if item is not None])


def locals_of(body):
    """Names bound anywhere in the statements of one scope; nested scopes are excluded."""
    out, stack = set(), list(body)
    while stack:
        node = stack.pop()
        _binds(node, out)
        if isinstance(node, BLOCKS):
            for part in ('body', 'orelse', 'finalbody'):
                stack.extend(getattr(node, part, []))
            stack.extend(getattr(node, 'handlers', []))
            for case in getattr(node, 'cases', []):
                stack.append(case.pattern)
                stack.extend(case.body)
        elif isinstance(node, FUNCTIONS + (ast.Lambda,)):
            stack.extend(_outside(node))
        elif isinstance(node, ast.ClassDef):
            stack.extend(node.decorator_list + node.bases + [item.value for item in node.keywords])
        else:
            for child in ast.iter_child_nodes(node):
                stack.append(child)
    return out


def _parameters(node):
    arguments = node.args
    names = {item.arg for item in arguments.args + arguments.kwonlyargs + arguments.posonlyargs}
    return names | {item.arg for item in (arguments.vararg, arguments.kwarg) if item is not None}


def undefined(tree):
    """Sorted (line, scope, name) of every read that nothing defines."""
    found = set()

    def scope(body, parameters, allowed, label):
        here = allowed | parameters | locals_of(body) | BUILTINS
        for stmt in body:
            visit(stmt, here, label)

    def visit(node, allowed, label):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and node.id not in allowed:
                found.add((node.lineno, label, node.id))
        elif isinstance(node, FUNCTIONS):
            for item in _outside(node):
                visit(item, allowed, label)
            scope(node.body, _parameters(node), allowed, node.name if label == '<module>' else label + '.' + node.name)
        elif isinstance(node, ast.Lambda):
            for item in _outside(node):
                visit(item, allowed, label)
            visit(node.body, allowed | _parameters(node), label + '.<lambda>')
        elif isinstance(node, ast.ClassDef):
            for item in node.decorator_list + node.bases + [item.value for item in node.keywords]:
                visit(item, allowed, label)
            inside = allowed | locals_of(node.body)
            label = node.name if label == '<module>' else label + '.' + node.name
            for stmt in node.body:
                # scopes nested in a class body do not see the class-level names
                visit(stmt, allowed if isinstance(stmt, SCOPES) else inside, label)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            bound = set()
            for generator in node.generators:
                visit(generator.iter, allowed | bound, label)
                _targets(generator.target, bound)
                for condition in generator.ifs:
                    visit(condition, allowed | bound, label)
            for item in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):
                visit(item, allowed | bound, label)
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, allowed, label)

    scope(tree.body, set(), set(), '<module>')
    return sorted(found)
