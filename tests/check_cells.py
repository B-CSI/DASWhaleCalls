"""Static checks for the note driver's cell structure and name resolution.

Why this exists. The driver is executed CELL BY CELL in an interactive kernel, but it is
verified as a single script. Those are not equivalent. A name a script gets from one flat
namespace can be missing in a kernel where a cell was skipped, re-ordered, or predates an edit,
and that surfaces as a NameError deep inside the cluster loop. The first such failure was real:
`NameError: name 'pilot_n_channels' is not defined`, because the parameter arrived through
`from config.parameters import *` and the running kernel had not executed that import.

Checks, all static: no kernel, no data, no figures, no imports of the target file.

  1. NESTED MARKERS. Every "# %%" marker must sit at module level. A marker inside a
     for/def/with/if body is not a cell: the IDE cannot run it on its own. Hard rule here.
  2. CELL-ORDER RESOLUTION. Walking the module's top-level statements in source order, every
     bare name a cell LOADS must already be defined by an earlier statement, by an explicit
     import, or by the module's own globals. Function bodies are checked against their own
     parameters and locals plus the globals visible AT THEIR DEFINITION POINT, which is what
     Python actually does.
  3. STAR IMPORTS. `from x import *` contributes names this checker cannot see, so it is
     reported. That invisibility is exactly what let check 2 miss a real failure.
  4. PLOT WINDOWS. No `plt.show()` / `pyplot.show()` call: the driver must never open a window
     on the user's desktop.

Known limitation, stated rather than hidden: a name assigned inside a module-level `for` body
is treated as defined from that assignment onwards. Python really evaluates the whole loop body
before the first iteration completes, so a cell whose loop reads such a name before writing it
can still raise at run time. Check 2 reports the loop's own first-read-last-write order, which
catches the common case, but it is not an interpreter.

Usage:  python tests/check_cells.py [path ...]
Exit status is non-zero when a check fails.
"""
import ast
import builtins
import importlib
import io
import os
import sys

MARKER = "# %%"
COMPOUND = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try,
            ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)

# Module aliases too generic to be safe in a kernel. Every cell of a notebook shares one
# __main__ namespace, so a short common name bound by the driver can be rebound by any other
# cell the user has run in the same kernel, and then every `alias.X` lookup resolves against
# the wrong object. `import config.parameters as params` did exactly that and produced
# `AttributeError: module 'config.parameters' has no attribute 'pilot_n_channels'` while the
# module itself was fine.
GENERIC_ALIASES = frozenset({
    "params", "param", "cfg", "conf", "config", "settings", "setting", "args", "opts",
    "options", "state", "data", "model", "util", "utils", "helper", "helpers", "common",
    "base", "core", "main", "test", "info", "items", "values",
})


def cell_ranges(lines):
    """Return [(start_line, end_line, header)] for each "# %%" cell, 1-based, inclusive."""
    starts = [n for n, line in enumerate(lines, 1) if line.lstrip().startswith(MARKER)]
    cells = []
    for i, start in enumerate(starts):
        end = starts[i + 1] - 1 if i + 1 < len(starts) else len(lines)
        header = lines[start - 1].lstrip()[len(MARKER):].strip("# =-\n").strip()
        if not header and start < len(lines):
            header = lines[start].strip("# ").strip()
        cells.append((start, end, header or f"cell {i + 1}"))
    return cells


def nested_markers(tree, lines):
    """Line numbers of "# %%" markers sitting inside a compound statement's body.

    Comments are not nodes, so the containment test cannot be done on the marker itself. It is
    done on the COMPOUND STATEMENT that owns the region: a for/def/if/with/try spans from its own
    header line to its end_lineno, and everything strictly between those two lines is its body,
    comment or not. The header line is excluded, so a marker on the same line a statement starts
    (`for i in x: pass`) stays module level, which is correct.

    Using the compound's own span rather than the spans of its body statements matters: a
    single-statement body like `for i in x: pass` puts its body on the header's own line, so
    ranges taken from body statements would miss a marker written just after it.
    """
    regions = []
    for node in ast.walk(tree):
        if isinstance(node, COMPOUND):
            regions.append((node.lineno, node.end_lineno or node.lineno))
    return [
        n for n, line in enumerate(lines, 1)
        if line.lstrip().startswith(MARKER)
        and any(lo < n <= hi for lo, hi in regions)
    ]


class Scope:
    """A lexical scope: its own bindings and a parent to fall back to."""

    def __init__(self, parent=None, bindings=None):
        self.parent = parent
        self.bindings = set(bindings or ())

    def add(self, name):
        self.bindings.add(name)

    def knows(self, name):
        scope = self
        while scope is not None:
            if name in scope.bindings:
                return True
            scope = scope.parent
        return False


def local_bindings(node):
    """Names bound anywhere inside a function body, i.e. local to it under Python's rules."""
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.arg):
            out.add(sub.arg)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            out.add(sub.id)
        elif isinstance(sub, ast.NamedExpr):  # walrus inside a comprehension leaks outward in
            if isinstance(sub.target, ast.Name):  # function scope, not comprehension scope
                out.add(sub.target.id)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(sub.name)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            out.add(sub.name)
        elif isinstance(sub, ast.MatchAs) and getattr(sub, "name", None):
            out.add(sub.name)
        elif isinstance(sub, ast.MatchStar):
            out.add(sub.name)
        elif isinstance(sub, ast.MatchMapping):
            if sub.rest:
                out.add(sub.rest)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for a in sub.names:
                out.add(a.asname or a.name.split(".")[0])
    return out


class Checker(ast.NodeVisitor):
    """Sequential name resolver. `globals_scope` grows as statements are visited."""

    def __init__(self, globals_scope, missing):
        self.globals = globals_scope
        self.missing = missing
        self.scope = globals_scope
        self.star_imports = []

    # -- helpers --------------------------------------------------------------
    def add_missing(self, name):
        if not self.scope.knows(name):
            self.missing.add(name)

    def in_function(self):
        return self.scope is not self.globals

    # -- expressions ----------------------------------------------------------
    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.scope.add(node.id)
        else:
            self.add_missing(node.id)

    def visit_Lambda(self, node):
        args = {a.arg for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs}
        if node.args.vararg:
            args.add(node.args.vararg.arg)
        if node.args.kwarg:
            args.add(node.args.kwarg.arg)
        self.scope = Scope(self.scope, args)
        self.generic_visit(node)
        self.scope = self.scope.parent

    def _comprehension(self, node):
        """Comprehensions and generator expressions bind their target in their own scope."""
        for gen in node.generators:
            self.visit(gen.iter)  # the first iterable sees the enclosing scope
            self.scope = Scope(self.scope)
            for t in ast.walk(gen.target):
                if isinstance(t, ast.Name):
                    self.scope.add(t.id)
            for if_ in gen.ifs:
                self.visit(if_)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        for _ in node.generators:
            self.scope = self.scope.parent

    visit_ListComp = visit_SetComp = visit_GeneratorExp = _comprehension

    def visit_DictComp(self, node):
        self._comprehension(node)

    # -- statements -----------------------------------------------------------
    def visit_FunctionDef(self, node):
        # The name exists only AFTER the def runs, but decorators and defaults evaluate now.
        for dec in node.decorator_list:
            self.visit(dec)
        for d in list(node.args.defaults) + [d for d in node.args.kw_defaults if d]:
            self.visit(d)
        inner = Scope(self.scope, local_bindings(node))
        self.scope = inner
        for stmt in node.body:
            self.visit(stmt)
        self.scope = self.scope.parent
        self.globals.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        self.globals.add(node.name)

    def visit_Import(self, node):
        for a in node.names:
            self.scope.add(a.asname or a.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for a in node.names:
            if a.name == "*":
                self.star_imports.append((node.lineno, node.module))
            else:
                self.scope.add(a.asname or a.name)

    def visit_ExceptHandler(self, node):
        if node.type:
            self.visit(node.type)
        if node.name:
            self.scope.add(node.name)
        for stmt in node.body:
            self.visit(stmt)

    def visit_Assign(self, node):
        self.visit(node.value)
        for t in node.targets:
            self.visit(t)

    def visit_AnnAssign(self, node):
        if node.value:
            self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.scope.add(node.target.id)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.add_missing(node.target.id)  # reads before it writes
            self.scope.add(node.target.id)

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.scope.add(node.target.id)

    def visit_For(self, node):
        self.visit(node.iter)
        # Bind the loop variable BEFORE the body: a nested loop, or a body that reads a name
        # written by an inner loop, must see it. Python evaluates the whole body per iteration,
        # so anything the body binds is visible to the rest of the body from that point on.
        for t in ast.walk(node.target):
            if isinstance(t, ast.Name):
                self.scope.add(t.id)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self.visit(node.test)
        for stmt in node.body + node.orelse:
            self.visit(stmt)

    def visit_If(self, node):
        self.visit(node.test)
        for stmt in node.body + node.orelse:
            self.visit(stmt)

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars:
                self.visit(item.optional_vars)
        for stmt in node.body:
            self.visit(stmt)

    visit_AsyncWith = visit_With

    def visit_Try(self, node):
        for stmt in node.body:
            self.visit(stmt)
        for handler in node.handlers:
            self.visit(handler)
        for stmt in node.orelse + node.finalbody:
            self.visit(stmt)


def module_alias_targets(tree):
    """Map every `import a.b as c` alias to the real module, and flag unsafe aliases.

    A qualified reference like `params.pilot_n_channels` is invisible to a name checker: `params`
    is a perfectly well-defined name, so cell-order resolution passes, and the failure only
    appears at run time as AttributeError. Two real causes are caught here.

      - The aliased module cannot be imported, or does not define the attribute being read.
      - The alias is a short generic name that other code in the repository uses as an ordinary
        variable. In a kernel, all cells share one __main__ namespace, so any other cell can
        rebind it and every `alias.X` lookup then hits the wrong object. That is how
        `import config.parameters as params` produced `AttributeError: module 'config.parameters'
        has no attribute 'pilot_n_channels'` in the user's kernel while the module was fine.

    Returns
    -------
    list of str
        One message per problem found.
    """
    problems = []
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases[a.asname] = (a.name, node.lineno)

    for alias, (module_name, lineno) in aliases.items():
        if alias in GENERIC_ALIASES:
            # Checked FIRST and independently of whether the module can be imported. The kernel
            # hazard this detects has nothing to do with the module's contents: it is about the
            # name being rebound by another cell. An unimportable module must not hide it.
            problems.append(
                f"line {lineno}: `import {module_name} as {alias}` uses the generic alias "
                f"'{alias}'. In a kernel every cell shares one __main__ namespace, so another "
                f"cell can rebind it and every '{alias}.*' lookup then hits the wrong object. "
                f"Use a specific alias."
            )

        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            # Not a defect in the file under test. scripts/ and config/ are PEP-420 namespace
            # packages with no __init__.py, so they only resolve when the repository root is on
            # sys.path. Reporting this as a problem would make a correct driver fail the gate for
            # a reason that has nothing to do with it, so the limitation is stated and only the
            # attribute check is skipped. Printed to stdout: under PowerShell, anything on stderr
            # through a redirect becomes a NativeCommandError and makes a passing run look failed.
            print(
                f"  note: cannot import `{module_name}` to verify references through "
                f"`{alias}` ({type(exc).__name__}); skipping the attribute check for it."
            )
            continue

        # Attributes actually read through this alias.
        read = set()
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == alias):
                read.add(node.attr)
        # Only names the module is expected to provide. Without this filter, `print(cfg.x)`
        # would look up 'print' on the module, because the walk matches the Name node inside the
        # call as well as the one inside the attribute.
        read -= set(dir(builtins))
        missing = sorted(a for a in read if not hasattr(module, a))
        if missing:
            problems.append(
                f"line {lineno}: `{alias}` is {module_name}, which does not define "
                f"{', '.join(missing)}. Those references raise AttributeError."
            )
    return problems


def check_file(path):
    """Run all checks on one file.

    Parameters
    ----------
    path : str
        Python file to inspect.

    Returns
    -------
    list of str
        One message per problem found. Empty when the file passes every check.
    """
    # config/ and scripts/ are PEP-420 namespace packages with no __init__.py, so
    # `import config.parameters` only resolves with the repository root on sys.path. Done here
    # rather than in main() so that callers importing check_file get the same behaviour as the
    # command line; otherwise check 5 silently skips its attribute verification.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    problems = []
    raw = io.open(path, encoding="utf-8").read()
    lines = raw.splitlines()
    tree = ast.parse(raw)

    # --- check 1: markers at module level ------------------------------------
    for lineno in nested_markers(tree, lines):
        problems.append(
            f"line {lineno}: '# %%' marker nested inside a compound statement's body. It is "
            f"not a cell, so the IDE cannot run it on its own."
        )

    # --- checks 2 and 3: sequential name resolution --------------------------
    cells = cell_ranges(lines)

    def cell_of(lineno):
        for i, (lo, hi, _) in enumerate(cells):
            if lo <= lineno <= hi:
                return i
        return None

    globals_scope = Scope(bindings=set(dir(builtins)))
    checker = Checker(globals_scope, set())
    per_cell = {}
    for stmt in tree.body:
        before = set(checker.missing)
        checker.scope = globals_scope
        checker.visit(stmt)
        new = set(checker.missing) - before
        if new:
            per_cell.setdefault(cell_of(stmt.lineno), set()).update(new)

    for i in sorted(k for k in per_cell if k is not None):
        lo, _, header = cells[i]
        names = ", ".join(sorted(per_cell[i]))
        problems.append(
            f"cell {i + 1} (line {lo}, '{header[:44]}') loads names no earlier cell defines: "
            f"{names}"
        )
    for lineno, module in checker.star_imports:
        problems.append(
            f"line {lineno}: `from {module} import *` contributes names this checker cannot "
            f"see, so cell-order resolution is incomplete past this point."
        )

    # --- check 5: module aliases resolve, and are not generic ------------------
    problems.extend(module_alias_targets(tree))

    # --- check 4: no plot windows --------------------------------------------
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "show"):
            base = node.func.value
            if isinstance(base, ast.Name) and base.id in ("plt", "pyplot"):
                problems.append(
                    f"line {node.lineno}: opens a plot window ({lines[node.lineno - 1].strip()[:60]})"
                )

    return problems


def main():
    # config/ and scripts/ are PEP-420 namespace packages, so `import config.parameters` only
    # resolves with the repository root on sys.path. Without this, check 5 would silently skip
    # every alias and the attribute verification would never actually run.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)

    paths = sys.argv[1:] or ["4_Note_stacking.py"]
    total = 0
    for path in paths:
        problems = check_file(path)
        print(f"\n{path}")
        if not problems:
            print("  OK - markers at module level, every cell's names resolvable, no show()")
            continue
        for p in problems:
            print("  FAIL", p)
        total += len(problems)
    print(f"\n{total} problem(s)")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
