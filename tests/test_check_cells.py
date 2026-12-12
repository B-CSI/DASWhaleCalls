"""Prove that tests/check_cells.py detects the failures it claims to detect.

A checker that only ever prints OK is worthless. Each case here is a small file containing one
deliberate defect, plus a clean control. The checker must reject every defect and accept the
control. Written after a real NameError reached the user's kernel: `pilot_n_channels` was
undefined there because it arrived through a star import.

Run from the repository root:  python tests/test_check_cells.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_cells import check_file  # noqa: E402

FAILURES = []


def check(name, condition, detail=""):
    """Record one assertion and print it."""
    tag = "PASS" if condition else "FAIL"
    if not condition:
        FAILURES.append(name)
    print(f"[{tag}] {name}" + (f"  {detail}" if detail else ""))


def run(label, source, expect_problems):
    """Write `source` to a temp file, run the checker, assert the outcome.

    Parameters
    ----------
    label : str
        Case name.
    source : str
        Python source to check.
    expect_problems : int
        Number of problems the checker must report. 0 means the file must pass.
    """
    handle, path = tempfile.mkstemp(suffix=".py", dir=".temp", text=True)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(source)
        problems = check_file(path)
    finally:
        os.remove(path)
    check(
        label,
        len(problems) == expect_problems,
        f"{len(problems)} problem(s), expected {expect_problems}"
        + (f" | {problems[0][:90]}" if problems else ""),
    )
    return problems


# ---------------------------------------------------------------- clean control
CLEAN = '''\
# %% SETUP
import numpy as np
import config.parameters as das_params

limit = das_params.cc_threshold
values = np.arange(10)

# %% USE
total = float(values.sum())
print(total, limit)
'''
run("clean file passes", CLEAN, 0)

# The clean control used to write `import config.parameters as params`, which check 5 now rejects.
# That is the rule this file exists to enforce, so it gets its own case rather than being buried
# in the control.
run(
    "flags a generic module alias such as `as params`",
    "# %% IMPORTS\nimport config.parameters as params\nprint(params.cc_threshold)\n",
    1,
)

# ---------------------------------------------------------------- check 1: nested markers
NESTED = '''\
# %% LOOP
total = 0
for i in range(3):
    total += i
    # %% THIS IS NOT A CELL
    print(total)
'''
run("detects a '# %%' marker nested in a for body", NESTED, 1)

NESTED_DEF = '''\
# %% FUNCTIONS
def f(x):
    # %% NESTED IN A FUNCTION
    return x
'''
run("detects a '# %%' marker nested in a def body", NESTED_DEF, 1)

NESTED_IF = '''\
# %% CONDITIONAL
flag = True
if flag:
    a = 1
    # %% NESTED IN AN IF
    b = 2
'''
run("detects a '# %%' marker nested in an if body", NESTED_IF, 1)

# A marker on the same line a compound statement starts is still module level: the statement
# begins at column 0 and the comment is outside it. This is the false-positive guard.
NOT_NESTED = '''\
# %% MARKER ON THE LOOP'S OWN LINE
total = 0
for i in range(3): total += i
# %% NEXT CELL
print(total)
'''
run("does not report a marker sharing a line with a statement", NOT_NESTED, 0)

# ---------------------------------------------------------------- check 2: cell order
LATER_NAME = '''\
# %% FIRST
x = y + 1

# %% SECOND
y = 2
'''
run("detects a cell loading a name a LATER cell defines", LATER_NAME, 1)

MISSING_ENTIRELY = '''\
# %% ONLY
print(never_defined_anywhere)
'''
run("detects a name no cell defines", MISSING_ENTIRELY, 1)

STAR_IMPORT = '''\
# %% IMPORTS
from config.parameters import *

# %% USE
print(pilot_n_channels)
'''
problems = run("flags a star import and the name it hides", STAR_IMPORT, 2)
check(
    "the star import is named in the message",
    any("config.parameters" in p and "import *" in p for p in problems),
    f"| {[p[:60] for p in problems]}",
)

# This is the exact shape of the bug the user hit: a parameter used deep in a loop, arriving
# through a star import, so nothing static could promise it existed.
STAR_IN_LOOP = '''\
# %% IMPORTS
from config.parameters import *

# %% LOOP
ids = [1, 2]
correlate = lambda matrix, k: k
for cluster_id in ids:
    result = correlate(stack_matrix, pilot_n_channels)
'''
# One problem for the star import, one for the names it hides. They are grouped per cell, so
# the count is per cell, not per name.
run("star import with a loop body: 1 import + 1 grouped cell report", STAR_IN_LOOP, 2)

# ---------------------------------------------------------------- scoping must NOT over-report
# A module-level lambda assigned AFTER the def is still unresolved: the checker walks in source
# order, and a name defined later is not visible at the def point. That is correct behaviour for
# cell ordering, so the lambda is defined before the function that calls it.
FUNCTION_LOCALS = '''\
# %% DEFS
def compute_helper(values):
    return len(values)

def plot(delay, selected, polarity):
    """Locals and parameters must not be reported as missing."""
    out = []
    for i in range(len(delay)):
        if selected[i]:
            inverted = polarity[i] < 0
            out.append(inverted)
    return compute_helper(out)

# %% CALL
plot([0.1], [True], [1.0])
'''
run("function parameters and locals are not reported", FUNCTION_LOCALS, 0)

COMPREHENSIONS = '''\
# %% COMPREHENSIONS
rows = [n * 2 for n in range(5)]
lookup = {k: v for k, v in zip(rows, rows)}
gen = sum(x for x in lookup)
'''
run("comprehension targets are not reported", COMPREHENSIONS, 0)

NESTED_LOOPS = '''\
# %% NESTED LOOPS
outer = []
for i in range(3):
    for j in range(i):
        inner_value = j * i
    outer.append(inner_value)
print(i, j, outer)
'''
run("names bound by a nested loop are visible to the outer one", NESTED_LOOPS, 0)

AUG_ASSIGN = '''\
# %% AUGASSIGN
total = 0
for i in range(3):
    total += i
'''
run("augmented assignment to an existing name is not reported", AUG_ASSIGN, 0)

WITH_EXCEPT = '''\
# %% WITH AND EXCEPT
import io
with io.open("x") as stream:
    data = stream.read()
try:
    value = int(data)
except ValueError as err:
    value = 0
    print(err)
print(value)
'''
run("with-as and except-as bind correctly", WITH_EXCEPT, 0)

# ---------------------------------------------------------------- check 4: plot windows
SHOW = '''\
# %% PLOT
import matplotlib.pyplot as plt
plt.show()
'''
run("detects plt.show()", SHOW, 1)

SHOW_WORD_IN_DOCSTRING = '''\
"""Docstrings that mention show() are not calls and must not be reported.

Nothing here calls plt.show().
"""
# %% BODY
value = 1
'''
run("does not report the word 'show()' inside a docstring", SHOW_WORD_IN_DOCSTRING, 0)

print()
print(f"{len(FAILURES)} failure(s)" + (f": {FAILURES}" if FAILURES else ""))
sys.exit(1 if FAILURES else 0)
